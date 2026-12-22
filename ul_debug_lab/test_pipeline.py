"""Physical, numerical and provenance checks of the actual IDE processing path."""

from dataclasses import asdict, replace
from pathlib import Path
import json

import numpy as np
import pytest
import torch

from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.parameters import SimConfig
from nr_ul_sim.pusch import build_transmitter, build_pusch_configs
from nr_ul_sim.receivers import build_receivers
from ul_debug_lab.learned import SavedZooEstimator
from ul_debug_lab.receiver import block_metrics, process, run_receiver
from ul_debug_lab.run_debug import aggregate, configure, profile, run
from ul_debug_lab.storage import (
    load_capture,
    load_measured,
    save_capture,
    sha256,
    write_json,
)
from ul_debug_lab.waveform import (
    Capture,
    apply_fir,
    demodulate,
    modulate,
    normal_cp,
    synthesize,
    verify_numpy_demodulator,
)


@pytest.fixture
def slot():
    configure("cpu", 41)
    cfg, _, _ = profile(
        "smoke", ("ls_lin", "lmmse_exp"), ("zf", "lmmse", "mr", "irc_real")
    )
    tx = build_transmitter(cfg)
    with torch.no_grad():
        capture = synthesize(tx, cfg, 10.0)
    useful, grid = demodulate(capture, cfg.fft_size)
    return cfg, tx, capture, useful, grid


def test_ofdm_cp_fft_and_fir_equivalence(slot):
    cfg, tx, capture, _, grid = slot
    assert capture.cp_lengths == [22] + [18] * 13  # 30 kHz, first slot, N=256
    tx_capture = replace(capture, iq=capture.tx_iq.flatten(1, 2))
    _, tx_fft = demodulate(tx_capture, cfg.fft_size)
    torch.testing.assert_close(
        tx_fft[:, 0], capture.tx_grid.flatten(1, 2), rtol=2e-6, atol=1e-6
    )
    clean = replace(capture, iq=apply_fir(capture.tx_iq, capture.taps))
    _, clean_grid = demodulate(clean, cfg.fft_size)
    torch.testing.assert_close(clean_grid, capture.reference_grid, rtol=2e-5, atol=2e-6)
    verify_numpy_demodulator(capture, cfg.fft_size, grid)
    # A pure positive-frequency tone must land at DC+5, not DC-5.
    tone = torch.exp(2j * torch.pi * 5 * torch.arange(256) / 256)[None, None]
    iq = torch.cat((tone[..., -20:], tone), -1)
    c = Capture(iq, [20], 256.0, 1.0, 0.0)
    assert int(demodulate(c, 256)[1].abs().argmax()) == 133


def test_receiver_matches_production_and_weights(slot):
    cfg, tx, capture, useful, y = slot
    with torch.no_grad():
        trace = process(tx, cfg, capture, useful, y)
        rx = build_receivers(tx, cfg)
        no = torch.tensor(capture.noise_var)
        for name in ("zf", "lmmse", "mr"):
            h, err = rx.estimate(y, no, "ls_lin")
            recorded = trace.comparisons[f"ls_lin__{name}"]
            direct_llr = rx.detectors[name](y, h, err, no)
            torch.testing.assert_close(recorded.llr_layers, direct_llr, rtol=0, atol=0)
            torch.testing.assert_close(
                recorded.decoded, rx.decode(y, h, err, no, name), rtol=0, atol=0
            )
        for recorded in trace.comparisons.values():
            reconstructed = (recorded.weights @ recorded.detector_y[..., None]).squeeze(
                -1
            )
            torch.testing.assert_close(
                reconstructed, recorded.symbols, rtol=3e-4, atol=3e-4
            )
    assert set(trace.comparisons) == {
        f"{ce}__{rx}" for ce in cfg.channel_estimators for rx in cfg.receivers
    }
    assert not torch.equal(
        trace.comparisons["ls_lin__zf"].channel,
        trace.comparisons["lmmse_exp__zf"].channel,
    )


def test_four_layer_pilot_ports_and_ls():
    configure("cpu", 4)
    cfg = SimConfig(
        num_prb=4,
        fft_size=256,
        num_ue=2,
        num_layers=2,
        num_rx_ant=4,
        receivers=("zf",),
        channel_estimators=("ls_lin",),
    )
    tx = build_transmitter(cfg)
    assert [pc.dmrs.dmrs_port_set for pc in build_pusch_configs(cfg)] == [
        [0, 1],
        [2, 3],
    ]
    with torch.no_grad():
        x, _ = tx(1)
        # Orthogonal, flat four-stream channel is exact under CDM despreading.
        h = torch.eye(4, dtype=torch.complex64).reshape(1, 1, 4, 2, 2, 1, 1)
        y = (h * x[:, None, None]).sum((3, 4))
        rx = build_receivers(tx, cfg)
        estimated, _ = rx.estimate(y, torch.tensor(0.0), "ls_lin")
        torch.testing.assert_close(estimated, h.expand_as(estimated), rtol=0, atol=3e-6)
    active = rx.pilot_grid != 0
    assert active.any(-1).nonzero()[:, -1].unique().tolist() == [2, 11]
    # CDM groups use even/odd offsets; ports 0/1 and 2/3 are separated.
    assert torch.all(active[0, 0].nonzero()[:, -1] % 2 == 0)
    assert torch.all(active[1, 0].nonzero()[:, -1] % 2 == 1)


def test_metrics_reference_and_selection():
    payload = torch.tensor([[[0.0, 1.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]]])
    decoded = payload.clone()
    decoded[0, 1, 0] = 0
    crc = torch.tensor([[True, False], [True, True]])
    h = torch.ones(4, dtype=torch.complex64)
    result = block_metrics(decoded, crc, payload, True, 2 * h, h)
    assert result["bler"] == 0.25 and result["tb_attempts"] == 4
    assert result["nmse_linear"] == 1 and result["nmse_db"] == 0
    assert result["crc_failures"] == 1
    selected = block_metrics(decoded, crc, payload, False, h, None)
    assert selected["bler"] is None and selected["tb_attempts"] == 0
    assert selected["nmse_db"] is None
    missing = block_metrics(decoded, crc, None, True, h, None)
    assert missing["bler"] is None and missing["crc_attempts"] == 4
    rows = [dict(comparison="a", snr_db=0, **result)] * 2
    pooled = aggregate(rows)[0]
    assert pooled["tb_attempts"] == 8 and pooled["tb_errors"] == 2


def test_save_replay_identity_and_checksum(slot, tmp_path):
    cfg, tx, capture, _, _ = slot
    root = tmp_path / "capture"
    save_capture(root, capture, cfg)
    digest = sha256(root / "arrays.npz")
    replay, values = load_capture(root, "cpu")
    assert values["num_prb"] == 4
    torch.testing.assert_close(replay.iq, capture.iq, rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        save_capture(root, capture, cfg)
    assert sha256(root / "arrays.npz") == digest
    with (root / "arrays.npz").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_capture(root, "cpu")


def test_measured_adapter_validates_grant_and_cfo(slot, tmp_path):
    cfg, tx, capture, _, y = slot
    from nr_ul_sim.receivers import pilot_grid

    np.save(tmp_path / "iq.npy", capture.iq[0].numpy())
    grant = dict(
        pilot_grid=pilot_grid(tx.pilot_pattern).numpy(),
        reserved_mask=tx.pilot_pattern.mask.numpy(),
        fft_bins=np.asarray(tx.resource_grid.effective_subcarrier_ind),
    )
    np.savez(tmp_path / "grant.npz", **grant)
    metadata = dict(
        schema="ul-debug-measured-v1",
        config=asdict(cfg),
        iq_file="iq.npy",
        format="npy",
        grant_file="grant.npz",
        start_sample=0,
        cp_lengths=capture.cp_lengths,
        cfo_hz=0.0,
        sample_rate_hz=capture.sample_rate_hz,
        noise_var=capture.noise_var,
        unselected_attempts=True,
    )
    path = tmp_path / "measured.json"
    write_json(path, metadata)
    measured = load_measured(path, tx, "cpu")
    assert measured.source_kind == "measured_time_iq"
    assert measured.truth is None and measured.payload is None
    torch.testing.assert_close(demodulate(measured, cfg.fft_size)[1], y)
    # Nonzero offset and CFO use absolute recording sample indices.
    offset, cfo = 9, 1500.0
    raw = np.pad(capture.iq[0].numpy(), ((0, 0), (offset, 0)))
    raw *= np.exp(2j * np.pi * cfo * np.arange(raw.shape[-1]) / capture.sample_rate_hz)
    np.save(tmp_path / "iq.npy", raw)
    metadata.update(start_sample=offset, cfo_hz=cfo)
    write_json(path, metadata)
    measured = load_measured(path, tx, "cpu")
    torch.testing.assert_close(
        demodulate(measured, cfg.fft_size)[1], y, rtol=2e-5, atol=2e-5
    )
    result = run(
        mode="measured",
        source=path,
        output_root=tmp_path / "runs",
        show_gallery=False,
        estimators=("ls_lin",),
        receivers=("lmmse",),
    )
    assert result.rows[0]["bler"] is None and result.rows[0]["nmse_db"] is None
    assert result.rows[0]["crc_attempts"] == 1
    assert result.capture.source_kind == "measured_time_iq"
    grant["pilot_grid"] *= -1
    np.savez(tmp_path / "grant.npz", **grant)
    with pytest.raises(ValueError, match="DMRS"):
        load_measured(path, tx, "cpu")


@pytest.mark.parametrize("name", ["denoiserx", "chea_xl"])
def test_shipped_learned_models_and_bad_geometry(slot, tmp_path, name):
    cfg, tx, capture, _, y = slot
    path = Path(__file__).resolve().parents[1] / f"experiments/ce_zoo/weights/{name}.pt"
    estimator = SavedZooEstimator(
        *estimator_args(tx), checkpoint=path, name="zoo_" + name
    )
    h, err = estimator(y, torch.tensor(capture.noise_var))
    assert h.shape == capture.truth.shape and torch.isfinite(h).all()
    state = torch.load(path, weights_only=True)
    state["config"]["dmrs"] = (0, 5, 10)
    torch.save(state, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="geometry"):
        SavedZooEstimator(
            *estimator_args(tx), checkpoint=tmp_path / "bad.pt", name="zoo_" + name
        )


def test_ide_entry_replay_and_gallery(tmp_path):
    from PIL import Image

    options = dict(
        show_gallery=False,
        output_root=tmp_path,
        estimators=("ls_lin",),
        receivers=("lmmse",),
    )
    generated = run(**options)
    replay = run(mode="replay", source=generated.output, **options)
    assert generated.rows == replay.rows
    assert generated.output != replay.output
    for root in (generated.output, replay.output):
        assert (root / "index.html").is_file()
        for path in root.rglob("*.png"):
            with Image.open(path) as image:
                image.load()
                assert min(image.size) > 100
        assert not list(root.rglob("*lock*"))
    assert (generated.output / "slot_000/trace.npz").is_file()


def test_irc_matches_existing_simulator(slot, monkeypatch):
    import nr_ul_sim.simulator as simulator

    cfg, tx, capture, useful, y = slot
    monkeypatch.setattr(simulator, "_select_device", lambda: torch.device("cpu"))
    sim = simulator.NRUplinkSimulator(cfg)
    with torch.no_grad():
        trace = process(tx, cfg, capture, useful, y)
        slot_data = dict(y=y, no=capture.noise_var, h_int=None, iot_db=0.0)
        for ce in cfg.channel_estimators:
            expected = sim.detect(slot_data, "irc_real", ce)
            actual = trace.comparisons[f"{ce}__irc_real"].decoded
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_ota_entry_never_reports_selected_crc_as_bler(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples/ota_8rx_two_ue"
    result = run(
        mode="ota_snapshot", source=source, output_root=tmp_path, show_gallery=False
    )
    assert result["metrics"]["selected_successful_pairs"] is True
    assert result["metrics"]["bler"] is None
    assert result["metrics"]["nmse"] is None
    assert result["gallery"].is_file()


def test_fresh_inputs_do_not_depend_on_selected_models(tmp_path, monkeypatch):
    import ul_debug_lab.run_debug as entry

    original_profile = entry.profile

    def two_slots(name, estimators, receivers):
        cfg, _, _ = original_profile("smoke", estimators, receivers)
        return cfg, [0.0, 10.0], 1

    monkeypatch.setattr(entry, "profile", two_slots)
    # Plot generation is tested above; this check isolates the input RNG contract.
    monkeypatch.setattr(entry, "render_slot", lambda *a, **k: None)
    monkeypatch.setattr(entry, "render_metrics", lambda *a, **k: None)
    options = dict(output_root=tmp_path, show_gallery=False, receivers=("lmmse",))
    plain = entry.run(estimators=("ls_lin",), **options)
    learned = entry.run(estimators=("ls_lin", "zoo_denoiserx"), **options)
    for i in range(2):
        a, _ = load_capture(plain.output / f"slot_{i:03d}/capture", "cpu")
        b, _ = load_capture(learned.output / f"slot_{i:03d}/capture", "cpu")
        torch.testing.assert_close(a.iq, b.iq, rtol=0, atol=0)
        torch.testing.assert_close(a.payload, b.payload, rtol=0, atol=0)
        assert a.generation_seed == b.generation_seed
