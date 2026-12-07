"""gNB arrays beyond 8 ports: layout, channel shape, per-antenna SNR and array gain."""

import pytest
import torch

from nr_ul_sim import NRUplinkSimulator, SimConfig
from nr_ul_sim.channels import _ARRAY_LAYOUT, make_array


@pytest.mark.parametrize("num_ant", sorted(_ARRAY_LAYOUT))
def test_array_port_count(num_ant):
    array = make_array(num_ant, 3.5e9, bs=True)
    assert array.num_ant == num_ant


def test_unsupported_count_is_rejected():
    with pytest.raises(ValueError):
        make_array(12, 3.5e9, bs=True)


def _slot(channel, num_rx_ant, snr_db=10.0, iot_db=0.0, seed=3):
    cfg = SimConfig(channel=channel, num_prb=16, fft_size=256, num_rx_ant=num_rx_ant,
                    batch_size=2, max_mc_iter=1, num_target_bit_errors=1,
                    receivers=("lmmse", "ideal_mmse", "irc"), snr_db=[snr_db], iot_db=[iot_db], seed=seed)
    sim = NRUplinkSimulator(cfg)
    slot = sim.generate_slot(2, snr_db, iot_db)
    sim.estimate_csi(slot)
    return sim, slot


@pytest.mark.parametrize("channel", ["cdl-c", "uma"])
def test_64_rx_channel_and_detection(channel):
    sim, slot = _slot(channel, 64, iot_db=10.0)
    assert slot["h"].shape[2] == 64
    assert slot["y"].shape[2] == 64
    # Channel is energy-normalized per receive antenna, so SNR stays per antenna.
    assert float(slot["h_perf"].abs().pow(2).mean()) == pytest.approx(1.0, rel=0.25)
    for rx in ("lmmse", "ideal_mmse", "irc"):
        assert sim.detect(slot, rx).shape == slot["b"].shape


def test_64_rx_post_combining_gain():
    """MR combining over 64 antennas gives about 12 dB more SNR than over 4."""
    gains = {}
    for n in (4, 64):
        _, slot = _slot("cdl-c", n, seed=5)
        h = slot["h_perf"]                       # [..., rx, ..., subcarriers]
        gains[n] = float(h.abs().pow(2).sum(2).mean())
    ratio_db = 10 * torch.log10(torch.tensor(gains[64] / gains[4]))
    assert 10.0 < float(ratio_db) < 14.0


def test_chunked_lmmse_matches_one_pass(monkeypatch):
    """Antenna groups give the same LMMSE estimate as one pass (no spatial prior)."""
    import nr_ul_sim.receivers as receivers

    cfg = SimConfig(channel="cdl-c", num_prb=16, fft_size=256, num_rx_ant=16, batch_size=1,
                    max_mc_iter=1, num_target_bit_errors=1, receivers=("irc",),
                    channel_estimators=("lmmse_ce", "lmmse_exp"), snr_db=[5.0], iot_db=[0.0], seed=7)
    sim = NRUplinkSimulator(cfg)
    slot = sim.generate_slot(1, 5.0, 0.0)
    for name in cfg.channel_estimators:
        monkeypatch.setattr(receivers, "ANTENNA_CHUNK", 64)
        h_one, e_one = sim.rx.estimate(slot["y"], slot["no"], name)
        monkeypatch.setattr(receivers, "ANTENNA_CHUNK", 4)
        h_chunk, e_chunk = sim.rx.estimate(slot["y"], slot["no"], name)
        assert torch.allclose(h_one, h_chunk, rtol=1e-4, atol=1e-5)
        assert torch.allclose(e_one.expand_as(e_chunk) if e_one.shape != e_chunk.shape else e_one,
                              e_chunk, rtol=1e-4, atol=1e-6)
