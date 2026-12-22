"""Project channel adapters and fixed-channel PUSCH transport-block trials."""
from __future__ import annotations

from dataclasses import asdict
import importlib.metadata
import os
import platform
from pathlib import Path
import tempfile

import numpy as np
import torch

from .core import SCENARIOS, checksum, read_json, write_json, digest


def environment():
    packages = {}
    for name in ("numpy", "torch", "sionna", "sionna-rt", "scipy", "scikit-learn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable"
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                cuda=torch.version.cuda, device="cuda" if torch.cuda.is_available() else "cpu")


def simulator(cfg, row):
    from nr_ul_sim.parameters import SimConfig
    from nr_ul_sim.dataset import FrozenChannelSimulator
    ue, rank = SCENARIOS[row["scenario"]]
    sim_cfg = SimConfig(
        channel=row["channel"] if row["channel"] != "rt" else "cdl-c",
        num_ue=ue, num_layers=rank, num_ue_ant=rank, num_rx_ant=cfg["num_rx_ant"],
        num_interferers=0, receivers=(cfg["receiver"],), channel_estimators=(row["estimator"],),
        modulation=row["modulation"], num_prb=cfg["num_prb"], fft_size=cfg["fft_size"],
        carrier_frequency=cfg["carrier_frequency"], subcarrier_spacing_khz=cfg["subcarrier_spacing_khz"],
        delay_spread_ns=row["delay_spread_ns"], speed_kmh=row["speed_kmh"],
        dmrs_additional_position=cfg["dmrs_additional_position"], seed=row["seed"], tx_power_norm="per_ue")
    sim = FrozenChannelSimulator(sim_cfg, dataset_version=2)
    required = os.environ.get("WP_STUDY_DEVICE", "auto")
    if required in ("cuda", "cpu") and sim.device.type != required:
        raise RuntimeError(f"Requested {required}, but the simulator selected {sim.device}; stopping instead of falling back")
    return sim


def rt_cir(cfg, row, sim):
    import sionna.rt as rt
    from nr_ul_sim.channels import _ARRAY_LAYOUT
    spec = cfg["rt"]
    name = spec["scene"]
    if name == "empty":
        scene = rt.load_scene()
    else:
        # Built-in scene names or a portable bundle's scene.xml path.
        scene = rt.load_scene(getattr(rt.scene, name, name))
    for device in list(scene.transmitters) + list(scene.receivers):
        scene.remove(device)
    scene.frequency = cfg["carrier_frequency"]
    def array(n, pattern):
        r, c, pol, ptype = _ARRAY_LAYOUT[n]
        return rt.PlanarArray(num_rows=r, num_cols=c, vertical_spacing=.5,
                              horizontal_spacing=.5, pattern=pattern,
                              polarization=ptype if pol == "dual" else "V")
    scene.rx_array = array(cfg["num_rx_ant"], "tr38901")
    scene.tx_array = array(sim.cfg.resolved_ue_ant, "iso")
    bs = rt.Receiver(name="bs", position=spec["bs_position"])
    scene.add(bs)
    rng = np.random.default_rng(row["seed"])
    locations = []
    for i in range(sim.cfg.num_ue):
        xyz = [float(rng.uniform(*spec["ue_x"])), float(rng.uniform(*spec["ue_y"])), spec["ue_height"]]
        locations.append(xyz)
        ue = rt.Transmitter(name=f"ue{i}", position=xyz, velocity=[row["speed_kmh"]/3.6, 0, 0])
        scene.add(ue)
        ue.look_at(bs)
    bs.look_at(locations[0])
    paths = rt.PathSolver()(scene=scene, max_depth=spec["max_depth"],
                            samples_per_src=spec["samples_per_src"], seed=row["seed"])
    rg = sim.transmitter.resource_grid
    a, tau = paths.cir(sampling_frequency=1/rg.ofdm_symbol_duration,
                       num_time_steps=rg.num_ofdm_symbols, normalize_delays=True, out_type="numpy")
    return torch.as_tensor(np.asarray(a)[None], device=sim.device), torch.as_tensor(np.asarray(tau)[None], device=sim.device), dict(scene=name, ue_positions=locations, bs_position=spec["bs_position"])


def features(sim, h, a, tau):
    """Scalar descriptors of one frozen channel, used later for working-point models.

    h:   [1, 1, RX, UE, A, T, Nfft] full OFDM channel
    a:   CIR path gains
    tau: CIR path delays
    """
    he = sim.true_channel(h).detach().cpu().numpy()[0, 0]
    # he: [RX, UE, L, T, F] effective channel after precoding and power scale

    # One MIMO matrix per OFDM symbol and subcarrier: [T, F, RX, UE*L]
    matrices = he.transpose(3, 4, 0, 1, 2).reshape(
        he.shape[-2], he.shape[-1], he.shape[0], -1
    )
    sv = np.linalg.svd(matrices, compute_uv=False)  # singular values, descending

    power = np.abs(he) ** 2
    energy = float(power.mean())

    # Mean path power and delay, then RMS delay spread from the power-delay profile.
    p = a.abs().square().mean(dim=(0, 1, 2, 4, 6)).cpu().numpy()
    t = tau.detach().cpu().numpy()
    t = t.mean(axis=(0, 1, 2, 4)) if t.ndim == 6 else t.mean(axis=(0, 1))
    t = np.maximum(t, 0)
    w = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)
    mean_delay = (w * t).sum(axis=-1)
    ds = np.sqrt(np.maximum((w * t * t).sum(axis=-1) - mean_delay**2, 0)) * 1e9

    # Adjacent-subcarrier and first-to-last-symbol correlation magnitudes.
    freq_corr = np.abs((he[..., :-1] * he[..., 1:].conj()).mean()) / max(energy, 1e-30)
    time_corr = np.abs((he[..., 0, :] * he[..., -1, :].conj()).mean()) / max(energy, 1e-30)

    return dict(
        rms_delay_ns_mean=float(ds.mean()),
        rms_delay_ns_max=float(ds.max()),
        freq_corr=float(freq_corr),
        time_corr=float(time_corr),
        condition_db=float(
            np.mean(
                20
                * np.log10(
                    np.maximum(sv[..., 0], 1e-15) / np.maximum(sv[..., -1], 1e-15)
                )
            )
        ),
        minimum_gain_db=float(
            10 * np.log10(max(float(np.mean(sv[..., -1] ** 2)), 1e-30))
        ),
        power_variation=float(power.std() / max(energy, 1e-30)),
    )


def generation_spec(cfg, row):
    keys = ("num_rx_ant", "num_prb", "fft_size", "carrier_frequency",
            "subcarrier_spacing_khz", "dmrs_additional_position")
    return dict(grid={k: cfg[k] for k in keys},
                drop={k: row[k] for k in ("channel", "scenario", "seed", "delay_spread_ns", "speed_kmh")},
                rt=cfg["rt"] if row["channel"] == "rt" else None,
                normalization="per_ue", num_symbols=14)


@torch.no_grad()
def channel(cfg, row, root, create=True):
    """Store numeric CIR and the exact full OFDM grid; replay does not need RT."""
    from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
    from nr_ul_sim.channels import set_system_topology
    sim = simulator(cfg, row)
    directory = Path(root)/"channels"/row["channel_id"]
    meta_path, data_path = directory/"channel.json", directory/"channel.npz"
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta.get("generation_spec_sha256") != digest(generation_spec(cfg, row)):
            raise ValueError("Saved channel belongs to a different generation configuration")
        if checksum(data_path) != meta["sha256"]:
            raise ValueError(f"Channel checksum mismatch: {data_path}")
        with np.load(data_path, allow_pickle=False) as arrays:
            h = torch.as_tensor(arrays["h"].copy(), device=sim.device)
        expected = (1, 1, cfg["num_rx_ant"], sim.cfg.num_ue, sim.cfg.resolved_ue_ant, 14, cfg["fft_size"])
        if tuple(h.shape) != expected or not torch.isfinite(h).all():
            raise ValueError("Invalid saved channel geometry or nonfinite coefficients")
    else:
        if not create:
            raise FileNotFoundError(f"Generate channel first: {directory}")
        rg = sim.transmitter.resource_grid
        extra = {}
        if row["channel"] == "rt":
            a, tau, extra = rt_cir(cfg, row, sim)
        else:
            if row["channel"] in ("uma", "umi"):
                set_system_topology(sim.serving_model, sim.cfg, 1, sim.cfg.num_ue)
            a, tau = sim.serving_model(1, rg.num_ofdm_symbols, 1/rg.ofdm_symbol_duration)
        if a.shape[-2] == 0 or not torch.isfinite(a).all() or a.abs().sum() == 0:
            raise ValueError("Channel has no usable propagation paths")
        frequencies = subcarrier_frequencies(cfg["fft_size"], sim.cfg.subcarrier_spacing, device=sim.device)
        h = cir_to_ofdm_channel(frequencies, a, tau, normalize=True)
        if not torch.isfinite(h).all() or torch.any(h.abs().square().mean(dim=(1, 2, 4, 5, 6)) == 0):
            raise ValueError("One or more UEs have no usable channel")
        directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".npz")
        os.close(fd)
        try:
            np.savez_compressed(tmp, h=h.cpu().numpy(), a=a.cpu().numpy(), tau=tau.cpu().numpy())
            os.replace(tmp, data_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        meta = dict(schema=1, channel_id=row["channel_id"], channel=row["channel"],
                    seed=row["seed"], shape=list(h.shape), sha256=checksum(data_path),
                    generation_spec=generation_spec(cfg, row), generation_spec_sha256=digest(generation_spec(cfg, row)),
                    features=features(sim, h, a, tau), generator=environment(), geometry=extra,
                    normalization="Unit mean channel power per UE over RX/TX antennas, time and frequency",
                    h_axes=["batch", "bs", "rx_port", "ue", "tx_port", "symbol", "subcarrier"])
        write_json(meta_path, meta)
    sim.freeze(h)
    return sim, meta


class Probe:
    def __init__(self, sim, cfg, row, path, channel_sha):
        self.sim, self.cfg, self.row, self.path = sim, cfg, row, Path(path)
        self.sha = channel_sha
        self.points = read_json(path) if self.path.exists() else {}
        if self.points and self.points.get("channel_sha256") != self.sha:
            raise ValueError("Probe cache refers to a different channel")
        self.points.setdefault("channel_sha256", self.sha)
        self.points.setdefault("points", {})

    @torch.no_grad()
    def __call__(self, snr):
        import sionna.phy

        key = f"{snr:.8f}"
        if key in self.points["points"]:
            return self.points["points"][key]

        # Identical random data/noise for both CSI variants at shared SNRs.
        seed = (self.row["seed"] * 1000003 + round(snr * 1e8)) % (2**31 - 1)
        sionna.phy.config.seed = seed
        torch.manual_seed(seed)

        errors = np.zeros(self.sim.cfg.num_ue, dtype=np.int64)
        total = 0
        while total < self.cfg["blocks_per_ue"]:
            batch = min(self.cfg["batch_size"], self.cfg["blocks_per_ue"] - total)
            slot = self.sim.generate_slot(batch, snr, 0.0)
            # decoded / slot["b"]: [batch, UE, TB_bit]
            decoded = self.sim.detect(slot, self.cfg["receiver"], self.row["estimator"])
            diff = (decoded != slot["b"]).reshape(batch, self.sim.cfg.num_ue, -1)
            # A transport block fails if any payload bit differs.
            errors += diff.any(dim=-1).sum(dim=0).cpu().numpy()
            total += batch

        value = dict(errors_per_ue=errors.tolist(), blocks_per_ue=[total] * len(errors))
        self.points["points"][key] = value
        write_json(self.path, self.points)
        print(f"  {self.row['id']} {snr:7.3f} dB: {errors.tolist()}/{total}", flush=True)
        return value
