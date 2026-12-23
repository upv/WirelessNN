"""Project channel adapters and fixed-channel PUSCH transport-block trials.

This is the only part of :mod:`wp_study` that imports Sionna and the project
simulator (:mod:`nr_ul_sim`). It turns one plan row (:func:`wp_study.core.plan`)
into a frozen-channel uplink simulator and measures transport-block errors on it.

Entry points:

* :func:`channel` generates or replays the channel of a row's channel group.
  First use: draw a CIR (3GPP TR 38.901 CDL-B/C/D or UMa/UMi through the
  project simulator, or a Sionna RT scene via :func:`rt_cir`), convert it to
  the OFDM channel ``h [1, 1, RX, UE, A, T, Nfft]`` with
  H(f) = Σ_k a_k e^{−j2πfτ_k} and save ``channels/<channel_id>/channel.npz``
  plus ``channel.json``. Later uses (other modulations/estimators of the same
  group, resumed or merged runs) load the saved grid, so replay does not need
  the channel models or RT at all. Either way the grid is frozen into a
  ``FrozenChannelSimulator`` that expands it over every batch.
* :class:`Probe` runs the full PUSCH chain (TX -> frozen channel -> AWGN ->
  CE -> LMMSE -> demapping -> LDPC) at one SNR with a fixed number of
  transport blocks and counts block errors per UE. Counts are cached on disk.
* :func:`features` computes the scalar channel descriptors stored in the
  channel metadata and used as regression inputs (wp_study.models).

Conventions: each UE's channel has unit mean energy per RE over RX antennas,
UE ports, symbols and all Nfft bins (path loss is normalised out); TX power is
normalised per UE (1/√L per layer); N0 = 10^(−SNR_dB/10) per RX antenna and
RE; no interference (IoT = 0).
"""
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
    """Interpreter, platform, package versions and device; stored with every artifact."""
    packages = {}
    for name in ("numpy", "torch", "sionna", "sionna-rt", "scipy", "scikit-learn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable"
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                cuda=torch.version.cuda, device="cuda" if torch.cuda.is_available() else "cpu")


def simulator(cfg, row):
    """Build the frozen-channel PUSCH simulator for one plan row.

    UE count and rank come from the scenario; every UE has as many antenna
    ports as layers. RT rows build the simulator with a CDL-C model only to
    get the transmitter, receiver and resource grid; the RT channel is
    injected later through ``freeze``. ``dataset_version=2`` selects the
    simulator's power convention (unit total power per UE).
    """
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
        dmrs_additional_position=cfg["dmrs_additional_position"], seed=row["seed"], tx_power_norm="per_ue",
        device=os.environ.get("WP_STUDY_DEVICE", "auto"))
    return FrozenChannelSimulator(sim_cfg, dataset_version=2)


def rt_cir(cfg, row, sim):
    """Ray-trace one uplink drop in a Sionna RT scene and return its CIR.

    Geometry: one receiver "bs" (the gNB) at ``rt.bs_position``; ``UE``
    transmitters at positions drawn uniformly from the ``rt.ue_x`` × ``rt.ue_y``
    box at height ``rt.ue_height`` (NumPy generator seeded by the channel seed),
    each moving along +x at speed_kmh/3.6 m/s and facing the BS. The BS faces
    the first UE. Arrays are planar with half-wavelength spacing in the same
    row/column/polarisation layout as the stochastic models
    (``nr_ul_sim.channels._ARRAY_LAYOUT``): TR 38.901 element pattern at the
    BS, isotropic elements at the UE.

    The CIR is sampled once per OFDM symbol (sampling frequency 1/T_sym, T_sym
    including the cyclic prefix), so the Doppler phase e^{j2πf_D,k·t} of every
    path advances from symbol to symbol. ``normalize_delays=True`` shifts the
    delays so that the first path of each link arrives at τ = 0 (the bulk
    propagation delay is removed, just like path loss is normalised later).

    Returns:
        a: [1, 1, RX, UE, A, K, T] complex path gains (K paths)
        tau: [1, 1, UE, K] path delays in s (synthetic array), or per antenna
            [1, 1, RX, UE, A, K]; invalid paths have τ = −1
        geometry: dict with scene name, UE positions and BS position (m)
    """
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
    # Uplink: the gNB is the RT receiver, the UEs are the RT transmitters.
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
    # paths.cir returns [num_rx=1, RX, UE, A, K, T] gains and delays without a
    # batch axis; [None] adds the batch axis expected by cir_to_ofdm_channel.
    rg = sim.transmitter.resource_grid
    a, tau = paths.cir(sampling_frequency=1/rg.ofdm_symbol_duration,
                       num_time_steps=rg.num_ofdm_symbols, normalize_delays=True, out_type="numpy")
    return torch.as_tensor(np.asarray(a)[None], device=sim.device), torch.as_tensor(np.asarray(tau)[None], device=sim.device), dict(scene=name, ue_positions=locations, bs_position=spec["bs_position"])


def features(sim, h, a, tau):
    """Scalar descriptors of one frozen channel, used later for working-point models.

    Args:
        sim: the row's simulator (for the effective-channel transform).
        h: [1, 1, RX, UE, A, T, Nfft] complex full OFDM channel.
        a: [1, 1, RX, UE, A, K, T] complex CIR path gains.
        tau: CIR path delays in s, [1, 1, UE, K] or [1, 1, RX, UE, A, K].

    Returns:
        dict of floats:
        rms_delay_ns_mean / rms_delay_ns_max: RMS delay spread over UEs (ns);
        freq_corr: adjacent-subcarrier correlation; time_corr: first-to-last
        symbol correlation; condition_db: mean MIMO condition number;
        minimum_gain_db: mean weakest-eigenmode gain; power_variation:
        std/mean of the per-RE channel power.
    """
    # Effective channel as the receiver sees it: used subcarriers only, with
    # precoding and the per-layer power scale applied, batch/receiver axes dropped.
    # h_eff: [RX, UE, L, T, F]
    h_eff = sim.true_channel(h).detach().cpu().numpy()[0, 0]

    # One MIMO matrix per resource element, [T, F, RX, UE·L], and its singular
    # values σ_1 >= ... >= σ_min, [T, F, min(RX, UE·L)].
    matrices = h_eff.transpose(3, 4, 0, 1, 2).reshape(h_eff.shape[-2], h_eff.shape[-1], h_eff.shape[0], -1)
    singular_values = np.linalg.svd(matrices, compute_uv=False)

    power = np.abs(h_eff) ** 2
    energy = float(power.mean())

    # RMS delay spread per UE from the power-delay profile of the CIR:
    # P_k = E|a_k|² over batch, receiver, RX/UE antennas and time; [UE, K]
    # τ_k = delay averaged over the antenna axes (if per antenna), clamped to
    # >= 0 so that invalid RT paths (τ = −1, zero gain) do not count; [UE, K]
    # w_k = P_k / Σ P_k,  τ̄ = Σ w_k τ_k,  τ_rms = √(Σ w_k τ_k² − τ̄²); [UE], in ns
    path_power = a.abs().square().mean(dim=(0, 1, 2, 4, 6)).cpu().numpy()
    path_delay = tau.detach().cpu().numpy()
    path_delay = path_delay.mean(axis=(0, 1, 2, 4)) if path_delay.ndim == 6 else path_delay.mean(axis=(0, 1))
    path_delay = np.maximum(path_delay, 0)
    weights = path_power / np.maximum(path_power.sum(axis=-1, keepdims=True), 1e-30)
    mean_delay = (weights * path_delay).sum(axis=-1)
    rms_delay_ns = np.sqrt(np.maximum((weights * path_delay * path_delay).sum(axis=-1) - mean_delay**2, 0)) * 1e9

    # Uncentered correlation magnitudes normalised by the mean RE power E|h|²:
    # freq_corr = |E[h(t, f) h*(t, f+1)]| / E|h|² (one subcarrier spacing apart,
    # driven by the delay spread), time_corr = |E[h(0, f) h*(T−1, f)]| / E|h|²
    # (first versus last symbol of the slot, driven by the Doppler spread).
    freq_corr = np.abs((h_eff[..., :-1] * h_eff[..., 1:].conj()).mean()) / max(energy, 1e-30)
    time_corr = np.abs((h_eff[..., 0, :] * h_eff[..., -1, :].conj()).mean()) / max(energy, 1e-30)

    # condition_db = E[20·log10(σ_1/σ_min)] over REs (spatial separability of
    # the streams); minimum_gain_db = 10·log10 E[σ_min²] (energy of the weakest
    # eigenmode, which limits linear MIMO detection).
    return dict(
        rms_delay_ns_mean=float(rms_delay_ns.mean()),
        rms_delay_ns_max=float(rms_delay_ns.max()),
        freq_corr=float(freq_corr),
        time_corr=float(time_corr),
        condition_db=float(np.mean(20 * np.log10(np.maximum(singular_values[..., 0], 1e-15)
                                                 / np.maximum(singular_values[..., -1], 1e-15)))),
        minimum_gain_db=float(10 * np.log10(max(float(np.mean(singular_values[..., -1] ** 2)), 1e-30))),
        power_variation=float(power.std() / max(energy, 1e-30)),
    )


def generation_spec(cfg, row):
    """Every input that determines a saved channel; its digest guards replay against mismatches."""
    keys = ("num_rx_ant", "num_prb", "fft_size", "carrier_frequency",
            "subcarrier_spacing_khz", "dmrs_additional_position")
    return dict(grid={k: cfg[k] for k in keys},
                drop={k: row[k] for k in ("channel", "scenario", "seed", "delay_spread_ns", "speed_kmh")},
                rt=cfg["rt"] if row["channel"] == "rt" else None,
                normalization="per_ue", num_symbols=14)


@torch.no_grad()
def channel(cfg, row, root, create=True):
    """Store numeric CIR and the exact full OFDM grid; replay does not need RT.

    Args:
        cfg: validated study configuration.
        row: plan row; only its channel-group fields matter here.
        root: study (or channel bank) directory; artifacts go to
            ``root/channels/<channel_id>/channel.{npz,json}``.
        create: generate the channel when it is missing; False raises instead
            (measure-only runs and dataset generation must reuse saved channels).

    Returns:
        (sim, meta): the simulator with the channel frozen, and the channel
        metadata (checksum, generation spec, features, environment, geometry).
    """
    from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
    from nr_ul_sim.channels import set_system_topology
    sim = simulator(cfg, row)
    directory = Path(root)/"channels"/row["channel_id"]
    meta_path, data_path = directory/"channel.json", directory/"channel.npz"
    if meta_path.exists():
        # Replay: the saved grid must come from the same generation inputs, be
        # bit-identical to the recorded checksum and have the expected geometry
        # h: [1, 1, RX, UE, A, 14, Nfft].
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
        # Draw one CIR sampled once per OFDM symbol:
        # a: [1, 1, RX, UE, A, K, T] path gains, tau: path delays in s.
        # UMa/UMi first need a single-sector UE drop (positions, velocities, LoS
        # state); CDL models draw their clusters directly.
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
        # CIR -> OFDM channel on every FFT bin f_n = n·Δf, n = −Nfft/2 .. Nfft/2 − 1:
        # H(t, f_n) = Σ_k a_k(t) e^{−j2π f_n τ_k}. normalize=True scales each UE so
        # that E|H|² = 1 over RX antennas, UE ports, symbols and all Nfft bins
        # (path loss removed; SNR is then the per-RE receive SNR of each UE).
        # h: [1, 1, RX, UE, A, T, Nfft] complex64
        frequencies = subcarrier_frequencies(cfg["fft_size"], sim.cfg.subcarrier_spacing, device=sim.device)
        h = cir_to_ofdm_channel(frequencies, a, tau, normalize=True)
        if not torch.isfinite(h).all() or torch.any(h.abs().square().mean(dim=(1, 2, 4, 5, 6)) == 0):
            raise ValueError("One or more UEs have no usable channel")
        # Save the grid together with the raw CIR (a, tau) atomically: write a
        # temp .npz in the same directory, then rename. The JSON metadata is
        # written last, so its presence marks a complete channel.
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
    # Every later slot reuses this one realisation (expanded over the batch).
    sim.freeze(h)
    return sim, meta


class Probe:
    """Transport-block error counter for one row on its frozen channel, cached per SNR.

    The cache file (``probes/<row id>.json``) maps an SNR key "%.8f" to
    ``{"errors_per_ue": [UE], "blocks_per_ue": [UE]}`` and records the checksum
    of the channel it was measured on. An interrupted search therefore resumes
    without recomputing any finished SNR point.
    """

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
        """Count block errors per UE over ``blocks_per_ue`` transport blocks at ``snr`` dB."""
        import sionna.phy

        key = f"{snr:.8f}"
        if key in self.points["points"]:
            return self.points["points"][key]

        # Identical random data/noise for both CSI variants at shared SNRs.
        # The stream depends only on the channel seed and the SNR, not on the
        # estimator or the search path: seed = (seed·1000003 + round(SNR·10⁸)) mod (2³¹ − 1).
        seed = (self.row["seed"] * 1000003 + round(snr * 1e8)) % (2**31 - 1)
        sionna.phy.config.seed = seed
        torch.manual_seed(seed)

        # Fixed budget of transport blocks per UE, in batches of at most
        # batch_size slots, each with fresh bits and noise over the frozen
        # channel. decoded, slot["b"]: [batch, UE, Nb] transport-block bits.
        # A block fails if any decoded payload bit differs from the sent one
        # (genie TB error, equivalent to a perfect CRC check).
        errors = np.zeros(self.sim.cfg.num_ue, dtype=np.int64)
        total = 0
        while total < self.cfg["blocks_per_ue"]:
            batch = min(self.cfg["batch_size"], self.cfg["blocks_per_ue"] - total)
            slot = self.sim.generate_slot(batch, snr, 0.0)
            decoded = self.sim.detect(slot, self.cfg["receiver"], self.row["estimator"])
            diff = (decoded != slot["b"]).reshape(batch, self.sim.cfg.num_ue, -1)
            errors += diff.any(dim=-1).sum(dim=0).cpu().numpy()
            total += batch

        value = dict(errors_per_ue=errors.tolist(), blocks_per_ue=[total] * len(errors))
        self.points["points"][key] = value
        write_json(self.path, self.points)
        print(f"  {self.row['id']} {snr:7.3f} dB: {errors.tolist()}/{total}", flush=True)
        return value
