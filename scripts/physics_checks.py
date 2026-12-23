#!/usr/bin/env python3
"""Element-by-element physics report of the simulator (figures + JSON).

    .venv/bin/python scripts/physics_checks.py --outdir reports/physics

Checks every block on its own at 68 PRB: transmitter power and DMRS layout,
channel power-delay profile / delay spread / time / frequency / spatial
correlation for every channel family, noise and interference calibration,
IRC covariance estimators, channel-estimation NMSE versus SNR for every
estimator and the LDPC decoder's error-free operation at high SNR.

The uplink chain is TX -> channel -> noise/interference -> CE -> detection ->
demapping -> LDPC -> metrics. Every ``check_*`` function exercises one or two
of these stages in isolation and writes one section of ``physics_checks.json``
(plus figures in ``--outdir``). The script only *measures* and records the
measured value next to the theoretical one; it does not assert. The pass/fail
tolerances live in ``tests/test_physics.py``, which runs the same measurements
on smaller batches; the tolerances quoted below are the ones of that test.

``main`` runs, in this order (the order fixes the random streams):

- ``check_transmitter``: TB size / code rate (38.214 §5.1.3.2), power per
  port, empty guard bands, DMRS symbols and DMRS power boost (38.211 §6.4.1.1,
  38.214 Table 6.2.2-1).
- ``check_channels``: energy per RE, power-delay profile and RMS delay spread
  against the 38.901 CDL cluster table (TR 38.901 §7.7.1), time correlation
  against Jakes J0(2π f_D Δt), frequency correlation (coherence bandwidth),
  spatial correlation of the 4 gNB antennas.
- ``check_noise_and_interference``: realised SNR and INR against the
  configured values, and the IRC interference-covariance estimators against
  the true covariance.
- ``check_channel_estimation``: NMSE versus SNR of every estimator, the
  calibration of the error variance each estimator reports, and a delay-domain
  picture of the soft / hard window estimators.
- ``check_receivers``: receiver identities (IRC == L-MMSE without
  interference) and error-free decoding at high SNR.

Conventions: unit average channel energy per RE (``normalize_channel=True``),
``N0 = 10^(-SNR_dB/10)`` per RX antenna and RE, IoT is the total interference
power per antenna relative to N0 (``0`` means no interference).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import j0

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from nr_ul_sim import NRUplinkSimulator, SimConfig
from nr_ul_sim.channels import set_system_topology
from nr_ul_sim.interference import (
    interference_scale,
    irc_interference_covariance,
    spatial_covariance_from_channel,
)
from nr_ul_sim.parameters import CHANNEL_ESTIMATORS, snrdb_to_noise_var
from nr_ul_sim.plotting import RECEIVER_STYLE
from nr_ul_sim.pusch import strip_guard_subcarriers

C0 = 299792458.0  # speed of light [m/s]
PRB = 68


def sim_for(**kw) -> NRUplinkSimulator:
    """Simulator at 68 PRB / FFT 1024 (24.5 MHz at 30 kHz), one SNR / IoT point.

    Keyword arguments override the base configuration; every check builds its
    own simulator with an explicit ``seed`` so the sections are reproducible.
    """
    base = dict(num_prb=PRB, fft_size=1024, batch_size=8, max_mc_iter=1,
                num_target_bit_errors=1, snr_db=[10.0], iot_db=[0.0], seed=100)
    base.update(kw)
    return NRUplinkSimulator(SimConfig(**base))


def gen_h(sim: NRUplinkSimulator, batch: int) -> torch.Tensor:
    """Serving channel on the used subcarriers, ``h [B, 1, RX, UE, A, T, F]``.

    UMi / UMa need a new 38.901 drop (UE positions, LSPs) before the channel
    can be generated; CDL has no topology.
    """
    if sim.cfg.channel in ("umi", "uma"):
        set_system_topology(sim.serving_model, sim.cfg, batch, sim.cfg.num_ue)
    return strip_guard_subcarriers(sim.gen_serving(batch), sim.cfg.guard_carriers)


def pdp_of(h_used: torch.Tensor, scs: float):
    """Band-limited power-delay profile and RMS delay spread from H(f).

    The IDFT over the F used subcarriers gives F taps spaced Ts = 1/(F·Δf)
    (≈ 40.8 ns at 816 subcarriers, 30 kHz). Taps n >= F/2 are wrapped negative
    delays τ = (n - F)·Ts: band limitation spreads every cluster into a
    Dirichlet kernel whose sidelobes leak to negative delays. With p_n the PDP
    normalised to Σp = 1:
    τ̄ = Σ p_n τ_n,  τ_rms = √(Σ p_n (τ_n - τ̄)²).

    Args:
        h_used: channel with subcarriers last, ``[..., F]`` complex; the PDP is
            averaged over every leading axis.
        scs: subcarrier spacing Δf [Hz].

    Returns:
        ``(t, pdp, rms)``: delays [s] sorted ascending ``[F]``, normalised PDP
        ``[F]`` and the RMS delay spread [s].
    """
    taps = torch.fft.ifft(h_used, dim=-1)
    n = taps.shape[-1]
    pdp = taps.abs().pow(2).mean(dim=tuple(range(taps.ndim - 1))).cpu().numpy()
    ts = 1.0 / (n * scs)
    t = np.arange(n) * ts
    t[n // 2 :] -= n * ts
    order = np.argsort(t)
    t, pdp = t[order], pdp[order] / pdp.sum()
    mean = (pdp * t).sum()
    rms = float(np.sqrt((pdp * (t - mean) ** 2).sum()))
    return t, pdp, rms


def _np(x):
    return np.asarray(x.detach().cpu() if torch.is_tensor(x) else x)


def cdl_table(sim: NRUplinkSimulator):
    """Cluster delays [s] and linear powers of the CDL model inside ``sim``.

    TR 38.901 Table 7.7.1 gives delays normalised to unit RMS delay spread;
    multiplied by the configured DS, the table's RMS delay spread equals the
    configured DS. Values above 10 ms cannot be seconds, so they are taken as
    normalised and scaled. Powers are renormalised to Σp = 1.
    """
    link = sim.serving_model.links[0]
    delays = _np(link._delays).ravel()
    powers = _np(link._powers).ravel()
    if delays.max() > 1e-2:  # normalised (unit RMS) delays, not seconds
        delays = delays * sim.cfg.delay_spread
    powers = powers / powers.sum()
    return delays, powers


def cir_rms_ds(link, batch: int = 64) -> float:
    """RMS delay spread of the cluster impulse response, antenna pattern included.

    Unlike :func:`pdp_of` this uses the continuous-time path gains a_n and
    delays τ_n of the model (no band limitation): p_n = E|a_n|² averaged over
    batch, antennas and time, normalised to Σp = 1, then
    τ_rms = √(Σ p_n (τ_n - τ̄)²). With omnidirectional elements this equals the
    configured DS (test: within 10 %); the 38.901 element pattern weights the
    clusters by their arrival angle and shrinks it (test: between 0.15× and 1×
    the omni value; CDL-B 100 ns -> about 55 ns).
    """
    a, tau = link(batch, 1, 1.0)
    p = _np(a.abs().pow(2).mean(dim=(0, 1, 2, 3, 4, 6)))
    t = _np(tau[0, 0, 0])
    p = p / p.sum()
    mean = (p * t).sum()
    return float(np.sqrt((p * (t - mean) ** 2).sum()))


def omni_cdl(cfg):
    """Same CDL model as ``cfg`` but with single omnidirectional elements at both ends."""
    from sionna.phy.channel.tr38901 import CDL, AntennaArray

    omni = AntennaArray(num_rows=1, num_cols=1, polarization="single", polarization_type="V",
                        antenna_pattern="omni", carrier_frequency=cfg.carrier_frequency)
    return CDL(model={"cdl-b": "B", "cdl-c": "C"}[cfg.channel], delay_spread=cfg.delay_spread,
               carrier_frequency=cfg.carrier_frequency, ut_array=omni, bs_array=omni,
               direction="uplink", min_speed=cfg.speed_mps, max_speed=cfg.speed_mps)


# --------------------------------------------------------------------------- #

def check_transmitter(out: dict) -> None:
    """Transport block, power and DMRS layout of the PUSCH transmitter -> ``out["transmitter"]``.

    Expected values per row:

    - ``tb_size``: 38.214 §5.1.3.2 with N_RE = min(156, 12·14 - 24)·n_PRB
      (24 DMRS REs per PRB: 2 DMRS symbols × 12 subcarriers, both CDM groups
      without data), N_info = N_RE · R · Q_m · L, then quantisation and the
      TBS table / formula. ``tests/test_physics.py::tbs_38214`` reimplements it
      and requires equality; R is the MCS-table code rate (QPSK 379/1024,
      16QAM 553/1024, 64QAM 567/1024).
    - ``effective_coderate``: TB + CRC bits over the rate-matched bits, < 1.
    - ``power_per_layer``: E|x|² per UE antenna port over the used REs (the
      ports carry the layers one to one); 1/L each with the default 1/√L
      per-layer scaling, so the UE's total power is 1 (test: 1 ± 0.03 for
      rank 1, sum 1 ± 0.05 for rank 2). DMRS symbols average to 1 as well:
      power 2 on one comb, nothing on the other.
    - ``guard_energy``: Σ|x|² over the left guard band, exactly 0.
    - ``dmrs_symbols``: [2, 11] (type A position 2, one additional position).
    - ``dmrs_pilot_power``: max |p|² = 2, the 3 dB DMRS boost for two CDM
      groups without data (38.214 Table 6.2.2-1).
    """
    rows = []
    for mod, rank in (("qpsk", 1), ("qam16", 1), ("qam64", 1), ("qam16", 2)):
        sim = sim_for(modulation=mod, num_layers=rank, batch_size=4)
        tx = sim.transmitter
        x, b = sim.transmit(4)
        # x: [B, UE, A, T, Nfft] -> used: [B, UE, A, T, F]
        used = strip_guard_subcarriers(x, sim.cfg.guard_carriers)
        rows.append({
            "modulation": mod, "rank": rank,
            "mcs": list(sim.cfg.resolved_mcs),
            "target_coderate": float(tx._target_coderate),
            "effective_coderate": float(tx._tb_encoder.coderate),
            "tb_size": int(tx._tb_size),
            "num_codeblocks": int(getattr(tx._tb_encoder, "_num_cbs", 1)),
            "basegraph": str(getattr(tx._tb_encoder._encoder, "_bg", "?")),
            "power_per_layer": used.abs().pow(2).mean(dim=(0, 1, 3, 4)).tolist(),
            "guard_energy": float(x[..., : sim.cfg.guard_carriers[0]].abs().pow(2).sum()),
            "dmrs_symbols": sim.rx.dmrs_syms,
            "dmrs_pilot_power": float(sim.rx.pilot_grid.abs().pow(2).max()),
        })
    out["transmitter"] = rows


def check_channels(out: dict, outdir: Path) -> None:
    """Channel energy, delay, time, frequency and spatial statistics -> four JSON sections.

    Writes ``pdp.png``, ``time_correlation.png``, ``frequency_correlation.png``
    and ``spatial_correlation.png``. Every correlation is a normalised sample
    correlation of the frequency response h of UE 0, port 0.
    """
    # Power-delay profile per channel family. Expected: energy_per_re = E|h|²
    # = 1 (channel normalisation; test ±0.08 CDL, ±0.15 UMi/UMa); almost all
    # PDP energy inside [0, CP] with the normal CP 2.34 µs at 30 kHz (test:
    # > 97 % for CDL-C 300 ns) and only leakage before τ = 0 (test: < 1 % below
    # -0.3 µs). For CDL also the RMS DS of the 38.901 table (= configured DS),
    # of the cluster impulse response with omni elements (≈ configured DS)
    # and with the 38.901 pattern (smaller). The band-limited value measured
    # from H includes the Dirichlet leakage of every cluster and is only
    # loosely comparable (test: 0.5× to 4× the pattern value + 100 ns).
    fams = [("cdl-b", 100.0), ("cdl-c", 300.0), ("umi", None), ("uma", None)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    rows = []
    for ax, (chan, ds) in zip(axes.ravel(), fams):
        sim = sim_for(channel=chan, delay_spread_ns=ds, batch_size=32, seed=5)
        h = gen_h(sim, 32)
        # h: [B, 1, RX, UE, A, T, F]
        energy = float(h.abs().pow(2).mean())
        # PDP of UE 0, port 0, OFDM symbol 0, averaged over batch and RX antennas.
        t, pdp, rms = pdp_of(h[:, 0, :, 0, 0, 0, :], sim.cfg.subcarrier_spacing)
        ax.semilogy(t * 1e6, np.maximum(pdp, 1e-7), lw=1.2, label=f"measured PDP, RMS DS {rms*1e9:.0f} ns")
        row = {"channel": chan, "energy_per_re": energy, "rms_ds_measured_ns": rms * 1e9,
               "energy_before_zero": float(pdp[t < -0.05e-6].sum()),
               "energy_beyond_cp_2p34us": float(pdp[t > 2.34e-6].sum())}
        if ds is not None:
            d, p = cdl_table(sim)
            ax.stem(d * 1e6, p, linefmt="C3-", markerfmt="C3.", basefmt=" ", label="38.901 clusters")
            mean = (p * d).sum()
            row["rms_ds_table_ns"] = float(np.sqrt((p * (d - mean) ** 2).sum()) * 1e9)
            row["configured_ds_ns"] = ds
            row["rms_ds_cir_with_38901_pattern_ns"] = cir_rms_ds(sim.serving_model.links[0]) * 1e9
            row["rms_ds_cir_omni_ns"] = cir_rms_ds(omni_cdl(sim.cfg)) * 1e9
        ax.axvline(2.34, color="grey", ls=":", label="normal CP 2.34 us")
        ax.set_xlim(-1.5, 5)
        ax.set_ylim(1e-6, 1)
        ax.set_title(f"{chan.upper()}  E|h|^2/RE = {energy:.3f}")
        ax.set_xlabel("delay [us]")
        ax.set_ylabel("normalised power")
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.legend(fontsize=7)
        rows.append(row)
    fig.suptitle("Power-delay profile of the generated channels (68 PRB, 24.5 MHz band)")
    fig.tight_layout()
    fig.savefig(outdir / "pdp.png", dpi=140)
    plt.close(fig)
    out["channel_pdp"] = rows

    # Time correlation over one slot against the Jakes (Clarke) model. For an
    # isotropic Doppler spectrum E[h(t+Δt) h*(t)] / E|h|² = J0(2π f_D Δt) with
    # the maximum Doppler f_D = v·f_c / c and Δt = lag · T_sym, T_sym the OFDM
    # symbol duration including the CP (≈ 35.7 µs at 30 kHz). The measured
    # value averages h[t+lag]·conj(h[t]) over every start symbol t < 14 - lag,
    # batch, RX antennas and subcarriers:
    # ρ(lag) = |mean(h[t+lag] h*[t])| / mean|h|².
    # CDL-C clusters do not form an isotropic spectrum, so J0 is a reference
    # that holds at small f_D·Δt (test: lag 13 within ±0.03 at 3 and 10 km/h).
    fig, ax = plt.subplots(figsize=(7, 4.2))
    rows = []
    for speed in (3.0, 10.0, 30.0, 120.0):
        sim = sim_for(channel="cdl-c", speed_kmh=speed, batch_size=32, seed=8)
        h = gen_h(sim, 32)[:, 0, :, 0, 0]
        # h: [B, RX, T, F] (UE 0, port 0)
        rg = sim.transmitter.resource_grid
        fd = speed / 3.6 * sim.cfg.carrier_frequency / C0
        lags = np.arange(14)
        rho = []
        for lag in lags:
            num = (h[..., lag:, :] * h[..., : 14 - lag, :].conj()).mean()
            rho.append(float((num / h.abs().pow(2).mean()).abs()))
        theory = j0(2 * np.pi * fd * lags * rg.ofdm_symbol_duration)
        line, = ax.plot(lags, rho, "o", ms=4, label=f"{speed:g} km/h measured")
        ax.plot(lags, theory, "-", color=line.get_color(), lw=1, label=f"{speed:g} km/h J0(2 pi fd t)")
        rows.append({"speed_kmh": speed, "fd_hz": fd, "rho_lag13": rho[13], "j0_lag13": float(theory[13])})
    ax.set_xlabel("OFDM symbol lag")
    ax.set_ylabel("|time correlation|")
    ax.set_title("Time correlation over one slot vs Jakes (CDL-C, 3.5 GHz)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(outdir / "time_correlation.png", dpi=140)
    plt.close(fig)
    out["time_correlation"] = rows

    # Frequency correlation versus subcarrier lag Δk (0 ... 196 in steps of 4):
    # ρ(Δk) = |mean(h[k+Δk] h*[k])| / mean|h|², averaged over batch, RX
    # antennas and k. Theory: the magnitude of the Fourier transform of the
    # PDP, |Σ_n p_n exp(-j2π Δf τ_n)| with Δf = Δk · 30 kHz, so it decays faster
    # for a larger delay spread (rule of thumb: 50 % coherence bandwidth
    # ≈ 1 / (5 τ_rms)). ``coherence_bw_50pct_hz`` is the first lag with ρ < 0.5
    # times 30 kHz (the subcarrier spacing is hard-coded here and in the
    # MHz axis), ``None`` if ρ stays above 0.5 up to 5.9 MHz. Test: CDL-C at
    # lag 40 (1.2 MHz): ρ > 0.95 for 30 ns and at least 0.1 lower for 300 ns.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    rows = []
    for chan, ds in (("cdl-c", 30.0), ("cdl-c", 100.0), ("cdl-c", 300.0), ("cdl-b", 100.0), ("umi", None), ("uma", None)):
        sim = sim_for(channel=chan, delay_spread_ns=ds, batch_size=32, seed=9)
        h = gen_h(sim, 32)[:, 0, :, 0, 0, 0]
        # h: [B, RX, F] (UE 0, port 0, OFDM symbol 0)
        lags = np.arange(0, 200, 4)
        rho = []
        for lag in lags:
            num = (h[..., lag:] * h[..., : h.shape[-1] - lag].conj()).mean()
            rho.append(float((num / h.abs().pow(2).mean()).abs()))
        label = f"{chan} {ds:g} ns" if ds else chan
        ax.plot(lags * 0.03, rho, label=label)
        half = lags[np.argmax(np.asarray(rho) < 0.5)] * 30e3 if min(rho) < 0.5 else None
        rows.append({"channel": chan, "ds_ns": ds, "coherence_bw_50pct_hz": half})
    ax.set_xlabel("frequency lag [MHz]")
    ax.set_ylabel("|frequency correlation|")
    ax.set_title("Frequency correlation of the channel (coherence bandwidth)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "frequency_correlation.png", dpi=140)
    plt.close(fig)
    out["frequency_correlation"] = rows

    # Spatial correlation of the 4 gNB antennas for UE 0, port 0:
    # R = mean over REs and batch of h hᴴ, [RX, RX]; |ρ_ij| = |R_ij| / √(R_ii R_jj).
    # Expected: |ρ_ii| = 1, symmetric; the cross-polarised pairs (0,1) and
    # (2,3) weakly correlated (test, CDL-C: smallest off-diagonal < 0.6) and
    # no fully correlated pair (largest off-diagonal < 0.95). The loops
    # assume 4 RX antennas.
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    rows = []
    for ax, (chan, ds) in zip(axes, fams):
        sim = sim_for(channel=chan, delay_spread_ns=ds, batch_size=32, seed=12)
        h = gen_h(sim, 32)
        r = spatial_covariance_from_channel(h[..., :1, :1, :, :]).mean(dim=0).cpu()
        # r: [RX, RX] complex
        d = r.diagonal().real.sqrt()
        rho = (r / torch.outer(d, d)).abs().numpy()
        im = ax.imshow(rho, vmin=0, vmax=1, cmap="viridis")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", color="w" if rho[i, j] < 0.6 else "k", fontsize=8)
        ax.set_title(f"{chan.upper()} |rho| rx antennas")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        rows.append({"channel": chan, "abs_corr": rho.tolist(),
                     "note": "1x2 dual-polarised panel: (0,1) and (2,3) are the two polarisations of one column"})
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(outdir / "spatial_correlation.png", dpi=140)
    plt.close(fig)
    out["spatial_correlation"] = rows


def check_noise_and_interference(out: dict) -> None:
    """SNR / INR calibration and IRC covariance estimators -> three JSON sections."""
    # SNR calibration. The noiseless reference passes *fresh* PUSCH data x'
    # through the slot's channel, so P_sig = E|H x'|² estimates the received
    # signal power (≈ 1: unit TX power, unit channel energy; test 1 ± 0.15) and
    # P_y = E|y|² = P_sig + N0 for independent noise (test: 1 + N0 within 10 %).
    # Hence noise_var_measured = P_y - P_sig should equal N0 = 10^(-SNR/10) and
    # snr_realised_db = 10·log10(P_sig / (P_y - P_sig)) the configured SNR. At
    # high SNR the difference is small against the Monte-Carlo spread of the
    # two signal powers, so the 20 dB row is noisy (the denominator is clamped
    # at 1e-12).
    sim = sim_for(batch_size=8, seed=21)
    rows = []
    for snr in (-10.0, 0.0, 10.0, 20.0):
        slot = sim.generate_slot(8, snr, 0.0)
        clean = sim.apply_channel(sim.transmit(8)[0], slot["h"])
        # clean, slot["y"]: [B, 1, RX, T, Nfft]; compared on the F used subcarriers
        no = snrdb_to_noise_var(snr)
        y = strip_guard_subcarriers(slot["y"], sim.cfg.guard_carriers)
        sig = strip_guard_subcarriers(clean, sim.cfg.guard_carriers)
        p_sig, p_y = float(sig.abs().pow(2).mean()), float(y.abs().pow(2).mean())
        rows.append({"snr_db": snr, "signal_power": p_sig, "noise_var_expected": no,
                     "noise_var_measured": p_y - p_sig,
                     "snr_realised_db": 10 * math.log10(p_sig / max(p_y - p_sig, 1e-12))})
    out["snr_calibration"] = rows

    # INR calibration. Each of the N_s = I · A interferer streams has unit
    # symbol power and a unit-energy channel, so the unscaled interference
    # power per RX antenna is N_s. Scaling by interference_scale =
    # √(INR · N0 / N_s), INR = 10^(IoT/10), makes the total power INR · N0:
    # inr_realised_db = 10·log10(E|s·y_i|² / N0) should equal iot_db
    # (test: ±0.6 dB).
    rows = []
    for num_int, rank in ((1, 1), (2, 1), (3, 1), (2, 2)):
        sim = sim_for(num_interferers=num_int, num_layers=rank, modulation="qam16", batch_size=8, seed=31)
        cfg = sim.cfg
        no = snrdb_to_noise_var(10.0)
        h_i = sim.gen_int(8)
        y_i = strip_guard_subcarriers(sim.apply_channel(sim.interferer_grid(8, h_i), h_i), cfg.guard_carriers)
        # y_i: [B, 1, RX, T, F], unscaled interference
        for iot in (5.0, 10.0, 20.0):
            p = float((interference_scale(no, iot, cfg.num_interferer_streams) * y_i).abs().pow(2).mean())
            rows.append({"num_interferers": num_int, "ue_ant": cfg.resolved_ue_ant, "iot_db": iot,
                         "inr_realised_db": 10 * math.log10(p / no)})
    out["inr_calibration"] = rows

    # IRC interference covariance estimators against the truth, [B, RX, RX]:
    # - perfect (truth): R_true = INR · N0 / N_s · mean_RE(H_int H_intᴴ), so
    #   tr(R_true) ≈ RX · INR · N0 = 4 · 10^(IoT/10) · N0;
    # - residual: sample covariance of y - Ĥ p on the DMRS REs minus N0 I.
    #   With the true channel it contains only interference and noise (test:
    #   relative error < 0.35, trace within 30 %); with an estimated channel
    #   the CE error adds to it, so trace_residual > trace_true is expected;
    # - estimated: R_yy - N0 I over the whole grid. It still contains the
    #   serving signal H Hᴴ, so a large error is expected (kept for backwards
    #   compatibility).
    # rel_error = mean over the batch of ‖R - R_true‖_F / ‖R_true‖_F; every
    # estimate is projected onto the positive semi-definite cone.
    rows = []
    for iot in (10.0, 20.0):
        for est_name in ("perfect", "ls_lin", "ls_soft_window"):
            sim = sim_for(num_interferers=2, batch_size=4, seed=41, channel_estimators=(est_name,))
            cfg = sim.cfg
            no = snrdb_to_noise_var(15.0)
            slot = sim.generate_slot(4, 15.0, iot)
            sim.estimate_csi(slot)
            h_hat = slot["h_perf"] if est_name == "perfect" else slot["h_hat"]
            r_true = irc_interference_covariance(slot["h_int"], slot["y"], no, iot, "perfect")
            r_res = irc_interference_covariance(
                slot["h_int"], slot["y"], no, iot, "residual", h_hat=h_hat,
                pilot_grid=sim.rx.pilot_grid, dmrs_syms=sim.rx.dmrs_syms, guard_carriers=cfg.guard_carriers)
            r_est = irc_interference_covariance(slot["h_int"], slot["y"], no, iot, "estimated")
            rel = lambda r: float(((r - r_true).norm(dim=(1, 2)) / r_true.norm(dim=(1, 2))).mean())
            rows.append({"iot_db": iot, "csi_for_residual": est_name,
                         "rel_error_residual": rel(r_res), "rel_error_estimated_ryy": rel(r_est),
                         "trace_true": float(r_true.diagonal(dim1=1, dim2=2).real.sum(-1).mean()),
                         "trace_residual": float(r_res.diagonal(dim1=1, dim2=2).real.sum(-1).mean())})
    out["irc_covariance"] = rows


def check_channel_estimation(out: dict, outdir: Path) -> None:
    """NMSE versus SNR of every estimator, and a delay-domain view of the windowed LS.

    For each scenario (CDL-C 300 ns 1 UE, CDL-B 100 ns 2 UE, UMa 1 UE) and
    SNR, every estimator runs on the same slot (a new simulator with the same
    seed at every SNR). With h the true effective channel (``"perfect"``
    entry, precoding and power scaling included) and ĥ an estimate, both
    ``[B, 1, RX, UE, L, T, F]``:

    - NMSE_dB = 10·log10(mean|ĥ - h|² / mean|h|²) over all elements;
    - ``reported_over_measured_err_var`` = mean(err_var) / mean|ĥ - h|², the
      error variance the estimator reports (the detector adds it to the noise)
      over the measured MSE: 1 is calibrated, > 1 pessimistic, < 1 optimistic.

    Writes ``ce_nmse_vs_snr.png`` and ``ce_tap_domain.png``.
    """
    ests = tuple(CHANNEL_ESTIMATORS)
    snrs = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    rows = []
    for ax, (chan, ds, nue) in zip(axes, (("cdl-c", 300.0, 1), ("cdl-b", 100.0, 2), ("uma", None, 1))):
        curves = {e: [] for e in ests if e != "perfect"}
        calib = {e: [] for e in curves}
        for snr in snrs:
            sim = sim_for(channel=chan, delay_spread_ns=ds, num_ue=nue, batch_size=4, seed=2,
                          receivers=("irc",), channel_estimators=ests, snr_db=[snr])
            slot = sim.generate_slot(4, snr, 0.0)
            sim.estimate_csi(slot)
            hp = slot["csi"]["perfect"][0]
            for e in curves:
                h, err = slot["csi"][e]
                mse = float((h - hp).abs().pow(2).mean())
                curves[e].append(10 * math.log10(mse / float(hp.abs().pow(2).mean())))
                calib[e].append(float(err.mean()) / mse)
        for e, vals in curves.items():
            st = RECEIVER_STYLE[e]
            ax.plot(snrs, vals, marker=st["marker"], color=st["color"], label=st["label"], ms=4)
        ax.set_title(f"{chan.upper()} {f'{ds:g} ns' if ds else ''} {nue} UE")
        ax.set_xlabel("SNR per antenna [dB]")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(fontsize=7)
        rows.append({"channel": chan, "ds_ns": ds, "num_ue": nue, "snr_db": snrs,
                     "nmse_db": curves, "reported_over_measured_err_var": calib})
    axes[0].set_ylabel("NMSE [dB]")
    fig.suptitle("Channel-estimation NMSE vs SNR, 68 PRB, DMRS type-1 add-pos 1")
    fig.tight_layout()
    fig.savefig(outdir / "ce_nmse_vs_snr.png", dpi=140)
    plt.close(fig)
    out["channel_estimation"] = rows

    # Delay-domain picture of the DMRS LS estimate and of both windows at 5 dB.
    # The LS estimate at the pilots is despread (OCC/CDM) to one value per
    # block of 4 subcarriers: M = F/4 = 204 blocks per DMRS symbol. Its IDFT
    # over M has the tap spacing est.tap_spacing_s = 1/(F·Δf) and an alias range
    # M·Ts = 1/(4Δf) ≈ 8.3 µs; taps k >= ceil(M/2) are negative delays
    # (kk = k - M). Plotted, all for UE 0 / layer 0:
    # - LS tap power, averaged over batch, RX antennas and DMRS symbols;
    # - true channel taps: the perfect channel on DMRS symbol 2 sampled at the
    #   block centres 1::4 (the block centre of CDM group 0), same IDFT;
    # - noise per tap = mean pilot error variance / M (the IDFT spreads white
    #   noise evenly over the M taps);
    # - the hard window (taps kept) and the soft-window gain
    #   g_k = clip((P_k - η·σ²_tap) / P_k, 0, 1) of the estimator.
    sim = sim_for(channel="cdl-c", delay_spread_ns=300.0, batch_size=1, seed=2, receivers=("irc",),
                  channel_estimators=("perfect", "ls_hard_window", "ls_soft_window"), snr_db=[5.0])
    slot = sim.generate_slot(1, 5.0, 0.0)
    sim.estimate_csi(slot)
    est = sim.rx.estimators["ls_soft_window"]
    y_p = est._extract_pilots(slot["y"])
    h_p, err_p = est.estimate_at_pilot_locations(y_p, slot["no"])
    err_p = torch.broadcast_to(err_p, h_p.shape)
    blk = est._block_estimates(h_p)
    # blk: [B, 1, RX, UE, L, D, M]
    taps = torch.fft.ifft(blk, dim=-1)
    power = taps.abs().pow(2).mean(dim=(0, 1, 2, 5))[0, 0].cpu().numpy()
    # power, gain, true_p: [M]
    gain = est._tap_gains(taps, est._block_estimates(err_p.to(h_p.dtype)).real)[0, 0, 0, 0, 0, 0].cpu().numpy()
    hp = slot["csi"]["perfect"][0][..., 2, 1::4]
    true_p = torch.fft.ifft(hp, dim=-1).abs().pow(2).mean(dim=(0, 1, 2, 3, 4)).cpu().numpy()
    m = len(power)
    k = np.arange(m)
    kk = np.where(k < (m + 1) // 2, k, k - m)
    order = np.argsort(kk)
    noise_tap = float(err_p.mean()) / m
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.semilogy(kk[order] * est.tap_spacing_s * 1e6, true_p[order], "k-", lw=1, label="true channel taps")
    ax.semilogy(kk[order] * est.tap_spacing_s * 1e6, power[order], "C0.", ms=3, label="LS taps at 5 dB SNR")
    ax.axhline(noise_tap, color="grey", ls=":", label="noise per tap")
    win = est._window.cpu().numpy()
    ax.fill_between(kk[order] * est.tap_spacing_s * 1e6, 1e-9, 10, where=win[order] > 0, color="C3", alpha=0.08, label="hard window")
    ax2 = ax.twinx()
    ax2.plot(kk[order] * est.tap_spacing_s * 1e6, gain[order], "C2-", lw=0.9, label="soft-window gain")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("soft gain")
    ax.set_ylim(1e-7, 1)
    ax.set_xlabel("delay [us]")
    ax.set_ylabel("tap power")
    ax.set_title("Delay-domain view of the DMRS LS estimate (CDL-C 300 ns, 68 PRB)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(outdir / "ce_tap_domain.png", dpi=140)
    plt.close(fig)


def check_receivers(out: dict) -> None:
    """Receiver identities and error-free decoding -> ``out["receivers"]``.

    1. At 30 dB SNR without interference every receiver (MR, L-MMSE, ideal
       MMSE, ZF, IRC) decodes 2 UEs without a single bit error (BER 0 for
       every receiver; ``blocks`` = iterations × batch × UEs = 16).
    2. Without interference R_iot = 0, so the IRC noise-plus-interference
       covariance N0 I + R_iot is the white N0 I that L-MMSE assumes: the
       detected bits must be bit-exactly equal.
    3. With one interferer at IoT 20 dB and 10 dB SNR, IRC (4 RX antennas
       can null the interferer's stream) must have a lower BER than L-MMSE,
       which treats the interference as white.
    """
    rows = []
    sim = sim_for(receivers=("mr", "lmmse", "ideal_mmse", "zf", "irc"), num_ue=2, batch_size=4, seed=53, max_mc_iter=2)
    stats = sim.measure_point(30.0, 0.0)
    rows.append({"check": "all receivers error-free at 30 dB, 2 UE",
                 "ber": {k: s.ber for k, s in stats.items()}, "blocks": {k: s.num_blocks for k, s in stats.items()}})
    sim = sim_for(receivers=("lmmse", "irc"), batch_size=2, seed=51)
    slot = sim.generate_slot(2, 5.0, 0.0)
    sim.estimate_csi(slot)
    rows.append({"check": "IRC == LMMSE without interference (bit-exact)",
                 "equal": bool(torch.equal(sim.detect(slot, "lmmse"), sim.detect(slot, "irc")))})
    sim = sim_for(receivers=("lmmse", "irc"), num_interferers=1, batch_size=4, seed=54, max_mc_iter=4)
    stats = sim.measure_point(10.0, 20.0)
    rows.append({"check": "IRC vs L-MMSE under 20 dB coloured interference at 10 dB SNR",
                 "ber": {k: s.ber for k, s in stats.items()}})
    out["receivers"] = rows


def main() -> int:
    """Run every check in a fixed order and write ``<outdir>/physics_checks.json``."""
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=Path, default=Path("physics_out"))
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    out: dict = {"prb": PRB, "device": str(sim_for().device)}
    t0 = time.time()
    for name, fn in (("transmitter", lambda: check_transmitter(out)),
                     ("channels", lambda: check_channels(out, args.outdir)),
                     ("noise_interference", lambda: check_noise_and_interference(out)),
                     ("channel_estimation", lambda: check_channel_estimation(out, args.outdir)),
                     ("receivers", lambda: check_receivers(out))):
        t = time.time()
        fn()
        print(f"{name:20s} done in {time.time() - t:.1f} s")
    out["duration_s"] = time.time() - t0
    (args.outdir / "physics_checks.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {args.outdir / 'physics_checks.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
