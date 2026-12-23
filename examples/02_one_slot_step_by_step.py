#!/usr/bin/env python3
"""One PUSCH slot, block by block:  python examples/02_one_slot_step_by_step.py

Opens the simulator up: instead of ``sim.run()`` it calls the stages that
``run()`` chains for every Monte-Carlo iteration and prints what each one
produces — tensor shapes, powers, channel-estimation error and the BER of every
receiver on the very same slot. Runs on a CPU in a few seconds (8 PRB).

    transmit -> channel -> + interference + noise -> channel estimation
             -> interference covariance (IRC) -> equalise -> LDPC decode

The scenario: two UEs (MU-MIMO, rank 1 each) on the same 8 PRB, a 4-antenna gNB,
CDL-C, 16QAM, and one other-cell interferer at IoT = 10 dB. Each numbered block
below is one stage; its comment says what the stage computes, the tensor layout
it produces (see the shape letters below) and the formula behind it.

Shape letters: B slots, UE co-scheduled UEs, A UE antenna ports, L layers per UE,
RX gNB antennas (the Sionna receiver axis of size 1 is written ``1``), T = 14 OFDM
symbols, Nfft FFT bins including guard bands, F = 12 · NUM_PRB used subcarriers,
Nb transport-block bits per UE.

Conventions: the channel has unit average energy per resource element (RE),
N0 = 10^(-SNR_dB/10) per RX antenna and RE, IoT is the total other-cell
interference power per antenna relative to N0 (0 = none), and each UE's power is
split over its layers (amplitude 1/√L per layer).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import torch  # noqa: E402

from nr_ul_sim import NRUplinkSimulator, SimConfig  # noqa: E402
from nr_ul_sim.interference import irc_interference_covariance  # noqa: E402
from nr_ul_sim.pusch import strip_guard_subcarriers  # noqa: E402

SNR_DB = 12.0   # per receive antenna, per resource element, for one UE
IOT_DB = 10.0   # total other-cell interference over thermal noise (0 = none)
BATCH = 8       # slots simulated in parallel

cfg = SimConfig(
    channel="cdl-c",
    num_ue=2,                # two co-scheduled UEs (MU-MIMO)
    num_layers=1,            # rank 1 each
    num_rx_ant=4,
    modulation="qam16",
    num_prb=8,               # 68 is the full allocation; 8 keeps this instant
    num_interferers=1,
    receivers=("mr", "zf", "lmmse", "irc"),
    channel_estimators=("perfect", "ls_lin", "lmmse_exp"),
    seed=1,
)
# Building the simulator seeds Sionna, torch and NumPy from cfg.seed and creates
# the PUSCH transmitter, the receiver chain (every estimator and detector) and the
# Sionna channel generators for the serving UEs and the interferers.
sim = NRUplinkSimulator(cfg)


def power(x: torch.Tensor) -> float:
    """Mean power E[|x|²] over every element of ``x``."""
    return float(x.abs().pow(2).mean())


def shape(x: torch.Tensor) -> str:
    return str(list(x.shape))


print(f"device: {sim.device}")
print(f"grid: {cfg.num_prb} PRB = {cfg.num_used_subcarriers} used subcarriers, FFT {cfg.fft_size}, "
      f"guards {cfg.guard_carriers}, {cfg.num_ofdm_symbols} OFDM symbols")
print(f"DMRS on OFDM symbols {sim.rx.dmrs_syms}; MCS (table, index) = {cfg.resolved_mcs}")

# 1) Transmitter: random bits -> LDPC -> QAM -> layers -> grid with DMRS ------
# Sionna's PUSCHTransmitter draws one random transport block per UE and slot, adds
# the CRC, LDPC-encodes and rate-matches it (TS 38.212 clause 6.2), scrambles and
# maps it to QAM symbols, maps the symbols to L layers and places them on the OFDM
# resource grid around the DMRS pilots (type 1, TS 38.211 clause 6.4.1.1). Guard
# bins stay zero. sim.transmit() then scales every layer by 1/√L.
# bits: [B, UE, Nb] float 0/1;  x: [B, UE, A, T, Nfft] complex64
x, bits = sim.transmit(BATCH)
print("\n1) transmit")
print(f"   bits  {shape(bits)}   [batch, UE, transport-block bits]")
print(f"   x     {shape(x)}   [batch, UE, UE antenna, OFDM symbol, FFT bin]")

# 2-3) Channel, interference and noise -------------------------------------------
# generate_slot() draws fresh bits, serving and interferer channels and returns
# everything the receiver (and a genie) could want. It is a new batch: the x
# printed above is not reused. Inside it:
#   * the serving channel h is a frequency-domain CDL realisation per subcarrier
#     and OFDM symbol (one complex gain per RE, Doppler included), normalised to
#     unit average energy per RE;  h: [B, 1, RX, UE, A, T, Nfft] complex64
#   * the interferers send unit-power Gaussian symbols on the used subcarriers
#     through their own channel h_int (same layout, UE axis = interferers);
#   * y = H x + √(INR·N0 / streams) · H_int x_int + w,  w ~ CN(0, N0) per RE,
#     with INR = 10^(IoT_dB/10) and N0 = 10^(-SNR_dB/10); dividing by the number
#     of interferer streams makes the total interference power per antenna INR·N0.
#     y: [B, 1, RX, T, Nfft] complex64
slot = sim.generate_slot(BATCH, SNR_DB, IOT_DB)
h, h_int, y, no = slot["h"], slot["h_int"], slot["y"], slot["no"]
print("\n2) channel (frequency domain, one tap per subcarrier)")
print(f"   h     {shape(h)}   [batch, 1, RX ant, UE, UE ant, symbol, FFT bin]")
print(f"   h_int {shape(h_int)}   same layout for the interferers")
print(f"   mean |h|^2 on the used band = {power(strip_guard_subcarriers(h, cfg.guard_carriers)):.3f}"
      "   (normalised to 1)")
print("\n3) received grid  y = H x + sqrt(INR N0 / streams) H_int x_int + noise")
print(f"   y     {shape(y)}   [batch, 1, RX ant, symbol, FFT bin]")
print(f"   N0 = 10^(-SNR/10) = {no:.4f};   interference power = INR x N0 = "
      f"{10 ** (IOT_DB / 10) * no:.4f} per antenna")

# 4) Channel estimation ------------------------------------------------------------
# Every estimator sees only y and N0. The DMRS estimators start with least squares
# on the pilot REs: the pilot p is known, so h_ls[k] = y[k] · conj(p[k]) / |p[k]|².
# With DMRS type 1 two layers share a CDM group and are separated by their
# orthogonal cover code (OCC): averaging the two pilots of a 4-subcarrier block
# with the right signs cancels the other layer (exact only if the channel is flat
# over the block). The estimators differ in how they fill the data REs:
#   ls_lin     linear interpolation of the LS values in frequency and over time;
#   lmmse_exp  Sionna's PUSCH LMMSE, in frequency then in time, with a prior
#              built from an exponential power-delay profile of the configured
#              RMS delay spread, h_hat = R_hp (R_pp + σ² I)⁻¹ h_ls;
#   perfect    the true channel (genie), error variance 0.
# err_var is the estimator's own estimate of E|h_hat − h|² per RE, which the
# detector adds to the noise covariance. h_perf is the true channel as the
# detector sees it: guard bins removed, precoding and 1/√L applied.
# h_hat, h_perf: [B, 1, RX, UE, L, T, F] complex64
# NMSE = E|h_hat − h|² / E|h|², printed as 10·log10(NMSE) dB; the NMSE is clamped
# at 1e-12, so "perfect" shows −120 dB. ls_lin reports N0 / 4, the noise of one
# despread LS value (pilot power |p|² = 2, two pilots averaged).
sim.estimate_csi(slot)                       # fills slot["csi"][name] = (h_hat, err_var)
h_true = slot["h_perf"]                      # true channel on the used subcarriers
print("\n4) channel estimation  (NMSE = |h_hat - h|^2 / |h|^2)")
print(f"   h_hat {shape(h_true)}   [batch, 1, RX ant, UE, stream, symbol, used subcarrier]")
for name, (h_hat, err_var) in slot["csi"].items():
    nmse = power(h_hat - h_true) / power(h_true)
    nmse_db = 10 * torch.log10(torch.tensor(max(nmse, 1e-12))).item()
    print(f"   {name:10s} NMSE = {nmse_db:7.2f} dB   reported error variance = {float(err_var.mean()):.4f}")

# 5) Interference covariance used by IRC -------------------------------------------
# IRC (interference rejection combining) is an L-MMSE whose noise covariance is
# N0 I + R_iot instead of N0 I. With the default method "perfect" (genie)
# R_iot = INR·N0 / streams · E[H_int H_intᴴ], with H_int [RX, streams] at one RE
# and E[.] the mean over all REs (OFDM symbols × FFT bins) of the slot.
# r_iot: [B, RX, RX] complex. Its eigenvalues / N0 show the spatial structure:
# one interferer stream gives one dominant eigenvalue; the others are smaller but
# not zero because H_int changes across the subcarriers and symbols averaged.
r_iot = irc_interference_covariance(h_int, y, no, IOT_DB, method=cfg.iot_cov)
eig = torch.linalg.eigvalsh(r_iot[0]).flip(0)
print(f"\n5) IRC covariance R_iot {shape(r_iot)} (method '{cfg.iot_cov}')")
print("   eigenvalues / N0 of slot 0: " + ", ".join(f"{float(e) / float(no):.2f}" for e in eig)
      + "   <- few strong directions = interference IRC can null")

# 6) Equalise + demap + LDPC decode, every receiver on this same slot ---------
# sim.detect() runs Sionna's LinearDetector per data RE, with H = h_hat at that
# RE ([RX, UE·L], every stream of every UE) and S = N0 I + the CE error
# covariance from err_var (+ R_iot for IRC):
#   mr     matched filter, x̂ = diag(HᴴH)⁻¹ Hᴴ y (does not separate the UEs);
#   zf     zero forcing, x̂ = (HᴴH)⁻¹ Hᴴ y;
#   lmmse  G = Hᴴ (HHᴴ + S)⁻¹, x̂ = diag(GH)⁻¹ G y (unbiased L-MMSE);
#   irc    lmmse with S = N0 I + CE error + R_iot (whitens the interference).
# Each equaliser also returns the post-equalisation noise variance of every
# stream; a max-log demapper turns x̂ into one LLR per coded bit, the layer
# demapper collects the LLRs of each UE, and the TB decoder descrambles,
# rate-recovers and LDPC-decodes them (belief propagation) into b_hat [B, UE, Nb].
# BER = fraction of wrong bits; BLER = fraction of transport blocks (one per slot
# and UE) with at least one wrong bit.
print(f"\n6) detection: BER / BLER on these {BATCH} slots (SNR {SNR_DB} dB, IoT {IOT_DB} dB)")
print(f"   {'receiver':8s} " + " ".join(f"{e:>22s}" for e in cfg.channel_estimators))
for receiver in cfg.receivers:
    cells = []
    for estimator in cfg.channel_estimators:
        b_hat = sim.detect(slot, receiver, estimator)
        err = b_hat != slot["b"]                                       # [B, UE, Nb] bool
        bler = err.reshape(-1, err.shape[-1]).any(dim=1).float().mean()
        cells.append(f"{float(err.float().mean()):.2e} / {float(bler):.2f}")
    print(f"   {receiver:8s} " + " ".join(f"{c:>22s}" for c in cells))

# The working point interpolates log10(BER) linearly between the two SNR points
# that bracket the target (nr_ul_sim.metrics.working_point_snr).
print("\nsim.run() repeats steps 1-6 until enough errors are counted, for every SNR and IoT value,")
print("then interpolates the working point: the SNR where BER = 0.01 (and where BLER = 0.1).")
