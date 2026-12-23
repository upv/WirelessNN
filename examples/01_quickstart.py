#!/usr/bin/env python3
"""First simulation:  python examples/01_quickstart.py

Edit the knobs below and run. Sweeps the SNR for the chosen receivers and
channel estimators, prints the working points (SNR where BER = TARGET_BER) and
writes a JSON plus BER/BLER figures to OUTDIR. With the defaults it takes well
under a minute on a CPU; set NUM_PRB = 68 for the full allocation (GPU advised).

`python -m nr_ul_sim --list` prints every allowed value with a description.

What one run does. For every IoT value and every SNR point, the simulator repeats
one Monte-Carlo iteration of the uplink chain on BATCH_SIZE slots:

    transmit      random transport blocks -> LDPC (TS 38.212) -> QAM -> layers ->
                  OFDM resource grid with DMRS type 1 (TS 38.211 clause 6.4.1.1)
    channel       CDL (TR 38.901 clause 7.7.1) or UMi/UMa drop, frequency domain,
                  unit average energy per resource element
    noise         y = H x + interference + w, w ~ CN(0, N0), N0 = 10^(-SNR_dB/10)
                  per RX antenna and RE; IoT = total interference power / N0
    estimation    each estimator of CHANNEL_ESTIMATORS on the same received grid
    detection     each receiver of RECEIVERS: equalise, max-log LLRs, LDPC decode
    metrics       bit and block errors against the transmitted bits

until enough errors are counted or MAX_MC_ITER is reached. The BER(SNR) curve of
each (receiver, estimator) pair is then interpolated in log10(BER) to find the
working point, the SNR where BER = TARGET_BER. examples/02_one_slot_step_by_step.py
opens each of these stages on a single batch.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from nr_ul_sim import NRUplinkSimulator, SimConfig  # noqa: E402
from nr_ul_sim.cli import save_campaign  # noqa: E402

CHANNEL = "cdl-c"          # cdl-b, cdl-c, cdl-d, umi, uma
DELAY_SPREAD_NS = 300.0    # CDL only
NUM_UE = 1                 # 1-4
NUM_RX_ANT = 4
RANK = 1                   # 1 or 2
SPEED_KMH = 3.0
MODULATION = "qam16"       # qpsk, qam16, qam64
SNR_DB = list(range(-20, 31, 5))   # per receive antenna, per resource element
IOT_DB = [0.0, 10.0]       # 0 = no other-cell interference
RECEIVERS = ("irc",)       # mr, zf, lmmse, ideal_mmse, irc
CHANNEL_ESTIMATORS = ("perfect", "ls_nn", "ls_lin", "ls_lin_time_avg", "lmmse_ce")
NUM_PRB = 8                # spec: 68
FFT_SIZE = 1024
PERFECT_CSI = False        # False = DMRS estimators below (perfect is a CE option)
BATCH_SIZE = 2             # slots per Monte-Carlo iteration
MAX_MC_ITER = 5            # iterations per SNR point at most (more = smoother curves)
TARGET_BER = 0.01
SEED = 42
OUTDIR = Path("results/examples")

# SimConfig validates and resolves the knobs (MCS, guard bands, DMRS layout).
# NRUplinkSimulator seeds Sionna, torch and NumPy from SEED, so a run is reproducible.
cfg = SimConfig(
    channel=CHANNEL,
    delay_spread_ns=DELAY_SPREAD_NS,
    num_ue=NUM_UE,
    num_rx_ant=NUM_RX_ANT,
    num_layers=RANK,
    speed_kmh=SPEED_KMH,
    modulation=MODULATION,
    snr_db=SNR_DB,
    iot_db=IOT_DB,
    receivers=RECEIVERS,
    channel_estimators=CHANNEL_ESTIMATORS,
    num_prb=NUM_PRB,
    fft_size=FFT_SIZE,
    perfect_csi=PERFECT_CSI,
    batch_size=BATCH_SIZE,
    max_mc_iter=MAX_MC_ITER,
    target_ber=TARGET_BER,
    seed=SEED,
)

print("NR PUSCH uplink")
for key, value in cfg.summary().items():
    print(f"  {key}: {value}")

# campaign["iot"][str(iot)][curve] holds snr_db, ber, bler and working_point_db
# (None when the BER never drops to TARGET_BER inside SNR_DB). A curve is named
# after the receiver, the estimator, or both, whichever varies in this config.
campaign = NRUplinkSimulator(cfg).run(verbose=True)

print(f"\nWorking points (BER = {TARGET_BER:g})")
for iot, curves in campaign["iot"].items():
    print(f"  IoT = {iot} dB")
    for name, res in curves.items():
        wp = res["working_point_db"]
        print(f"    {name:12s}  {wp:.2f} dB" if wp is not None else f"    {name:12s}  not reached")

json_path, plots = save_campaign(campaign, OUTDIR)
print(f"\nWrote {json_path}")
for png_path in plots:
    print(f"Wrote {png_path}")
