#!/usr/bin/env python3
"""Your own channel estimator:  python examples/06_custom_estimator.py

examples/my_estimator_plugin.py defines and registers the estimator `my_smooth_ls`.
`ce_plugins` loads it, and from then on it is used like any built-in estimator: here its
NMSE and its working-point loss against perfect CSI, next to `ls_lin` and `lmmse_exp`.
About 15 seconds on a CPU (8 PRB).

How a plugin plugs in: SimConfig(ce_plugins=...) imports each file, whose
register_estimator() call adds a name and a factory to the estimator registry. The
receiver chain then builds the estimator from that factory like a built-in one,
calls it with (y, N0) on every slot and passes its (h_hat, err_var) to the
detector. h_hat must be [B, 1, RX, UE, L, T, F]; err_var, the expected
E|h_hat − h|² per RE, is added to N0 in the detector's noise covariance.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # repo root

import torch  # noqa: E402

from nr_ul_sim import NRUplinkSimulator, SimConfig  # noqa: E402

ESTIMATORS = ["perfect", "ls_lin", "my_smooth_ls", "lmmse_exp"]

cfg = SimConfig(
    channel="cdl-c",
    delay_spread_ns=300.0,
    modulation="qam16",
    snr_db=list(range(-2, 19, 2)),
    iot_db=[0.0],
    receivers=("lmmse",),
    channel_estimators=tuple(ESTIMATORS),
    ce_plugins=(str(ROOT / "examples" / "my_estimator_plugin.py"),),
    num_prb=8,
    batch_size=4,
    max_mc_iter=4,
    seed=6,
)
sim = NRUplinkSimulator(cfg)

# NMSE = E|h_hat − h|² / E|h|² on 16 slots at SNR 10 dB without interference,
# printed as 10·log10(NMSE); "perfect" (ESTIMATORS[0]) is skipped.
print("Channel-estimation NMSE [dB] at SNR 10 dB")
slot = sim.generate_slot(16, 10.0, 0.0)
sim.estimate_csi(slot)
h = slot["h_perf"]
for name in ESTIMATORS[1:]:
    h_hat, _ = slot["csi"][name]
    print(f"  {name:14s} {10 * torch.log10((h_hat - h).abs().pow(2).mean() / h.abs().pow(2).mean()).item():6.1f}")

# One receiver and several estimators: the curves are keyed by estimator name.
curves = sim.run()["iot"]["0.0"]
ref = curves["perfect"]["working_point_db"]
print(f"\nWorking point at BER = {cfg.target_ber:g} and loss against perfect CSI [dB]")
for name in ESTIMATORS:
    wp = curves[name]["working_point_db"]
    loss = "" if wp is None or ref is None else f"   {wp - ref:+5.2f}"
    print(f"  {name:14s} " + ("not reached" if wp is None else f"{wp:6.2f}{loss}"))
