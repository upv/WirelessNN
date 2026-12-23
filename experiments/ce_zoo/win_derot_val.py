"""Do the delay windows lose to DFT leakage of a fractional mean delay? (simulation check)

Evaluates hard/soft window on a validation split plain, with random +-400 ns timing
offsets, and with the mean-delay phase ramp of the LS blocks removed before the window
and put back afterwards (the "delay removed before the window" rows of the README):

    PYTHONPATH=.:experiments/ce_zoo python experiments/ce_zoo/win_derot_val.py \
        --data data/stand_r2 data/stand_r1 --dmrs 0,5,10

Mean-delay derotation: a channel with mean delay τ has the phase slope -2π·Δf·τ per
subcarrier. It is estimated from the lag-1 block correlation (``slope``), removed from
the LS blocks with e^{-j·slope·(4m + 1)} (block m at its pilot centroid 4m + 1), and put
back on the estimate with e^{+j·slope·k}, k = 0 .. F-1. The window then sees a channel
centred near zero delay, so a fractional mean delay leaks less outside it. Timing
offsets (seeded, uniform in ±400 ns) are applied to input and target as in
``train.evaluate``. Prints the overall NMSE and the NMSE of the SNR bins -10, 10, 20, 30 dB.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from models import BLOCK_SC, build, estimate_slices
from train import load_many, ramp


def slope(blk):
    """Per-subcarrier phase slope from the lag-1 block correlation (blocks are 4 sc apart), [N]."""
    c = (blk[..., 1:] * blk[..., :-1].conj()).sum(dim=(1, 2))
    return torch.angle(c) / BLOCK_SC


def run(net, blk, tgt, snr, dev, tau=None, derot=False, bs=1024):
    """Pooled NMSE [dB] of ``net`` on all slices and in 4 SNR bins, optionally with timing
    offsets ``tau`` [N] (seconds) and mean-delay derotation around the estimator."""
    err = np.zeros(len(blk)); pw = np.zeros(len(blk))
    for i in range(0, len(blk), bs):
        b = blk[i:i + bs].to(torch.complex64)
        t = tgt[i:i + bs].float(); t = torch.complex(t[..., 0], t[..., 1])
        if tau is not None:
            b = b * ramp(tau[i:i + bs], b.shape[-1], 30e3 * BLOCK_SC, (BLOCK_SC - 1) / 2 / BLOCK_SC)[:, None, :]
            t = t * ramp(tau[i:i + bs], t.shape[-1], 30e3)[:, None, :]
        b, t = b.to(dev), t.to(dev)
        if derot:
            s = slope(b)
            kb = torch.arange(b.shape[-1], device=dev) * BLOCK_SC + 1.0
            b = b * torch.polar(torch.ones_like(s)[:, None], -s[:, None] * kb)[:, None, :]
        h = estimate_slices(net, b)
        if derot:
            k = torch.arange(h.shape[-1], device=dev)
            h = h * torch.polar(torch.ones_like(s)[:, None], s[:, None] * k)[:, None, :]
        err[i:i + bs] = (h - t).abs().pow(2).mean(dim=(1, 2)).cpu().numpy()
        pw[i:i + bs] = t.abs().pow(2).mean(dim=(1, 2)).cpu().numpy()
    out = [10 * math.log10(err.sum() / pw.sum())]
    for lo in (-11, 9, 19, 29):
        sel = (snr >= lo) & (snr < lo + 2)
        out.append(10 * math.log10(err[sel].sum() / pw[sel].sum()))
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, nargs="+", required=True)
ap.add_argument("--dmrs", default="0,5,10")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
blk, tgt, snr, _ = load_many(a.data, "val")
dmrs = tuple(int(x) for x in a.dmrs.split(","))
tau = np.random.default_rng(12345).uniform(-400, 400, len(blk)) * 1e-9
print(f"val {len(blk)} slices, M {blk.shape[-1]}; columns: overall, -10, 10, 20, 30 dB")
for m in ("hard_window", "soft_window"):
    net = build(m, nd=blk.shape[1], dmrs=dmrs, n_sym=tgt.shape[1]).to(dev)
    for name, kw in (("plain", {}), ("tau400", {"tau": tau}), ("plain_derot", {"derot": True}),
                     ("tau400_derot", {"tau": tau, "derot": True})):
        r = run(net, blk, tgt, snr, dev, **kw)
        print(f"{m:12s} {name:13s} " + " ".join(f"{x:7.2f}" for x in r), flush=True)
