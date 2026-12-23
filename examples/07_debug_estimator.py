#!/usr/bin/env python3
"""Look inside one channel estimator on one slot:  python examples/07_debug_estimator.py zoo_chea

Runs a single small batch of slots (4x2 MIMO, 12 PRB, the layout the shipped weights are
trained for) through one estimator and shows what goes in and out of it: the despread
DMRS LS blocks, the network input and output, the final channel estimate, and its NMSE
next to `ls_lin`, per layer and per OFDM symbol. A few seconds on a CPU.

    python examples/07_debug_estimator.py zoo_denoiserx --snr 0
    python examples/07_debug_estimator.py channelformer --channel umi
    python examples/07_debug_estimator.py zoo_chea --break process   # pdb inside the plugin
    python examples/07_debug_estimator.py zoo_chea --break model     # pdb inside CHEA.forward
    python examples/07_debug_estimator.py zoo_chea --break end       # pdb with every tensor

ESTIMATOR is any name from `python -m nr_ul_sim --list`; the plugin for zoo_* and
channelformer is loaded automatically. With `--break process` the debugger stops on the
first line of the estimator's `process(h_blk, var)` (experiments/ce_zoo/plugin.py for
zoo_*): `n` steps over lines, `s` steps into calls, `c` continues. With `--break model`
it stops on the first line of the network's own `forward` during inference (e.g.
CHEA.forward in experiments/ce_zoo/models.py). With `--break end` it stops after the
run with `slot`, `est`, `net` and `cap` (the captured tensors) in scope. In an IDE, set
breakpoints in those files and run this script under the debugger instead.

Where the tensors come from. A learned DMRS estimator (a BlockEstimator plugin) sees

    y       [B, 1, RX, T, Nfft]          received grid, guard bins included
    h_blk   [B, 1, RX, UE, L, D, M]      LS on the DMRS, h_ls = y · conj(p) / |p|²,
                                         OCC-despread per 4-subcarrier block (one value
                                         per block, M = F / 4), D DMRS symbols
    var     [B]                          LS error variance per block, N0 / 4
    net_in  [N, 2, ...]                  N = B · RX · UE · L slices; real and imaginary
                                         part as two channels (layout set by the plugin)
    h_hat   [B, 1, RX, UE, L, T, F]      estimate on every used subcarrier and symbol

and is compared with h_perf, the true channel in the same layout as h_hat. With rank 2
the per-layer amplitude 1/√L makes E|h_perf|² ≈ 0.5 instead of 1.
NMSE = E|h_hat − h|² / E|h|², shown in dB = 10·log10(NMSE), over all elements and
then per layer and per OFDM symbol (the expectation runs over every other axis).
"""

import argparse
import pdb
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # repo root

import torch  # noqa: E402

from nr_ul_sim import NRUplinkSimulator, SimConfig  # noqa: E402

PLUGINS = {
    "zoo_": ROOT / "experiments" / "ce_zoo" / "plugin.py",
    "channelformer": ROOT / "experiments" / "channelformer" / "plugin.py",
}

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("estimator", nargs="?", default="zoo_chea", help="estimator name (default zoo_chea)")
ap.add_argument("--channel", default="cdl-c", help="channel model (default cdl-c)")
ap.add_argument("--snr", type=float, default=12.0, help="SNR in dB (default 12)")
ap.add_argument("--slots", type=int, default=4, help="slots in the batch (default 4)")
ap.add_argument("--num-prb", type=int, default=12, help="PRBs (default 12, the minimum for the neural models)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--break", dest="brk", choices=("process", "model", "end"), help="drop into pdb (see above)")
args = ap.parse_args()

# The plugin file is chosen by name prefix; perfect and ls_lin always run as references.
name = args.estimator
plugins = tuple(str(p) for key, p in PLUGINS.items() if name.startswith(key))
estimators = ("perfect", "ls_lin") + ((name,) if name not in ("perfect", "ls_lin") else ())

cfg = SimConfig(
    channel=args.channel,
    num_ue=1,
    num_layers=2,
    num_rx_ant=4,
    num_ue_ant=2,
    modulation="qam16",
    num_prb=args.num_prb,
    receivers=("lmmse",),
    channel_estimators=estimators,
    ce_plugins=plugins,
    seed=args.seed,
)
sim = NRUplinkSimulator(cfg)

# The estimator object and, for learned estimators, its network.
est = sim.rx.estimators[name] if name != "perfect" else None
net = getattr(est, "net", None)
cap = {}  # captured tensors

# BlockEstimator.call(y, no) computes the despread LS blocks and hands them to
# process(h_blk, var). Replacing process on this instance records its input and
# output without editing the plugin; the replacement returns exactly what the
# original returns, so the estimate is unchanged.
if est is not None and hasattr(est, "process"):  # BlockEstimator plugins: wrap process()
    inner = est.process

    def process(h_blk, var):
        cap["h_blk"], cap["var"] = h_blk, var
        if args.brk == "process":  # stop on the first line of the plugin's own process()
            raw = getattr(inner.__func__, "__wrapped__", inner.__func__)  # past @torch.no_grad()
            print(f"\n[pdb] {type(est).__name__}.process, h_blk {tuple(h_blk.shape)}; 'c' continues")
            with torch.no_grad():
                h_hat, err = pdb.Pdb().runcall(raw, est, h_blk, var)
        else:
            h_hat, err = inner(h_blk, var)
        cap["process_out"] = h_hat
        return h_hat, err

    est.process = process

# A forward hook sees the network's own input and output; setdefault keeps the
# first call only (a plugin may call the network once per chunk of slices).
if isinstance(net, torch.nn.Module):  # record the network's own input and output
    def hook(_module, inputs, output):
        cap.setdefault("net_in", inputs[0].detach())
        cap.setdefault("net_out", output.detach())

    net.register_forward_hook(hook)

    # An instance attribute `forward` shadows the class method for one call, then
    # deletes itself; the forward hook above still fires because nn.Module.__call__
    # runs hooks around whatever self.forward is.
    if args.brk == "model":  # stop on the first line of the network's forward(), once
        fwd = type(net).forward

        def forward(x, *rest):
            del net.forward  # later calls run normally
            print(f"\n[pdb] {type(net).__name__}.forward, x {tuple(x.shape)}; 'n' next line, 'c' continues")
            return pdb.Pdb().runcall(fwd, net, x, *rest)

        net.forward = forward

slot = sim.generate_slot(args.slots, args.snr, 0.0)  # batch of slots, no interference
sim.estimate_csi(slot)  # every estimator runs here
h = slot["h_perf"]  # [B, 1, RX, UE, L, T, F] true channel as the detector sees it


def describe(label, t):
    """One line: shape, real/complex and mean power E[|t|²]."""
    kind = "complex" if t.is_complex() else "real"
    print(f"  {label:12s} {str(tuple(t.shape)):30s} {kind:7s} mean |x|^2 = {t.abs().pow(2).mean().item():.3g}")


def nmse_db(h_hat, dims=None):
    """10·log10(E|h_hat − h|² / E|h|²): a float over all elements, or a tensor
    over the axes left after averaging ``dims``."""
    err = (h_hat - h).abs().pow(2)
    ref = h.abs().pow(2)
    if dims is None:
        return 10 * torch.log10(err.mean() / ref.mean()).item()
    return 10 * torch.log10(err.mean(dims) / ref.mean(dims))


print(f"{name} | {args.channel} | 4 rx x 2 layers | {args.num_prb} PRB | SNR {args.snr:g} dB | {args.slots} slots")
if net is not None:
    print(f"  network: {type(net).__name__}, {sum(p.numel() for p in net.parameters()):,} weights")
print("\nTensors")
describe("y", slot["y"])
if "h_blk" in cap:
    describe("h_blk", cap["h_blk"])
    print("  " + " " * 13 + "despread DMRS LS blocks [batch, rx, rx ant, tx, layer, DMRS symbols, pilots]")
if "net_in" in cap:
    describe("net_in", cap["net_in"])
    print("  " + " " * 13 + "one (rx, layer) slice per row, real/imag as channels, power-normalised")
    describe("net_out", cap["net_out"])
h_hat = slot["csi"][name][0]
describe("h_hat", h_hat)
print("  " + " " * 13 + "[batch, rx, rx ant, tx, layer, OFDM symbols, subcarriers]")
describe("h_perf", h)

print("\nNMSE [dB]")
for est_name in estimators[1:]:
    print(f"  {est_name:14s} {nmse_db(slot['csi'][est_name][0]):7.2f}")

# Per-layer NMSE averages over every axis but L; per-symbol NMSE over every axis but T.
# Symbols far from the DMRS show the error of time interpolation (Doppler).
dims = tuple(range(h.dim()))
layer_dim, sym_dim = h.dim() - 3, h.dim() - 2
by_layer = nmse_db(h_hat, tuple(d for d in dims if d != layer_dim))
by_sym = nmse_db(h_hat, tuple(d for d in dims if d != sym_dim))
print(f"\n{name} NMSE per layer [dB]:       " + "  ".join(f"{v:6.2f}" for v in by_layer.tolist()))
print(f"{name} NMSE per OFDM symbol [dB]: " + " ".join(f"{v:.1f}" for v in by_sym.tolist()))

if args.brk == "end":
    print("\n[pdb] in scope: slot, est, net, cap, h, h_hat, nmse_db(h_hat)")
    breakpoint()
