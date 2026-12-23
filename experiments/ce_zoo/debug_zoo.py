"""Debug template for any ce_zoo model on one synthetic slot: no simulator, no Sionna, no dataset.

Needs only torch + numpy (+ matplotlib for the figure). Run from this folder (ce_zoo/):

    python debug_zoo.py                                   # swift, 24 PRB, SNR 10 dB
    python debug_zoo.py --model denoiserx --snr -5 --prb 68 --tau-ns 300 --speed 120
    python debug_zoo.py --model chea --depth 3            # print deeper layers
    python debug_zoo.py --pdb                             # stop after the forward pass, tensors in `t`
Models: swift, chea, chea_xl, helena, denoiserx, hard_window, soft_window.
    python debug_zoo.py --weights-dir weights_stand      # stand layout (13 symbols, DMRS 0/5/10)
In VS Code / Cursor: copy vscode_launch.json to <repo>/.vscode/launch.json for Run and Debug
presets (F5), and put breakpoints in models.py (e.g. SPAB.forward, CHEA.forward).

Weights: weights/<model>.pt from this folder (or --ckpt / --weights-dir, e.g. your own runs/).
If there is no checkpoint, the script trains a throw-away copy on synthetic slots for
--train-steps steps (about a minute for swift on a laptop CPU, longer for the big models) so you
can still step through a model that does something.

Prints every layer's output shape and statistics (to --depth), SwiftChannel's SPAB gate openness,
and the NMSE of the model against plain LS interpolation. Saves debug_<model>.png: true channel,
LS interpolation and the model on one OFDM symbol.
To debug your own model: add it to MODELS / CLASSES in models.py and pass --model <name>.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from models import BLOCK_SC, MODELS, LSGrid, build, from_checkpoint, to_input

HERE = Path(__file__).resolve().parent
SCS = 30e3
FC = 3.5e9


def random_channel(rng, n_prb, n_sym=14, tau_ns=100.0, speed_kmh=30.0, n_taps=16):
    """One (rx antenna, layer) channel H[n_sym, 12*n_prb]: exponential power-delay profile with
    rms delay tau_ns, Rayleigh taps, each tap with its own Doppler (Jakes angles). Mean power 1.

    H[t, k] = Σ_i g_i · e^{j2π f_i t T_sym} · e^{-j2π k Δf τ_i}: n_taps delays drawn from an
    exponential law and shifted so the first path is at 0, power e^{-τ/τ_rms},
    f_i = v/c · fc · cos(angle_i) the Doppler of tap i.
    """
    n_sc = 12 * n_prb
    tau = np.sort(rng.exponential(tau_ns * 1e-9, n_taps))
    tau -= tau[0]
    p = np.exp(-tau / max(tau_ns * 1e-9, 1e-12))
    g = (rng.standard_normal(n_taps) + 1j * rng.standard_normal(n_taps)) * np.sqrt(p / p.sum() / 2)
    fd = speed_kmh / 3.6 * FC / 3e8 * np.cos(rng.uniform(0, 2 * np.pi, n_taps))
    t_sym = (1 / SCS) * (1 + 0.07)                                   # OFDM symbol incl. CP, approx.
    k = np.arange(n_sc)
    t = np.arange(n_sym)[:, None, None] * t_sym
    h = (g * np.exp(2j * np.pi * fd * t) * np.exp(-2j * np.pi * SCS * k[None, :, None] * tau)).sum(-1)
    return h                                                         # [n_sym, n_sc]


def ls_blocks(rng, h, dmrs, snr_db):
    """Despread DMRS LS, one value per 4-subcarrier block (the model's input format), plus noise.
    A block value is the channel averaged over its 4 subcarriers; despreading 2 pilots halves the noise.

    Returns [D, M] complex. Noise variance per block N0/2 with N0 = 10^(-SNR/10); the
    simulator's boosted type-1 DMRS (pilot amplitude √2) gives N0/4, so this template
    is 3 dB more pessimistic than nr_ul_sim at the same nominal SNR.
    """
    hb = h[list(dmrs)].reshape(len(dmrs), -1, BLOCK_SC).mean(-1)    # [Nd, M]
    var = 10 ** (-snr_db / 10) / 2
    n = (rng.standard_normal(hb.shape) + 1j * rng.standard_normal(hb.shape)) * np.sqrt(var / 2)
    return hb + n


def nmse_db(est, ref):
    return 10 * math.log10(float((est - ref).abs().pow(2).sum() / ref.abs().pow(2).sum()))


def make_batch(rng, n, args, dmrs):
    """n synthetic slices at uniform SNR in [-10, 30] dB: x [n, 2, D, M] and the
    target [n, 2, 14, F] normalised like the input (as ``train.make_batch``)."""
    hs = [random_channel(rng, args.prb, 14, args.tau_ns, args.speed) for _ in range(n)]
    blk = np.stack([ls_blocks(rng, h, dmrs, rng.uniform(-10, 30)) for h in hs])
    x, scale = to_input(torch.as_tensor(blk, dtype=torch.complex64))
    y = torch.as_tensor(np.stack(hs), dtype=torch.complex64) / scale[:, None, None]
    return x, torch.stack([y.real, y.imag], 1)


def quick_train(args, dmrs):
    """Throw-away training on synthetic slots (Huber loss, AdamW) when no checkpoint exists."""
    net = build(args.model, dmrs=dmrs)
    if sum(p.numel() for p in net.parameters()) == 0:
        print(f"{args.model} has no weights: nothing to train")
        return net.eval()
    print(f"no checkpoint at {args.ckpt}: training a throw-away {args.model} on synthetic slots "
          f"for {args.train_steps} steps (not the real model)")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(1)
    for step in range(args.train_steps):
        x, y = make_batch(rng, 32, args, dmrs)
        loss = torch.nn.functional.huber_loss(net(x), y, delta=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.train_steps - 1:
            print(f"  step {step:4d} loss {loss.item():.5f}")
    return net.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="swift", choices=sorted(MODELS))
    ap.add_argument("--weights-dir", type=Path, default=HERE / "weights")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="default <weights-dir>/<model>.pt, else <weights-dir>/<model>/model.pt")
    ap.add_argument("--depth", type=int, default=2, help="print layers up to this nesting depth")
    ap.add_argument("--prb", type=int, default=24)
    ap.add_argument("--snr", type=float, default=10.0, help="SNR per RE, dB")
    ap.add_argument("--tau-ns", type=float, default=100.0, help="rms delay spread, ns")
    ap.add_argument("--speed", type=float, default=30.0, help="UE speed, km/h")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symbol", type=int, default=7, help="OFDM symbol shown in the figure")
    ap.add_argument("--train-steps", type=int, default=600)
    ap.add_argument("--pdb", action="store_true", help="drop into pdb after the forward pass")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    if args.ckpt is None:
        args.ckpt = args.weights_dir / f"{args.model}.pt"
        if not args.ckpt.exists():
            args.ckpt = args.weights_dir / args.model / "model.pt"

    if args.ckpt.exists():
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        state.setdefault("params", sum(v.numel() for v in state["state_dict"].values()))
        net = from_checkpoint(state)
        print(f"loaded {args.ckpt} ({state['class']}, {state['params']} weights, epoch {state.get('epoch')}, "
              f"val NMSE {state.get('val_nmse_db', float('nan')):.2f} dB, config {state['config']})")
    else:
        net = quick_train(args, (2, 11))
    dmrs = tuple(net.config["dmrs"])
    n_sym = net.config["n_sym"]

    # ---- one slot
    rng = np.random.default_rng(args.seed)
    h = torch.as_tensor(random_channel(rng, args.prb, n_sym, args.tau_ns, args.speed), dtype=torch.complex64)
    blk = torch.as_tensor(ls_blocks(rng, h.numpy(), dmrs, args.snr), dtype=torch.complex64)[None]
    x, scale = to_input(blk)                                         # [1, 2, Nd, M], RMS scale

    # ---- record every layer: forward hooks keep each submodule's output (to --depth,
    # plus every Conv1d inside SwiftChannel's SPABs, needed for the gate statistics)
    t = {"x": x}
    hooks = []
    def keep(m, i, o, n):
        o = o[0] if isinstance(o, tuple) else o
        if torch.is_tensor(o):
            t[n] = o.detach()
    for name, mod in net.named_modules():
        if name and (name.count(".") < args.depth or type(mod).__name__ == "Conv1d" and "blocks." in name):
            hooks.append(mod.register_forward_hook(lambda m, i, o, n=name: keep(m, i, o, n)))
    with torch.no_grad():
        y = net(x)
    for hk in hooks:
        hk.remove()
    t["y"] = y

    print(f"\nslot: {args.prb} PRB, M = {x.shape[-1]} blocks, DMRS {dmrs}, SNR {args.snr} dB, "
          f"tau_rms {args.tau_ns} ns, {args.speed} km/h, input RMS scale {scale.item():.3f}")
    print(f"{'layer':16s} {'shape':18s} {'mean':>9s} {'std':>9s} {'max|.|':>9s}")
    for name, v in t.items():
        print(f"{name:16s} {str(tuple(v.shape)):18s} {v.mean():9.4f} {v.std():9.4f} {v.abs().max():9.4f}")
    n_spab = len(net.blocks) if type(net).__name__ == "SwiftChannel" else 0
    if n_spab:
        # SPAB output (o + x)·(σ(o) - 1/2): |gate| near 1/2 lets the feature through,
        # near 0 suppresses it.
        print("\nSPAB gates sigma(o) - 1/2  (|gate| > 0.4 = open, < 0.1 = shut):")
    for i in range(n_spab):
        g = torch.sigmoid(t[f"blocks.{i}.c3"]) - 0.5
        print(f"  block {i}: open {float((g.abs() > 0.4).float().mean()):5.1%}  "
              f"shut {float((g.abs() < 0.1).float().mean()):5.1%}  mean|gate| {g.abs().mean():.3f}")

    # ---- accuracy vs LS interpolation (the model's own base)
    base = LSGrid(dmrs, n_sym)(x)
    to_c = lambda v: torch.complex(v[0, 0], v[0, 1]) * scale            # noqa: E731
    h_ls, h_nn = to_c(base), to_c(y)
    print(f"\nNMSE  LS interpolation {nmse_db(h_ls, h):7.2f} dB")
    print(f"NMSE  {args.model:16s} {nmse_db(h_nn, h):7.2f} dB   (correction RMS / base RMS = "
          f"{float((y - base).pow(2).mean().sqrt() / base.pow(2).mean().sqrt()):.3f})")
    per_sym = [nmse_db(h_nn[s:s + 1], h[s:s + 1]) for s in range(n_sym)]
    print("NMSE per symbol, dB:", " ".join(f"{v:.1f}" for v in per_sym))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s, k = args.symbol, np.arange(h.shape[1])
        kb = np.arange(blk.shape[-1]) * BLOCK_SC + (BLOCK_SC - 1) / 2
        fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for a, f, lab in ((ax[0], np.abs, "|H|"), (ax[1], np.angle, "phase, rad")):
            a.plot(k, f(h[s].numpy()), "k", lw=2, label="true")
            a.plot(k, f(h_ls[s].numpy()), label="LS interpolation")
            a.plot(k, f(h_nn[s].numpy()), label=args.model)
            if s in dmrs:
                a.plot(kb, f(blk[0, dmrs.index(s)].numpy()), ".", ms=4, label="LS blocks")
            a.set_ylabel(lab)
        ax[0].legend(loc="upper right", fontsize=8)
        ax[2].semilogy(k, (h_ls[s] - h[s]).abs().pow(2).numpy(), label="LS interp. error")
        ax[2].semilogy(k, (h_nn[s] - h[s]).abs().pow(2).numpy(), label=f"{args.model} error")
        ax[2].set_ylabel("|error|²")
        ax[2].set_xlabel("subcarrier")
        ax[2].legend(fontsize=8)
        fig.suptitle(f"{args.model}, symbol {s}, {args.prb} PRB, SNR {args.snr} dB, tau {args.tau_ns} ns, {args.speed} km/h")
        fig.tight_layout()
        out = HERE / f"debug_{args.model}.png"
        fig.savefig(out, dpi=110)
        print(f"\nfigure: {out}")
    except ImportError:
        print("\n(matplotlib not installed: no figure)")

    if args.pdb:
        print("\npdb: tensors in t (t['x'], t['entry'], t['blocks.0'], ..., t['tail'], t['y']), net, h, h_nn, h_ls")
        import pdb
        pdb.set_trace()


if __name__ == "__main__":
    main()
