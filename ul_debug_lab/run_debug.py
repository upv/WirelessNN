"""Run/F5 entry point. Set breakpoints at the numbered stages in run()."""

# The module docstring above is also the argparse --help text; keep it short.
#
# One run walks every input slot through the whole uplink chain:
#   1. synthesize (or load) time-domain IQ          waveform.synthesize / storage
#   2. CP removal + unitary FFT                     waveform.demodulate
#   3. DMRS LS -> CE -> equalizer -> LLR -> LDPC    receiver.process
#   4. figures                                      gallery.render_slot
# and finally pools counts over slots (aggregate) into metrics.json,
# REPORT.md, metrics.png and index.html under a new timestamped directory.
# Settings come from settings.py unless overridden by run() keyword arguments
# or CLI flags.

from pathlib import Path
import sys

# Direct-file execution from an IDE works independently of its working directory.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import json
import math
import uuid

import torch

from ul_debug_lab import settings as S
from ul_debug_lab.gallery import index, render_metrics, render_slot
from ul_debug_lab.learned import register_checkpoints
from ul_debug_lab.receiver import process
from ul_debug_lab.storage import (
    load_capture,
    load_measured,
    save_capture,
    save_trace,
    write_json,
    runtime_metadata,
    write_report,
)
from ul_debug_lab.waveform import demodulate, synthesize, verify_numpy_demodulator
from nr_ul_sim.parameters import SimConfig
from nr_ul_sim.pusch import build_transmitter


@dataclass
class DebugRun:
    """The `debug` variable remains available in the IDE at the last breakpoint."""

    output: Path
    gallery: Path
    rows: list[dict]
    capture: object  # final processed slot, earlier slots are saved on disk
    trace: object
    config: SimConfig


def profile(name, estimators, receivers):
    """Return (SimConfig, SNR list in dB, batch size B) of a debug profile.

    smoke: 4 PRB, 4 RX, 1 UE x 1 layer, one 10 dB slot with B = 1.
    wider: 16 PRB, 8 RX, 2 UE x 2 layers, slots at 0/10/20 dB with B = 4.
    Both: Nfft = 256, CDL-C, 100 ns delay spread, static UEs, no interferers.
    """
    if name not in ("smoke", "wider"):
        raise ValueError("PROFILE must be smoke or wider")

    wide = name == "wider"
    cfg = SimConfig(
        num_prb=16 if wide else 4,
        fft_size=256,
        num_rx_ant=8 if wide else 4,
        num_ue=2 if wide else 1,
        num_layers=2 if wide else 1,
        num_interferers=0,
        channel="cdl-c",
        speed_kmh=0,
        delay_spread_ns=100,
        channel_estimators=tuple(estimators),
        receivers=tuple(receivers),
        seed=S.SEED,
    )
    return cfg, ([0.0, 10.0, 20.0] if wide else [10.0]), (4 if wide else 1)


def configure(device, seed):
    """Select the device and seed the Sionna and torch generators with ``seed``."""
    import sionna.phy

    if device not in ("cpu", "cuda"):
        raise ValueError("DEVICE must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select cpu explicitly")

    sionna.phy.config.device = "cuda:0" if device == "cuda" else "cpu"
    sionna.phy.config.seed = seed
    torch.manual_seed(seed)

    # Small CPU experiments suffer from excessive BLAS/torch thread overhead.
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))


def aggregate(rows):
    """Pool counts and energies; never average per-slot BLER/NMSE ratios.

    Per (comparison, SNR):
        BLER = Σ tb_errors / Σ tb_attempts
        NMSE = Σ channel_error_energy / Σ channel_energy
    so every TB and every RE weighs the same whatever slot it came from.
    Missing references (None) contribute nothing; a metric without any
    reference stays None.
    """
    grouped = {}
    for row in rows:
        key = (row["comparison"], row["snr_db"])
        grouped.setdefault(key, []).append(row)

    result = []
    for (name, snr), group in grouped.items():
        attempts = sum(r["tb_attempts"] for r in group)
        errors = sum(r["tb_errors"] or 0 for r in group)
        energy = sum(r["channel_energy"] or 0 for r in group)
        error_energy = sum(r["channel_error_energy"] or 0 for r in group)
        result.append(
            dict(
                comparison=name,
                snr_db=snr,
                tb_attempts=attempts,
                tb_errors=errors if attempts else None,
                bler=errors / attempts if attempts else None,
                crc_attempts=sum(r["crc_attempts"] for r in group),
                crc_failures=sum(r["crc_failures"] for r in group),
                nmse_linear=error_energy / energy if energy else None,
                nmse_db=(
                    10 * math.log10(max(error_energy / energy, 1e-30))
                    if energy
                    else None
                ),
            )
        )
    return result


def new_output(parent):
    """Create parent/<UTC timestamp>_<8 hex>; never reuse an existing directory."""
    name = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    root = Path(parent) / name
    root.mkdir(parents=True, exist_ok=False)
    return root


@torch.no_grad()
def run(
    *,
    mode=None,
    source=None,
    profile_name=None,
    output_root=None,
    device=None,
    show_gallery=None,
    estimators=None,
    receivers=None,
):
    """Generate or replay locally; never mutate source captures or existing runs."""
    mode, source = mode or S.MODE, source or S.SOURCE
    device = device or S.DEVICE
    show_gallery = S.SHOW_GALLERY if show_gallery is None else show_gallery
    estimators = tuple(S.ESTIMATORS if estimators is None else estimators)
    receivers = tuple(S.RECEIVERS if receivers is None else receivers)
    if (
        not estimators
        or not receivers
        or set(receivers) - {"zf", "lmmse", "mr", "irc_real"}
    ):
        raise ValueError("Choose CE names and receivers zf/lmmse/mr/irc_real")

    configure(device, S.SEED)
    selected_checkpoints = {
        name: path for name, path in S.CHECKPOINTS.items() if name in estimators
    }
    register_checkpoints(selected_checkpoints)

    root = new_output(output_root or S.OUTPUT_ROOT)
    write_json(root / "runtime.json", runtime_metadata(device, selected_checkpoints))
    if mode == "ota_snapshot":
        from ul_debug_lab.ota import render_ota

        return render_ota(source, root, show_gallery)

    cfg, snrs, batch_size = profile(profile_name or S.PROFILE, estimators, receivers)
    if mode == "generate":
        tx = build_transmitter(cfg)
        inputs = [(None, snr) for snr in snrs]
    elif mode == "replay":
        if source is None:
            raise ValueError("Replay requires SOURCE: a capture or run directory")
        source = Path(source)
        captures = (
            [source]
            if (source / "manifest.json").is_file()
            else sorted(source.glob("slot_*/capture"))
        )
        if not captures:
            raise ValueError("No saved IQ captures found")
        inputs = [(path, None) for path in captures]
    elif mode == "measured":
        if source is None:
            raise ValueError("Measured replay requires an explicit grant/IQ manifest")
        inputs = [(Path(source), None)]
    else:
        raise ValueError("MODE must be generate, replay, measured, or ota_snapshot")

    rows = []
    for slot_index, (path, snr) in enumerate(inputs):
        slot_root = root / f"slot_{slot_index:03d}"
        slot_root.mkdir()
        # 1. Fresh independent TBs + physical time-domain processing, or saved IQ.
        if mode == "generate":
            # CE model construction may consume RNG state. Isolate each input
            # attempt from previous receiver choices, even across fresh runs.
            generation_seed = S.SEED + slot_index
            configure(device, generation_seed)
            capture = synthesize(tx, cfg, snr, batch_size)
            capture.generation_seed = generation_seed
        else:
            if mode == "replay":
                capture, values = load_capture(path, device)
            else:
                values = json.loads(path.read_text())["config"]
            values.update(channel_estimators=estimators, receivers=receivers)
            cfg = SimConfig(**values)
            tx = build_transmitter(cfg)
            if mode == "measured":
                capture = load_measured(path, tx, device)
        save_capture(slot_root / "capture", capture, cfg)

        # 2. CP removal and actual FFT. Inspect useful_iq, fft_grid here.
        # Y_t[k] = unitary DFT of the last Nfft samples of symbol t, fftshift
        # order (DC at Nfft//2). The NumPy adapter recomputes it independently.
        # useful_iq: [B, RX, T, Nfft], fft_grid: [B, 1, RX, T, Nfft]
        useful_iq, fft_grid = demodulate(capture, cfg.fft_size)
        verify_numpy_demodulator(capture, cfg.fft_size, fft_grid)

        # 3. DMRS -> LS -> CE -> covariance/weights -> symbols/LLRs -> LDPC/CRC.
        # Every CE x receiver pair runs on the same fft_grid; one metrics row
        # (CRC, TB errors, channel energies) per pair and slot.
        trace = process(tx, cfg, capture, useful_iq, fft_grid)
        save_trace(slot_root, trace)
        for name, result in trace.comparisons.items():
            rows.append(
                dict(
                    slot=slot_index,
                    comparison=name,
                    snr_db=capture.snr_db,
                    source_kind=capture.source_kind,
                    **result.metrics,
                )
            )

        # 4. All figures are written now; they remain usable during a breakpoint.
        render_slot(
            slot_root,
            cfg,
            capture,
            trace,
            ue=S.PLOT_UE,
            layer=S.PLOT_LAYER,
            rx=S.PLOT_RX,
            symbol=S.PLOT_SYMBOL,
            show=S.SHOW_FIGURES,
        )
        write_json(root / "attempts.json", rows)
        print(
            f"Completed slot {slot_index}: {capture.source_kind}, {len(trace.comparisons)} CE/RX pairs",
            flush=True,
        )
    pooled = aggregate(rows)
    write_json(root / "metrics.json", pooled)
    write_report(root, pooled)
    render_metrics(root, pooled)
    gallery = index(root, "UL IQ-to-TB processing debugger", pooled, show_gallery)
    print(f"Gallery: {gallery}", flush=True)
    print(json.dumps(pooled, indent=2), flush=True)
    return DebugRun(root, gallery, pooled, capture, trace, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("generate", "replay", "measured", "ota_snapshot")
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--profile", choices=("smoke", "wider"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    return run(
        mode=args.mode,
        source=args.source,
        profile_name=args.profile,
        output_root=args.output_root,
        device=args.device,
        show_gallery=False if args.no_open else None,
    )


if __name__ == "__main__":
    debug = main()
    # Set a breakpoint here; inspect debug.trace / debug.capture and open gallery.
    print("Debug run complete; saved tensors and gallery are ready.")
