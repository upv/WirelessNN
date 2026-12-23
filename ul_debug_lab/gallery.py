"""Save all figures before optional display; consistent channel scales per slot.

Plotting end of the IQ debugger. ``render_slot`` draws one slot's trace, one
PNG per stage of the uplink chain:

    channels.png    true H, despread LS at DMRS, LS interpolation, every CE
    iq_fft.png      raw IQ, one symbol after CP removal, |Y| per FFT bin
    grant.png       guard / data / reserved / DMRS map of every UE and layer
    detection.png   equalized constellation, TB LLRs, decoded vs reference bits
    weights.png     |W| and angle W of one equalizer coefficient over T x F
    matrices.png    |H| and |S| at one RE

``render_metrics`` plots pooled BLER/NMSE versus SNR and ``index`` writes the
HTML gallery. All channel images are [T, F] (OFDM symbol x used subcarrier).
The stream axis of detector tensors is UE·L, labelled K in the plots.
"""

import html
import json
from pathlib import Path
import webbrowser

import numpy as np


def array(value):
    return value.detach().cpu().numpy()


def save_figure(fig, root, name, show=False):
    """Save ``fig`` as root/name at 120 dpi, then show it non-blocking or close it."""
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(Path(root) / name, dpi=120)
    if show:
        plt.show(block=False)
    else:
        plt.close(fig)


def channel_panels(root, channels, title, filename="channels.png", show=False):
    """All magnitudes share [0,max]; phases share [-pi,pi], missing LS are NaN.

    Args:
        channels: {panel title: complex [T, F] array}; one column per entry,
            magnitude on the top row and phase on the bottom row.
    """
    import matplotlib.pyplot as plt

    vmax = max(float(np.nanmax(np.abs(value))) for value in channels.values())
    fig, axes = plt.subplots(
        2, len(channels), figsize=(4 * len(channels), 6), squeeze=False
    )
    for col, (name, value) in enumerate(channels.items()):
        for row, (values, cmap, low, high, units) in enumerate(
            (
                (np.abs(value), "viridis", 0, vmax, "|H|, normalized"),
                (np.angle(value), "twilight", -np.pi, np.pi, "angle H, rad"),
            )
        ):
            ax = axes[row, col]
            im = ax.imshow(
                values, origin="lower", aspect="auto", cmap=cmap, vmin=low, vmax=high
            )
            ax.set(
                title=f"{name}: {units}",
                xlabel="Used subcarrier index",
                ylabel="OFDM symbol index",
            )
            fig.colorbar(im, ax=ax)
    fig.suptitle(title)
    save_figure(fig, root, filename, show)


def render_slot(
    root, cfg, capture, trace, *, ue=0, layer=0, rx=0, symbol=7, show=False
):
    """Write every per-slot figure for batch 0 and the selected UE/layer/RX/symbol.

    Args:
        cfg: ``SimConfig`` of the slot.
        capture: ``waveform.Capture`` (IQ, optional truth and payload).
        trace: ``receiver.SlotTrace`` of the same slot.
        ue, layer, rx, symbol: plotted indices.
        show: also open non-blocking matplotlib windows.

    Returns:
        The common figure title.
    """
    import matplotlib.pyplot as plt
    from nr_ul_sim.pusch import build_pusch_configs

    root = Path(root)
    if not (
        0 <= ue < cfg.num_ue
        and 0 <= layer < cfg.num_layers
        and 0 <= rx < cfg.num_rx_ant
        and 0 <= symbol < cfg.num_ofdm_symbols
    ):
        raise ValueError("Plot selection outside UE/layer/RX/symbol axes")
    pc = build_pusch_configs(cfg)[ue]
    title = (
        f"{capture.source_kind}; SNR={capture.snr_db} dB; "
        f"MCS={cfg.resolved_mcs}, Qm={int(pc.tb.num_bits_per_symbol)}; "
        f"batch=0, UE={ue}, layer={layer}, RX={rx}"
    )
    # Channel panels, all [T, F] at batch 0. The despread LS exists only at the
    # nonzero DMRS REs of this port; every other RE is NaN (blank), so only
    # the active comb is drawn and the other CDM group's zeros are not.
    select = (0, 0, rx, ue, layer)
    channels = {}
    if capture.truth is not None:
        channels["True discrete channel"] = array(capture.truth[select])
    sparse = np.full(trace.ls_grid.shape[-2:], np.nan + 1j * np.nan, np.complex64)
    indices = array(trace.pilot_indices[ue, layer])
    active = array(trace.pilot_grid[ue, layer]).reshape(-1)[indices] != 0
    sparse.flat[indices[active]] = array(trace.ls_pilots[select])[active]
    channels["CDM LS at active DMRS"] = sparse
    channels["LS linear interpolation"] = array(trace.ls_grid[select])
    for key, result in trace.comparisons.items():
        name = key.split("__")[0]
        if name not in channels:
            channels[name] = array(result.channel[select])
    channel_panels(root, channels, title, show=show)

    # Front end: raw IQ with CPs, one CP-free symbol, |Y| of that symbol per
    # shifted FFT bin (guards visible at both edges) and |Y| over the slot.
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    iq = array(capture.iq[0, rx])
    axes[0, 0].plot(iq.real, label="I", lw=0.6)
    axes[0, 0].plot(iq.imag, label="Q", lw=0.6)
    axes[0, 0].set(xlabel="Sample index (CP included)", ylabel="Normalized amplitude")
    axes[0, 0].legend()
    useful = array(trace.useful_iq[0, rx, symbol])
    axes[0, 1].plot(useful.real, label="I after CP removal")
    axes[0, 1].plot(useful.imag, label="Q after CP removal")
    axes[0, 1].set(
        xlabel=f"Useful sample, symbol {symbol}", ylabel="Normalized amplitude"
    )
    axes[0, 1].legend()
    spectrum = array(trace.fft_grid[0, 0, rx])
    axes[1, 0].plot(np.abs(spectrum[symbol]))
    axes[1, 0].set(
        xlabel=f"Shifted FFT bin, DC={cfg.fft_size // 2}",
        ylabel="|Y|",
        title=f"Symbol {symbol}",
    )
    image = axes[1, 1].imshow(np.abs(spectrum), origin="lower", aspect="auto")
    axes[1, 1].set(
        xlabel="Shifted FFT bin",
        ylabel="OFDM symbol",
        title="Received resource grid |Y|",
    )
    fig.colorbar(image, ax=axes[1, 1])
    fig.suptitle(title)
    save_figure(fig, root, "iq_fft.png", show)

    fig, axes = plt.subplots(
        cfg.num_ue,
        cfg.num_layers,
        figsize=(6 * cfg.num_layers, 3 * cfg.num_ue),
        squeeze=False,
    )
    for u in range(cfg.num_ue):
        for l in range(cfg.num_layers):
            reserved = array(trace.reserved_mask[u, l]).astype(bool)
            active = array(trace.pilot_grid[u, l]) != 0
            # Full FFT includes guards: 0 guard, 1 data, 2 reserved zero, 3 pilot.
            mask = np.zeros((cfg.num_ofdm_symbols, cfg.fft_size))
            left, right = cfg.guard_carriers
            mask[:, left : cfg.fft_size - right] = 1 + reserved + active
            ax = axes[u, l]
            im = ax.imshow(
                mask, origin="lower", aspect="auto", vmin=0, vmax=3, cmap="viridis"
            )
            port = build_pusch_configs(cfg)[u].dmrs.dmrs_port_set[l]
            ax.set(
                title=f"UE={u}, layer={l}, DMRS port={port}",
                xlabel="Shifted FFT bin",
                ylabel="OFDM symbol",
            )
    fig.colorbar(
        im,
        ax=list(axes.flat),
        ticks=[0, 1, 2, 3],
        label="0 guard; 1 data; 2 reserved zero; 3 DMRS",
    )
    fig.suptitle(
        "Actual grant and pilot pattern; used subcarrier k maps to left_guard+k"
    )
    # Colorbar spans axes: avoid tight_layout's known warning for this figure.
    fig.savefig(root / "grant.png", dpi=120)
    plt.close(fig)

    # Detection, one column per CE/RX pair: equalized data symbols of the
    # selected stream (UE-major stream index), TB LLRs after layer demapping,
    # and the first decoded bits against the reference TB.
    comparisons = list(trace.comparisons.items())
    fig, axes = plt.subplots(
        3, len(comparisons), figsize=(4 * len(comparisons), 9), squeeze=False
    )
    stream = ue * cfg.num_layers + layer
    data_mask = array(trace.reserved_mask[ue, layer]) == 0
    for col, (key, result) in enumerate(comparisons):
        symbols = array(result.symbols[0, 0, :, :, stream])[data_mask]
        axes[0, col].scatter(symbols.real, symbols.imag, s=2, alpha=0.5)
        axes[0, col].set(title=key, xlabel="I, gain-normalized", ylabel="Q")
        axes[0, col].set_aspect("equal", adjustable="datalim")
        llr = array(result.llr_tb[0, ue])
        axes[1, col].plot(llr, lw=0.5)
        axes[1, col].set(
            xlabel="Coded bit after layer demapper", ylabel="LLR = log P(1)/P(0)"
        )
        decoded = array(result.decoded[0, ue])
        axes[2, col].plot(decoded[:256], ".", label="LDPC decoded")
        if capture.payload is not None:
            axes[2, col].plot(
                array(capture.payload[0, ue])[:256], "+", label="Reference TB"
            )
        axes[2, col].set(
            xlabel="First 256 TB bits",
            ylabel="bit",
            title=f"CRC pass={bool(result.crc_ok[0, ue])}; BLER={result.metrics['bler']}",
        )
        axes[2, col].legend(fontsize=7)
    fig.suptitle(title)
    save_figure(fig, root, "detection.png", show)

    # Coefficient W[stream, rx] over [T, F]; all columns share one |W| scale.
    fig, axes = plt.subplots(
        2, len(comparisons), figsize=(4 * len(comparisons), 6), squeeze=False
    )
    weights = [array(r.weights[0, 0, :, :, stream, rx]) for _, r in comparisons]
    vmax = max(float(np.abs(w).max()) for w in weights)
    for col, ((key, _), value) in enumerate(zip(comparisons, weights)):
        for row, (v, low, high, cmap) in enumerate(
            (
                (np.abs(value), 0, vmax, "viridis"),
                (np.angle(value), -np.pi, np.pi, "twilight"),
            )
        ):
            im = axes[row, col].imshow(
                v, origin="lower", aspect="auto", vmin=low, vmax=high, cmap=cmap
            )
            axes[row, col].set(
                title=key, xlabel="Used subcarrier", ylabel="OFDM symbol"
            )
            fig.colorbar(
                im, ax=axes[row, col], label="|W|" if row == 0 else "angle W, rad"
            )
    fig.suptitle(
        f"Per-RE weights after channel interpolation; no weight interpolation. UE={ue}, L={layer}, RX={rx}"
    )
    save_figure(fig, root, "weights.png", show)

    # Matrix view complements one coefficient's time/frequency image.
    fig, axes = plt.subplots(
        2, len(comparisons), figsize=(4 * len(comparisons), 6), squeeze=False
    )
    for col, (key, result) in enumerate(comparisons):
        for row, (matrix, label) in enumerate(
            ((result.detector_h, "H [RX,K]"), (result.covariance, "S [RX,RX]"))
        ):
            im = axes[row, col].imshow(
                np.abs(array(matrix[0, 0, symbol, 0])), aspect="auto"
            )
            axes[row, col].set(
                title=f"{key}: |{label}|", xlabel="K or RX index", ylabel="RX index"
            )
            fig.colorbar(im, ax=axes[row, col])
    fig.suptitle(f"Detector input matrices, symbol={symbol}, used subcarrier=0")
    save_figure(fig, root, "matrices.png", show)
    return title


def render_metrics(root, rows):
    """Plot pooled BLER and NMSE (dB) versus SNR, one curve per CE/RX pair."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    keys = sorted({row["comparison"] for row in rows})
    for key in keys:
        selected = [
            r for r in rows if r["comparison"] == key and r["snr_db"] is not None
        ]
        for axis, metric in zip(axes, ("bler", "nmse_db")):
            valid = [r for r in selected if r[metric] is not None]
            if valid:
                axis.plot(
                    [r["snr_db"] for r in valid],
                    [r[metric] for r in valid],
                    "o-",
                    label=key,
                )
    for axis, label in zip(
        axes, ("Reference TB BLER (all attempts)", "NMSE, dB (energy-weighted)")
    ):
        axis.set(xlabel="SNR, dB", ylabel=label)
        axis.grid(True)
        if axis.lines:
            axis.legend(fontsize=7)
        else:
            axis.text(
                0.5,
                0.5,
                "Unavailable without valid reference",
                ha="center",
                transform=axis.transAxes,
            )
    axes[0].set_ylim(-0.03, 1.03)
    fig.suptitle("Debug sample counts; not a statistical BLER benchmark")
    save_figure(fig, root, "metrics.png")


def index(root, title, rows, open_browser=False):
    """Write root/index.html with every PNG below root and the metric rows."""
    root = Path(root)
    items = []
    for image in sorted(root.rglob("*.png")):
        relative = image.relative_to(root).as_posix()
        items.append(
            f'<h3>{html.escape(relative)}</h3><a href="{relative}"><img loading="lazy" src="{relative}"></a>'
        )
    metrics = html.escape(json.dumps(rows, indent=2, allow_nan=False))
    content = (
        '<!doctype html><meta charset="utf-8"><title>UL processing debugger</title>'
        "<style>body{font:16px sans-serif;margin:24px}img{max-width:100%}pre{overflow:auto}"
        "h3{margin-top:32px}</style>"
        f"<h1>{html.escape(title)}</h1><p>Saved offline figures. Click to enlarge. "
        "No RF operation. Smoke results are not a statistical benchmark.</p>"
        "<p>Receiver weights are computed per RE after channel interpolation; "
        "there is no receiver-weight interpolation stage.</p>"
        + "".join(items)
        + f"<h2>Counts and metrics</h2><pre>{metrics}</pre>"
    )
    (root / "index.html").write_text(content)
    if open_browser:
        webbrowser.open((root / "index.html").resolve().as_uri())
    return root / "index.html"
