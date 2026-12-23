"""Run a small end-to-end dataset demonstration from an IDE.

Under one lock on OUTPUT it chains the other launchers on a tiny configuration
(one CDL-C drop, 1UE1L, 16QAM, 8 RX antennas, 4 PRB, 64-point FFT): channel
bank -> dataset -> channel statistics, then runs debug_sample on every record
and plots equalized versus transmitted symbols (dataset_preview.png) with a
JSON summary (demo_summary.json).
"""
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEVICE = "cuda"  # cuda or cpu
OUTPUT = BASE / "runs/denoiserx_demo"
SNRS_DB = [-5., 5.]  # One dataset record and one preview panel per SNR.
BATCH_SIZE = 2  # Slots per record.

RECOVER_DEAD_LOCAL_LOCK = False  # Opt in only for verified dead local v2 owners.


def _run():
    """Run the demonstration; the child launchers are reconfigured through their module settings."""
    import json
    import numpy as np
    import matplotlib.pyplot as plt
    from wp_study.core import write_json
    from wp_study.locking import lock
    from denoiserx_lab.workflow import debug_sample
    import run_generate_channels_ide as channels
    import run_generate_denoiserx_dataset_ide as dataset
    import run_channel_statistics_ide as statistics

    root = Path(OUTPUT)
    root.mkdir(parents=True, exist_ok=True)
    with lock(root):
        cfg = root / "demo_config.json"
        write_json(cfg, dict(schema=1, seed=2026, drops_per_cell=1, channels=["cdl-c"],
                            scenarios=["1UE1L"], modulations=["qam16"], num_rx_ant=8,
                            num_prb=4, fft_size=64, estimators=["ls_lin"]))
        channels.CONFIG, channels.OUTPUT, channels.DEVICE = cfg, root / "channels", DEVICE
        channels.EXISTING_OUTPUT = "reuse"
        channels.run()
        dataset.CONFIG, dataset.CHANNELS = cfg, channels.OUTPUT
        dataset.OUTPUT, dataset.DEVICE = root / "dataset", DEVICE
        dataset.SNRS_DB, dataset.BATCH_SIZE = SNRS_DB, BATCH_SIZE
        dataset.EXISTING_OUTPUT = "archive"
        dataset.run()
        statistics.CHANNELS, statistics.OUTPUT = channels.OUTPUT, root / "statistics"
        statistics.EXISTING_OUTPUT = "archive"
        statistics.run()
        # Record i is SNRS_DB[i]: one channel and one modulation, records in SNR order.
        rows = []
        fig, axes = plt.subplots(1, len(SNRS_DB), figsize=(5 * len(SNRS_DB), 4), squeeze=False)
        debug = None
        for index, snr in enumerate(SNRS_DB):
            debug = debug_sample(dataset.OUTPUT, index, DEVICE)
            target = debug["sample"]["x_data"].detach().cpu().numpy().ravel()
            estimate = debug["x_hat"].detach().cpu().numpy().ravel()
            ax = axes[0, index]
            ax.scatter(estimate.real[:500], estimate.imag[:500], s=7, alpha=.35, label="Equalized")
            points = np.unique(target)
            ax.scatter(points.real, points.imag, marker="x", color="black", label="Transmitted constellation")
            ax.set(title=f"SNR {snr:g} dB; BCE {debug['metrics']['bce']:.3g}",
                   xlabel="In-phase", ylabel="Quadrature", xlim=(-2, 2), ylim=(-2, 2))
            ax.set_aspect("equal")
            ax.legend(fontsize=8)
            rows.append(dict(snr_db=snr, **debug["metrics"],
                             arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype))
                                     for k, v in debug["sample"].items()}))
        fig.tight_layout()
        fig.savefig(root / "dataset_preview.png", dpi=140)
        plt.close(fig)
        manifest = json.loads((dataset.OUTPUT / "manifest.json").read_text())
        summary = dict(channel="cdl-c", scenario="1UE1L", modulation="qam16",
                       shards=len(manifest["records"]), slots=sum(r["slots"] for r in manifest["records"]),
                       dataset_bytes=sum(p.stat().st_size for p in dataset.OUTPUT.glob("*.npz")),
                       samples=rows)
        write_json(root / "demo_summary.json", summary)
        print(json.dumps(summary, indent=2))
        print(f"Preview: {root / 'dataset_preview.png'}")
        return dict(summary=summary, debug=debug, output=root)


def run():
    """Apply the explicit IDE recovery setting only for this invocation.

    The child launchers apply their own RECOVER_DEAD_LOCAL_LOCK, so it is set
    to this file's value for the run and restored afterwards, even on error.
    """
    from wp_study.locking import recovery_policy
    import run_generate_channels_ide as channels
    import run_generate_denoiserx_dataset_ide as dataset
    import run_channel_statistics_ide as statistics
    launchers = (channels, dataset, statistics)
    previous = [launcher.RECOVER_DEAD_LOCAL_LOCK for launcher in launchers]
    try:
        for launcher in launchers:
            launcher.RECOVER_DEAD_LOCAL_LOCK = RECOVER_DEAD_LOCAL_LOCK
        with recovery_policy(RECOVER_DEAD_LOCAL_LOCK):
            return _run()
    finally:
        for launcher, value in zip(launchers, previous):
            launcher.RECOVER_DEAD_LOCAL_LOCK = value


if __name__ == "__main__":
    demo = run()  # Inspect demo['debug']['sample'] in the IDE variable explorer.
