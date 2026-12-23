#!/usr/bin/env python3
"""Open this file in an IDE and press Run. No command-line arguments are needed.

IDE front end of ``python -m wp_study``: the settings below are translated
into the command-line arguments of wp_study.__main__.main, and
CONFIG_OVERRIDES are applied on top of CONFIG_FILE in a temporary copy.
"""
from pathlib import Path
import os
import sys
import tempfile

# Edit these settings, then run this file in a fresh Python process.
STAGE = "all"  # all, generate, measure, train, report, init, or merge
CONFIG_FILE = "configs/wp_study/study.json"
OUTPUT_DIRECTORY = "runs/ide_study"

# Override any top-level setting from the JSON configuration here.
# Use a new output directory when changing simulation settings.
CONFIG_OVERRIDES = {
    "channels": ["cdl-c"],  # cdl-b, cdl-c, cdl-d, uma, umi, rt
    "scenarios": ["1UE1L"],  # 1UE1L, 1UE2L, 2UE4L
    "estimators": ["perfect", "ls_lin"],
    "drops_per_cell": 100,
    "train_min_samples": 30,
}

# Start with one perfect/LS pair. Set to None to run the complete plan.
# Re-running processes the next unfinished searches.
MAX_NEW_SEARCHES = 2
DEVICE = "cuda"  # cuda (required), cpu, or auto
GPU_ID = 0  # Physical GPU index exposed to this process as cuda:0
CPU_THREADS = 2  # OMP_NUM_THREADS unless already set in the environment
# Parallel workers: each takes the channel groups with
# int(channel_id, 16) % SHARD_COUNT == SHARD_INDEX, in its own output directory.
SHARD_INDEX = 0
SHARD_COUNT = 1
MERGE_SOURCES = []  # Example: ["runs/worker0", "runs/worker1"]
FORCE_TRAIN = False  # Refit models even if fewer than train_every new results arrived

BASE_DIRECTORY = Path(__file__).resolve().parent


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else BASE_DIRECTORY / path


RECOVER_DEAD_LOCAL_LOCK = False  # Opt in only for verified dead local v2 owners.


def _run():
    """Launch the existing pipeline with editable IDE settings."""
    # Set runtime options before importing numerical libraries.
    if DEVICE not in ("cuda", "cpu", "auto"):
        raise ValueError("DEVICE must be cuda, cpu, or auto")
    if type(GPU_ID) is not int or GPU_ID < 0:
        raise ValueError("GPU_ID must be a nonnegative integer")
    if DEVICE in ("cuda", "cpu"):
        visibility = str(GPU_ID) if DEVICE == "cuda" else ""
        if "torch" in sys.modules and os.environ.get("CUDA_VISIBLE_DEVICES") != visibility:
            raise RuntimeError("Restart the IDE Python process before changing GPU visibility.")
        os.environ["CUDA_VISIBLE_DEVICES"] = visibility
    os.environ["WP_STUDY_DEVICE"] = DEVICE
    os.environ.setdefault("OMP_NUM_THREADS", str(CPU_THREADS))
    os.environ.setdefault("MPLBACKEND", "Agg")

    if DEVICE == "cuda" and STAGE in ("all", "generate", "measure"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required but unavailable. Select an interpreter with CUDA-enabled "
                "PyTorch, check the NVIDIA driver and GPU_ID, then restart the IDE process. "
                "Set DEVICE = 'cpu' only if a CPU run is intended."
            )
        try:
            torch.ones(1, device="cuda:0").sum().item()
            torch.cuda.synchronize()
        except Exception as exc:
            raise RuntimeError("CUDA initialization failed; no CPU fallback will be used.") from exc
        print(f"CUDA GPU {GPU_ID}: {torch.cuda.get_device_name(0)}; "
              f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}", flush=True)

    from wp_study.core import read_json, write_json
    from wp_study.__main__ import main

    settings = read_json(resolve_path(CONFIG_FILE))
    settings.update(CONFIG_OVERRIDES)
    output = resolve_path(OUTPUT_DIRECTORY)
    arguments = [STAGE, "--out", str(output),
                 "--shard-index", str(SHARD_INDEX), "--shard-count", str(SHARD_COUNT)]
    if MAX_NEW_SEARCHES is not None:
        arguments += ["--limit", str(MAX_NEW_SEARCHES)]
    if FORCE_TRAIN:
        arguments.append("--force-train")
    if MERGE_SOURCES:
        arguments += ["--sources", *[str(resolve_path(p)) for p in MERGE_SOURCES]]

    print(f"Stage: {STAGE}\nOutput: {output}\nNew-search limit: {MAX_NEW_SEARCHES}", flush=True)
    previous_directory = Path.cwd()
    try:
        # Also anchor relative custom RT scene paths to this script's directory.
        os.chdir(BASE_DIRECTORY)
        with tempfile.TemporaryDirectory(prefix="wp-study-ide-") as temporary:
            config_path = Path(temporary) / "config.json"
            write_json(config_path, settings)
            return main(arguments + ["--config", str(config_path)])
    finally:
        os.chdir(previous_directory)


def run():
    """Apply the explicit IDE recovery setting only for this invocation."""
    from wp_study.locking import recovery_policy
    with recovery_policy(RECOVER_DEAD_LOCAL_LOCK):
        return _run()


if __name__ == "__main__":
    raise SystemExit(run())
