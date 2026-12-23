"""Validate run settings and prepare the local output directory.

Turns ``settings.py`` into the frozen data contract RUN/spec.json shared by
dataset generation, training and evaluation, owns the RUN directory checks,
and assigns every channel drop to the train/val/test split.
"""

import json
from collections import defaultdict

import numpy as np

from mimo64_lab import settings as S
from denoiserx_lab.workflow import configure
from wp_study.core import DEFAULT, config, plan, read_json, write_json


def specification():
    """Build the saved dataset contract; smoke deliberately overrides sweep knobs.

    Fixed geometry: 64 RX ports, 16 PRB (F = 192 used subcarriers) on a
    256-bin FFT, scenario 2UE4L (two UEs with two layers each), LS front end
    with linear interpolation ("ls_lin") as the classical CE. Smoke: CDL-C,
    QPSK, 0 dB, three drops, one slot per shard. Large: the sweep of settings.

    Returns:
        dict(schema, config, snrs, slots) as stored in spec.json.
    """
    if S.PROFILE not in ("smoke", "large"):
        raise ValueError("PROFILE must be smoke or large")
    smoke = S.PROFILE == "smoke"
    cfg = json.loads(json.dumps(DEFAULT))
    cfg.update(
        seed=S.SEED,
        num_rx_ant=64,
        num_prb=16,
        fft_size=256,
        channels=["cdl-c"] if smoke else S.CHANNELS,
        scenarios=["2UE4L"],
        estimators=["ls_lin"],
        modulations=["qpsk"] if smoke else S.MODULATIONS,
        drops_per_cell=3 if smoke else S.DROPS_PER_FAMILY,
    )
    if cfg["drops_per_cell"] < 3:
        raise ValueError("At least three channel drops per family are required")
    snrs = [0.0] if smoke else S.SNR_DB
    slots = 1 if smoke else S.SLOTS_PER_SHARD
    if not snrs or not np.isfinite(snrs).all() or len(set(snrs)) != len(snrs):
        raise ValueError("SNR values must be finite, nonempty and unique")
    if type(slots) is not int or slots < 1:
        raise ValueError("SLOTS_PER_SHARD must be a positive integer")
    return dict(schema=1, config=cfg, snrs=snrs, slots=slots)


def initialize():
    """Prepare the run directory, refusing ambiguous legacy/recovery ownership."""
    configure(S.DEVICE)
    root = S.RUN
    if root.is_symlink():
        raise ValueError("RUN must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("workers.lock", ".workers.lock", ".writer.recovery"):
        if (root / name).exists() or (root / name).is_symlink():
            raise RuntimeError(f"Protected ownership marker: {name}")
    return root


def check_spec(root):
    """Refuse reuse with different data settings before writing any sample."""
    spec = specification()
    path = root / "spec.json"
    if path.exists() and read_json(path) != spec:
        raise ValueError("Settings differ from saved bank; select a new RUN directory")
    write_json(path, spec)
    write_json(root / "channel_config.json", spec["config"])
    config(root / "channel_config.json")
    return spec


def rows_with_split(cfg):
    """Keep every SNR/modulation of one channel in the same data split.

    Yields (plan row, split). Within each channel family the i-th distinct
    drop goes to "val" if i % 10 == 0, "test" if i % 10 == 1, else "train"
    (10/10/80 %), so no channel realisation is seen in two splits.
    """
    # Assignment is by drop, shared across every modulation and SNR of a channel.
    groups = {}
    counts = defaultdict(int)
    for row in plan(cfg):
        if row["channel_id"] not in groups:
            index = counts[row["channel"]]
            counts[row["channel"]] += 1
            if index % 10 == 0:
                split = "val"
            elif index % 10 == 1:
                split = "test"
            else:
                split = "train"
            groups[row["channel_id"]] = split
        yield row, groups[row["channel_id"]]
