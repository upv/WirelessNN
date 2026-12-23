"""Configuration, portable artifacts, deterministic plans, and BLER search."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

SCENARIOS = {"1UE1L": (1, 1), "1UE2L": (1, 2), "2UE4L": (2, 2)}
FAMILIES = ("cdl-b", "cdl-c", "cdl-d", "uma", "umi", "rt")
DEFAULT = dict(
    schema=1, seed=2026, drops_per_cell=20,
    channels=["cdl-c"], scenarios=["1UE1L"], modulations=["qpsk"],
    num_rx_ant=8, num_prb=12, fft_size=256, carrier_frequency=3.5e9,
    subcarrier_spacing_khz=30, dmrs_additional_position=1,
    delay_spread_ns=[30, 1000], speed_kmh=[0, 60],
    estimators=["perfect", "ls_lin"], receiver="lmmse", target_bler=0.1,
    snr_min=-20., snr_max=40., snr_tolerance=0.5,
    blocks_per_ue=1024, batch_size=16, max_wp_interval_db=3.,
    train_min_samples=30, train_every=10,
    rt=dict(scene="empty", max_depth=3, samples_per_src=10000,
            bs_position=[0, 0, 10], ue_x=[10, 100], ue_y=[-30, 30], ue_height=1.5),
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path):
    return json.loads(Path(path).read_text())


def config(path):
    supplied = read_json(path)
    unknown = supplied.keys() - DEFAULT.keys()
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    cfg = json.loads(canonical(DEFAULT))
    cfg.update(supplied)
    if not isinstance(cfg["rt"], dict) or set(cfg["rt"]) - set(DEFAULT["rt"]):
        raise ValueError("Invalid RT configuration keys")
    cfg["rt"] = {**DEFAULT["rt"], **cfg["rt"]}
    canonical(cfg)  # Reject NaN/Infinity before search or persistence.
    if cfg["schema"] != 1:
        raise ValueError("Unsupported schema")
    for key, allowed in (("channels", FAMILIES), ("scenarios", SCENARIOS),
                         ("modulations", ("qpsk", "qam16", "qam64"))):
        values = cfg[key]
        if not values or len(set(values)) != len(values) or set(values) - set(allowed):
            raise ValueError(f"Invalid {key}: {values}")
    for key in ("drops_per_cell", "blocks_per_ue", "batch_size", "train_every", "train_min_samples"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["train_min_samples"] < 10:
        raise ValueError("At least 10 samples are required for grouped model selection")
    if not 0 < cfg["target_bler"] < 1 or not cfg["snr_min"] < cfg["snr_max"]:
        raise ValueError("Invalid BLER target or SNR bounds")
    if cfg["snr_tolerance"] <= 0 or cfg["max_wp_interval_db"] <= 0:
        raise ValueError("SNR tolerances must be positive")
    for key in ("delay_spread_ns", "speed_kmh"):
        lo, hi = cfg[key]
        if lo < 0 or hi < lo or (key == "delay_spread_ns" and lo == 0):
            raise ValueError(f"Invalid range: {key}")
    if cfg["receiver"] != "lmmse" or not cfg["estimators"] or len(set(cfg["estimators"])) != len(cfg["estimators"]) or set(cfg["estimators"]) - {"perfect", "ls_lin", "ls_nn"}:
        raise ValueError("Use LMMSE and perfect, ls_lin, or ls_nn CSI")
    if cfg["num_rx_ant"] not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("Unsupported RX array size")
    if any(cfg["num_rx_ant"] < math.prod(SCENARIOS[s]) for s in cfg["scenarios"]):
        raise ValueError("This study requires at least one RX port per scheduled layer")
    if type(cfg["num_prb"]) is not int or cfg["num_prb"] <= 0 or cfg["fft_size"] < 12*cfg["num_prb"]:
        raise ValueError("Invalid PRB/FFT geometry")
    if cfg["carrier_frequency"] <= 0 or cfg["subcarrier_spacing_khz"] <= 0:
        raise ValueError("Carrier and subcarrier frequencies must be positive")
    if cfg["dmrs_additional_position"] not in (0, 1, 2, 3):
        raise ValueError("DMRS additional position must be 0..3")
    return cfg


def plan(cfg):
    """All MCS values for a drop share a channel group and identical generation seed."""
    rows = []
    for drop in range(cfg["drops_per_cell"]):
        for family in cfg["channels"]:
            for scenario in cfg["scenarios"]:
                group = digest([cfg["seed"], drop, family, scenario])[:20]
                seed = int(group[:8], 16) % (2**31 - 1)
                rng = np.random.default_rng(seed)
                delay = float(np.exp(rng.uniform(*np.log(cfg["delay_spread_ns"]))))
                speed = float(rng.uniform(*cfg["speed_kmh"]))
                for modulation in cfg["modulations"]:
                    for estimator in cfg["estimators"]:
                        rows.append(dict(id=digest([group, modulation, estimator])[:20], channel_id=group,
                                         seed=seed, channel=family, scenario=scenario, estimator=estimator,
                                         modulation=modulation, delay_spread_ns=delay, speed_kmh=speed))
    return rows


def wilson(errors, count, z=1.959963984540054):
    if count <= 0:
        return [0., 1.]
    p = errors / count
    d = 1 + z*z/count
    c = (p + z*z/(2*count)) / d
    r = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / d
    return [max(0., c-r), min(1., c+r)]


def search(probe, cfg):
    """Fixed sample budget at each SNR; never turn a censored bound into a label.

    Per-UE Wilson intervals are averaged, avoiding a false independent-TB
    assumption across simultaneous users. Bonferroni covers all probes/users.
    The resulting bracket assumes a monotone population BLER curve.
    """
    from scipy.stats import norm
    from sklearn.isotonic import IsotonicRegression

    lo, hi = cfg["snr_min"], cfg["snr_max"]
    target = cfg["target_bler"]
    max_points = 2 + max(0, math.ceil(math.log2(max(1, (hi-lo)/cfg["snr_tolerance"]))))
    z = float(norm.ppf(1 - .05/(2*max_points*2)))  # At most two UEs.
    points = {}

    def evaluate(snr):
        snr = round(float(snr), 8)
        if snr not in points:
            p = dict(probe(snr))
            intervals = [wilson(e, n, z) for e, n in zip(p["errors_per_ue"], p["blocks_per_ue"])]
            p.update(snr_db=snr, bler=float(np.mean(np.array(p["errors_per_ue"])/p["blocks_per_ue"])),
                     interval=np.mean(intervals, axis=0).tolist())
            points[snr] = p
        return points[snr]

    a, b = evaluate(lo), evaluate(hi)
    status = None
    if a["interval"][1] < target:
        status = "below_range"
    elif b["interval"][0] > target:
        status = "above_range"
    elif a["bler"] <= target or b["bler"] >= target:
        status = "uncertain"
    else:
        # Bisection on the measured BLER until the SNR bracket is tighter than the tolerance.
        while hi - lo > cfg["snr_tolerance"]:
            mid = (lo + hi) / 2
            if evaluate(mid)["bler"] > target:
                lo = mid
            else:
                hi = mid

    ordered = [points[k] for k in sorted(points)]
    x = np.array([p["snr_db"] for p in ordered])
    # Monotone nonincreasing fit of BLER versus SNR; interpolation gives the working point.
    y = IsotonicRegression(increasing=False).fit_transform(x, [p["bler"] for p in ordered])
    crossing = np.where((y[:-1] > target) & (y[1:] <= target))[0]
    estimate = None
    if len(crossing):
        i = crossing[0]
        estimate = float(x[i] + (x[i + 1] - x[i]) * (y[i] - target) / (y[i] - y[i + 1]))

    above = [p["snr_db"] for p in ordered if p["interval"][0] > target]
    below = [p["snr_db"] for p in ordered if p["interval"][1] < target]
    bounds = [max(above) if above else None, min(below) if below else None]
    if status is None:
        status = (
            "measured"
            if (
                None not in bounds
                and 0 < bounds[1] - bounds[0] <= cfg["max_wp_interval_db"]
                and estimate is not None
            )
            else "uncertain"
        )
    if None not in bounds and bounds[0] >= bounds[1]:
        status = "nonmonotone"

    return dict(
        status=status,
        wp_snr_db=estimate,
        wp_interval_db=bounds,
        confidence_method="95% Bonferroni simultaneous per-UE Wilson approximation; monotone BLER assumed",
        points=ordered,
    )
