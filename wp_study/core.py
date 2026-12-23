"""Configuration, portable artifacts, deterministic plans, and BLER search.

This module is the dependency-free core of the frozen-channel working-point
study (``python -m wp_study``). It knows nothing about Sionna or PyTorch; the
physics lives in :mod:`wp_study.physics`, model fitting in
:mod:`wp_study.models` and the HTML/CSV output in :mod:`wp_study.report`.

What a "working point" (WP) is here: for one saved slot channel
``h [1, 1, RX, UE, A, T, Nfft]`` and one (modulation, CSI estimator) pair, the
SNR at which the transport-block error rate of the full PUSCH chain
(TX -> frozen channel -> AWGN -> CE -> LMMSE -> demapping -> LDPC) equals
``target_bler``. The channel is held fixed while bits and noise are redrawn,
so the label is a *conditional* WP of that channel, not an ensemble average.

Entry points and data flow:

* :func:`config` reads a JSON file, fills it from :data:`DEFAULT` and validates
  it. The canonical JSON of the result is hashed (:func:`digest`) and pins the
  output directory to one configuration.
* :func:`plan` expands the configuration into deterministic rows. One channel
  group (``channel_id``) per (drop, channel family, scenario); one row
  (``id``) per (channel group, modulation, CSI estimator). All rows of a group
  share the channel seed, delay spread and speed, so they replay the same
  saved channel. That is what makes perfect/LS CSI pairs comparable.
* :func:`search` asks a probe (``physics.Probe``) for transport-block error
  counts at chosen SNRs, bisects towards ``target_bler`` and classifies the
  result (``measured``, ``uncertain``, ``below_range``, ``above_range``,
  ``nonmonotone``) using simultaneous Wilson confidence intervals.
* :func:`write_json`, :func:`read_json`, :func:`checksum` are the artifact I/O.
  Writes are atomic (temp file + fsync + rename), so an interrupted run never
  leaves a truncated JSON behind.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

# Scenario name -> (co-scheduled UEs, layers per UE). Each UE has as many
# antenna ports as layers (see physics.simulator), so 2UE4L means two rank-2 UEs.
SCENARIOS = {"1UE1L": (1, 1), "1UE2L": (1, 2), "2UE4L": (2, 2)}
# Channel families: 3GPP TR 38.901 CDL-B/C/D link models, UMa/UMi system-level
# drops, and "rt" for a Sionna RT ray-traced scene.
FAMILIES = ("cdl-b", "cdl-c", "cdl-d", "uma", "umi", "rt")
# Every accepted configuration key with its default. Units: Hz for
# carrier_frequency, kHz for subcarrier_spacing_khz, ns for delay_spread_ns
# (log-uniform range), km/h for speed_kmh (uniform range), dB for all SNR
# quantities; snr_tolerance is the final bisection bracket width and
# max_wp_interval_db the widest confidence bracket that still counts as
# "measured". rt: scene name or scene.xml path, ray-tracing depth/samples, BS
# position and the box (x, y ranges in m, fixed height) UE positions are drawn from.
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
    """Canonical JSON text (sorted keys, no whitespace, NaN/Infinity rejected)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    """SHA-256 hex digest of the canonical JSON of ``value``; used for IDs and config pins."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def checksum(path):
    """SHA-256 hex digest of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Atomically write pretty, key-sorted JSON (temp file in the same directory, fsync, rename)."""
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
    """Load a study configuration, merge it over :data:`DEFAULT` and validate every field.

    Unknown keys are errors (a typo must not silently fall back to a default).
    The ``rt`` sub-dictionary is merged key by key. The returned dict is a
    fresh copy that round-trips through canonical JSON.
    """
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
    # The delay spread is drawn log-uniformly, so its lower bound must be > 0.
    for key in ("delay_spread_ns", "speed_kmh"):
        lo, hi = cfg[key]
        if lo < 0 or hi < lo or (key == "delay_spread_ns" and lo == 0):
            raise ValueError(f"Invalid range: {key}")
    if cfg["receiver"] != "lmmse" or not cfg["estimators"] or len(set(cfg["estimators"])) != len(cfg["estimators"]) or set(cfg["estimators"]) - {"perfect", "ls_lin", "ls_nn"}:
        raise ValueError("Use LMMSE and perfect, ls_lin, or ls_nn CSI")
    if cfg["num_rx_ant"] not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("Unsupported RX array size")
    # Linear MIMO detection needs RX >= UE·L total streams.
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
    """All MCS values for a drop share a channel group and identical generation seed.

    The plan is a pure function of the configuration, so every worker, shard
    and resumed run computes the same rows in the same order.

    Loop order: drop -> channel family -> scenario defines one channel group;
    inside it, modulation -> estimator defines the rows.

    * ``channel_id`` = first 20 hex digits of SHA-256([seed, drop, family, scenario]).
    * channel ``seed`` = int(channel_id[:8], 16) mod (2³¹ − 1). It seeds the
      simulator, the RT UE positions and RT ray sampling, and the per-SNR probe
      streams (physics.Probe).
    * ``delay_spread_ns`` is log-uniform in the configured range,
      τ = exp(U(ln τ_lo, ln τ_hi)); ``speed_kmh`` is uniform. Both are drawn
      from a NumPy generator seeded by the channel seed, delay first.
    * ``id`` = first 20 hex digits of SHA-256([channel_id, modulation, estimator]).

    Returns:
        list of dicts with keys id, channel_id, seed, channel, scenario,
        estimator, modulation, delay_spread_ns, speed_kmh.
    """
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
    """Wilson score interval [lower, upper] for a binomial error rate.

    With p̂ = errors/n:
        center = (p̂ + z²/(2n)) / (1 + z²/n)
        half   = z·√(p̂(1−p̂)/n + z²/(4n²)) / (1 + z²/n)
    clipped to [0, 1]. The default z is the two-sided 95 % normal quantile.
    An empty sample (n = 0) gives the uninformative interval [0, 1].
    """
    if count <= 0:
        return [0., 1.]
    p = errors / count
    denominator = 1 + z*z/count
    center = (p + z*z/(2*count)) / denominator
    half_width = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / denominator
    return [max(0., center-half_width), min(1., center+half_width)]


def search(probe, cfg):
    """Fixed sample budget at each SNR; never turn a censored bound into a label.

    Per-UE Wilson intervals are averaged, avoiding a false independent-TB
    assumption across simultaneous users. Bonferroni covers all probes/users.
    The resulting bracket assumes a monotone population BLER curve.

    Args:
        probe: callable ``probe(snr_db) -> {"errors_per_ue": [UE], "blocks_per_ue": [UE]}``
            (physics.Probe). Every SNR gets the same fixed number of transport
            blocks per UE (no early stopping), which keeps the counts binomial.
        cfg: validated configuration (snr_min, snr_max, snr_tolerance,
            target_bler, max_wp_interval_db).

    Returns:
        dict with ``status``, ``wp_snr_db`` (interpolated WP in dB or None),
        ``wp_interval_db`` = [lower, upper] confidence bracket (either may be
        None), ``confidence_method`` and ``points`` (every probed SNR in
        ascending order with counts, pooled ``bler`` and averaged ``interval``).

    Procedure:

    1. Probe both ends of [snr_min, snr_max]. If the BLER upper bound at
       snr_min is already below target, the WP lies below the range
       (``below_range``); if the lower bound at snr_max is still above target,
       it lies above (``above_range``). These are censored results and never
       get a WP label. If the point estimates do not bracket the target, the
       result is ``uncertain``.
    2. Otherwise bisect on the measured BLER until the SNR bracket is no wider
       than snr_tolerance.
    3. Fit a nonincreasing isotonic regression of BLER versus SNR through all
       probed points and linearly interpolate the first downward crossing of
       the target: WP = x_i + (x_{i+1} − x_i)·(y_i − target)/(y_i − y_{i+1}).
    4. Confidence bracket: lower = highest SNR whose BLER is confidently above
       target (interval lower bound > target), upper = lowest SNR whose BLER is
       confidently below target (interval upper bound < target). Under a
       monotone BLER curve the true WP lies in [lower, upper].
    5. ``measured`` requires both bounds, 0 < upper − lower <= max_wp_interval_db
       and an interpolated WP; anything else that was not censored is
       ``uncertain``. If lower >= upper, the confident statements contradict
       monotonicity and the status becomes ``nonmonotone`` whatever was set
       before.
    """
    from scipy.stats import norm
    from sklearn.isotonic import IsotonicRegression

    lo, hi = cfg["snr_min"], cfg["snr_max"]
    target = cfg["target_bler"]
    # Bonferroni correction: at most max_points probes (2 endpoints plus
    # ceil(log2(range/tolerance)) bisection steps) times at most two UEs, each
    # with a two-sided interval, so z = Φ⁻¹(1 − 0.05/(2·max_points·2)) gives
    # >= 95 % simultaneous coverage of every per-UE interval of the search.
    max_points = 2 + max(0, math.ceil(math.log2(max(1, (hi-lo)/cfg["snr_tolerance"]))))
    z = float(norm.ppf(1 - .05/(2*max_points*2)))  # At most two UEs.
    points = {}

    def evaluate(snr):
        # Probe once per SNR (rounded to 8 decimals, the probe cache key
        # precision). bler is the mean of the per-UE BLERs; interval is the
        # element-wise mean of the per-UE Wilson bounds. Under simultaneous
        # coverage each per-UE bound holds, so the averaged bounds hold for the
        # averaged BLER without assuming that the UEs' blocks are independent.
        snr = round(float(snr), 8)
        if snr not in points:
            p = dict(probe(snr))
            intervals = [wilson(e, n, z) for e, n in zip(p["errors_per_ue"], p["blocks_per_ue"])]
            p.update(snr_db=snr, bler=float(np.mean(np.array(p["errors_per_ue"])/p["blocks_per_ue"])),
                     interval=np.mean(intervals, axis=0).tolist())
            points[snr] = p
        return points[snr]

    low_point, high_point = evaluate(lo), evaluate(hi)
    status = None
    if low_point["interval"][1] < target:
        status = "below_range"
    elif high_point["interval"][0] > target:
        status = "above_range"
    elif low_point["bler"] <= target or high_point["bler"] >= target:
        status = "uncertain"
    else:
        # Bisection on the measured BLER: keep BLER(lo) > target >= BLER(hi).
        while hi - lo > cfg["snr_tolerance"]:
            mid = (lo + hi) / 2
            if evaluate(mid)["bler"] > target:
                lo = mid
            else:
                hi = mid

    # Isotonic (monotone nonincreasing) fit through all probed points and
    # linear interpolation of the first crossing of the target.
    ordered = [points[k] for k in sorted(points)]
    x = np.array([p["snr_db"] for p in ordered])
    y = IsotonicRegression(increasing=False).fit_transform(x, [p["bler"] for p in ordered])
    crossing = np.where((y[:-1] > target) & (y[1:] <= target))[0]
    estimate = None
    if len(crossing):
        i = crossing[0]
        estimate = float(x[i] + (x[i + 1] - x[i]) * (y[i] - target) / (y[i] - y[i + 1]))

    # Confidence bracket [lower, upper] from the simultaneous intervals.
    above = [p["snr_db"] for p in ordered if p["interval"][0] > target]
    below = [p["snr_db"] for p in ordered if p["interval"][1] < target]
    bounds = [max(above) if above else None, min(below) if below else None]
    if status is None:
        status = (
            "measured"
            if (None not in bounds and 0 < bounds[1] - bounds[0] <= cfg["max_wp_interval_db"]
                and estimate is not None)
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
