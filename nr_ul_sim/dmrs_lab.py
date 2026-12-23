"""Inspectable, single-layer PUSCH DMRS experiments: python -m nr_ul_sim.dmrs_lab.

The educational estimator uses independent raw LS pilot samples (no CDM
despreading, valid for the lab's single port). Frequency and time weights are
explicit matrices. The ordinary simulator and its estimators are unchanged.

Scope: one UE, one layer, one UE antenna, DMRS type 1 (TS 38.211 6.4.1.1),
no interference. The lab sweeps DMRS layouts (mapping type, single/double
symbol, additional positions), UE speed and RMS delay spread through the full
chain TX -> CDL channel -> noise -> pilot LS + interpolation -> LMMSE ->
demapping -> LDPC and reports per method and SNR:

* BER and BLER, with a 95 % Wilson interval on the BLER (:func:`wilson_interval`);
* channel NMSE on the data REs, split into the region between the first and
  last DMRS symbol and the time edges outside it (:func:`region_masks`);
* useful (goodput) bits per slot, TB_bits · (1 − BLER), and Mbit/s.

Entry points: :func:`main` (CLI: one case per (additional position, speed,
delay spread), see :func:`build_parser`), :func:`run_case` (SNR sweep of one
case), :class:`PilotEstimator` (LS + separable interpolation in torch) and
:func:`interpolation_weights` (the weight matrices, also used by
:mod:`nr_ul_sim.dmrs_capture`). Output directory: ``results.json`` (manifest),
``metrics.csv``, one ``<case>_snr<i>.npz`` snapshot per point and the HTML
report of :mod:`nr_ul_sim.dmrs_lab_report`.

Estimator (per RX antenna; t = OFDM symbol, f = used subcarrier, d/k = DMRS
symbol/pilot subcarrier):

    ls[d, k]   = y[d, k] / p[d, k]
    h_hat[t, f] = Σ_d Σ_k Wt[t, d] · ls[d, k] · Wf[f, k]
    var[t, f]   = Σ_d Σ_k Wt[t, d]² · (N0 / |p[d, k]|²) · Wf[f, k]²

The variance assumes independent noise on every LS sample and ignores
interpolation bias; it is what the LMMSE detector receives as error variance.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .metrics import ErrorStats
from .parameters import SimConfig
from .pusch import build_pusch_configs, strip_guard_subcarriers
from .simulator import NRUplinkSimulator

METHODS = ("nearest", "linear_hold", "linear_extrapolate", "average")

# CLI description, kept verbatim so that --help does not depend on the module docstring.
_DESCRIPTION = """Inspectable, single-layer PUSCH DMRS experiments: python -m nr_ul_sim.dmrs_lab.

The educational estimator uses independent raw LS pilot samples (no CDM
despreading, valid for the lab's single port). Frequency and time weights are
explicit matrices. The ordinary simulator and its estimators are unchanged.
"""


def interpolation_weights(positions, size: int, method: str) -> np.ndarray:
    """Return [output coordinate, pilot coordinate] weights, including edges.

    linear_hold clamps at both edges; linear_extrapolate extends the first/last
    secant. A single pilot is held everywhere for every method. All methods
    are offline: estimates may use future pilots within the slot.

    The same function serves both axes: positions are DMRS symbol indices
    (time, size T) or pilot subcarrier indices (frequency, size F). With pilots
    at p_0 < ... < p_{n-1}, the estimate at x is Σ_j w[x, j] · ls[p_j]:

    * nearest: w[x, j] = 1 for the closest pilot (ties go to the lower one);
    * linear_hold: q = clip(x, p_0, p_{n-1}), then two-point linear
      interpolation between the pilots bracketing q, a = (q − p_lo)/(p_lo+1 − p_lo);
    * linear_extrapolate: same with q = x, so outside [p_0, p_{n-1}] the first
      or last secant is extended (a < 0 or a > 1);
    * average: w[x, j] = 1/n, the mean of all pilots.

    Every row sums to 1, so a constant channel is reproduced exactly.

    Args:
        positions: increasing pilot coordinates, [n].
        size: output length (T or F).
        method: one of ``METHODS``.

    Returns:
        float64 [size, n].
    """
    p = np.asarray(positions, dtype=float)
    if (p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all()
            or np.any(np.diff(p) <= 0) or size < 1
            or p[0] < 0 or p[-1] > size - 1):
        raise ValueError("pilot coordinates must be finite, increasing and inside the grid")
    if method not in METHODS:
        raise ValueError(f"unknown interpolation method: {method}")
    w = np.zeros((size, len(p)), dtype=np.float64)
    for x in range(size):
        if len(p) == 1:
            w[x, 0] = 1
        elif method == "average":
            w[x] = 1 / len(p)
        elif method == "nearest":
            w[x, np.argmin(abs(p - x))] = 1
        else:
            q = np.clip(x, p[0], p[-1]) if method == "linear_hold" else x
            lo = int(np.clip(np.searchsorted(p, q) - 1, 0, len(p) - 2))
            a = (q - p[lo]) / (p[lo + 1] - p[lo])
            w[x, lo], w[x, lo + 1] = 1 - a, a
    return w


class PilotEstimator:
    """Raw LS -> frequency weights -> time weights; single UE/port only.

    Returned variance propagates independent thermal noise with squared weights.
    It does not include channel interpolation bias or Doppler modelling error.

    Called like the simulator's estimators: ``estimator(y, no)`` with
    ``y [B, 1, RX, T, Nfft]`` returns ``(h_hat [B, 1, RX, 1, 1, T, F],
    var [1, 1, 1, 1, 1, T, F])``, ready for ``sim.rx.decode``.
    """

    def __init__(self, sim, frequency: str, time: str):
        cfg = sim.cfg
        if cfg.num_ue != 1 or cfg.num_layers != 1 or cfg.resolved_ue_ant != 1:
            raise ValueError("DMRS lab estimator supports exactly one UE, layer and TX antenna")
        self.guards = cfg.guard_carriers
        # Reference DMRS of UE 0 / stream 0 on the used subcarriers, zero on
        # data and on REs of the other CDM group; grid: [T, F] complex.
        # symbols: [D] DMRS symbol indices, carriers: [P] comb subcarriers
        # (type 1: every second subcarrier), pilots: [D, P].
        grid = sim.rx.pilot_grid[0, 0].to(sim.device)
        active = grid.abs() > 0
        self.symbols = torch.where(active.any(dim=-1))[0]
        self.carriers = torch.where(active[self.symbols[0]])[0]
        if not torch.all(active[self.symbols] == active[self.symbols[0]]):
            raise ValueError("lab requires the same pilot comb at each DMRS symbol")
        self.pilots = grid[self.symbols][:, self.carriers]
        # Separable interpolation matrices, wf: [F, P] and wt: [T, D], real.
        self.wf = torch.as_tensor(interpolation_weights(
            self.carriers.cpu(), grid.shape[1], frequency), device=sim.device, dtype=grid.real.dtype)
        self.wt = torch.as_tensor(interpolation_weights(
            self.symbols.cpu(), grid.shape[0], time), device=sim.device, dtype=grid.real.dtype)

    def __call__(self, y, no):
        # Raw LS on every pilot RE, one sample per RE (no OCC/CDM despreading):
        # ls[d, k] = y[d, k] / p[d, k]; ls: [B, 1, RX, D, P].
        y = strip_guard_subcarriers(y, self.guards)
        ls = y[..., self.symbols, :][..., self.carriers] / self.pilots
        # Separable interpolation, frequency then time in one contraction:
        # h[t, f] = Σ_d Σ_k wt[t, d] · ls[d, k] · wf[f, k]; h: [B, 1, RX, T, F].
        h = torch.einsum("td,...dk,fk->...tf", self.wt.to(ls.dtype), ls, self.wf.to(ls.dtype))
        # Noise propagation: Var(ls[d, k]) = N0 / |p[d, k]|², independent over
        # REs, so var[t, f] = Σ_d Σ_k wt[t, d]² · Var(ls[d, k]) · wf[f, k]².
        # variance: [T, F] real, identical for every slot and antenna.
        v = torch.as_tensor(no, dtype=y.real.dtype, device=y.device) / self.pilots.abs().square()
        variance = torch.einsum("td,dk,fk->tf", self.wt.square(), v, self.wf.square())
        # [B, receiver, antenna, UE, layer, symbol, effective carrier]
        return h.unsqueeze(3).unsqueeze(4), variance[None, None, None, None, None]


def wilson_interval(errors: int, total: int) -> tuple[float, float]:
    """95% binomial Wilson interval (one transport block per independent slot).

    With p = errors/n and z = Φ⁻¹(0.975) ≈ 1.96 (Wilson 1927):

        centre = (p + z²/(2n)) / (1 + z²/n)
        radius = z · √(p(1−p)/n + z²/(4n²)) / (1 + z²/n)

    returned as [centre − radius, centre + radius] clipped to [0, 1]. Unlike the
    normal (Wald) interval it stays informative at 0 errors, where the upper
    bound is z²/(n + z²).
    """
    if total < 1 or not 0 <= errors <= total:
        raise ValueError("invalid binomial counts")
    z = 1.959963984540054
    p = errors / total
    centre = (p + z*z / (2*total)) / (1 + z*z / total)
    radius = z * np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1 + z*z/total)
    return max(0., centre-radius), min(1., centre+radius)


def region_masks(sim):
    """Data RE only; distinguish time edges from the pilot-bracketed region.

    Returns boolean [T, F] masks: ``data`` (every RE not reserved by the pilot
    pattern; reserved REs are the DMRS and the empty REs of the other CDM
    group without data), ``interior``
    (data REs with first DMRS symbol <= t <= last DMRS symbol, where time
    interpolation is possible) and ``edges`` (data REs before the first or
    after the last DMRS symbol, where an estimator holds or extrapolates).
    """
    reserved = sim.transmitter.pilot_pattern.mask[0, 0].cpu().numpy().astype(bool)
    data = ~reserved
    t = np.arange(data.shape[0])[:, None]
    first, last = sim.rx.dmrs_syms[0], sim.rx.dmrs_syms[-1]
    return {"data": data, "interior": data & (t >= first) & (t <= last),
            "edges": data & ((t < first) | (t > last))}


def to_numpy(tensor):
    return tensor.detach().cpu().numpy()


def make_config(args, position, speed, delay):
    """SimConfig of one lab case: 1 UE, 1 layer, no interference, perfect-CSI baseline.

    The FFT size is the smallest power of two that holds the 12 · num_prb used
    subcarriers; the rest are guard bins.
    """
    return SimConfig(
        num_ue=1, num_layers=1, num_ue_ant=1, num_rx_ant=args.rx_ant,
        num_prb=args.prb, fft_size=2 ** int(np.ceil(np.log2(args.prb * 12))),
        channel=args.channel, speed_kmh=speed, delay_spread_ns=delay,
        mapping_type=args.mapping, dmrs_length=args.length,
        dmrs_additional_position=position, num_cdm_groups_without_data=args.cdm_groups,
        receivers=("lmmse",), channel_estimators=("perfect",), num_interferers=0,
        modulation=args.modulation, seed=args.seed,
        batch_size=args.batch_size, snr_db=args.snr, iot_db=[0.0],
    )


def run_case(sim, args, case_id, outdir):
    """SNR sweep of one DMRS layout / speed / delay-spread case.

    Every estimator ("frequency/time" method pair, plus ``perfect`` = true
    channel) decodes the same slots, so differences between methods are paired
    within a case. Writes one NPZ snapshot per SNR point to ``outdir``.

    Returns:
        ``(meta, rows, views)``: case metadata for ``results.json``, one metrics
        row per (SNR, method) for ``metrics.csv``, one browser view per SNR.
    """
    cfg = sim.cfg
    estimators = {f"{f}/{t}": PilotEstimator(sim, f, t)
                  for f, t in itertools.product(args.frequency, args.time)}
    names = [*estimators, "perfect"]
    masks = region_masks(sim)
    # grid_type [T, F]: 2 = nonzero DMRS, 1 = reserved without pilot (other
    # CDM group), 0 = data; used by the report's resource-grid map.
    pilot = to_numpy(sim.rx.pilot_grid[0, 0])
    reserved = to_numpy(sim.transmitter.pilot_pattern.mask[0, 0]).astype(bool)
    grid_type = np.where(abs(pilot) > 0, 2, np.where(reserved, 1, 0))
    # Slot duration includes the CPs (Sionna's OFDM symbol duration does).
    meta = {
        "case": case_id, "config": asdict(cfg), "device": str(sim.device),
        "dmrs_symbols": sim.rx.dmrs_syms, "pilot_re": int((abs(pilot) > 0).sum()),
        "reserved_re": int(reserved.sum()), "data_re": int(masks["data"].sum()),
        "reserved_fraction": float(reserved.mean()),
        "tb_bits": int(sim.transmitter._tb_size),
        "slot_duration_s": float(sim.transmitter.resource_grid.ofdm_symbol_duration) * cfg.num_ofdm_symbols,
    }
    rows, views = [], []
    for snr_index, snr in enumerate(args.snr):
        # Separate deterministic seed per point; every estimator sees the same slot.
        # Changing a pilot layout changes RNG consumption: layouts are not paired.
        import sionna.phy
        point_seed = args.seed + snr_index
        sionna.phy.config.seed = point_seed
        torch.manual_seed(point_seed)
        np.random.seed(point_seed)
        # sums[name][region] = [Σ|h_hat − h|², Σ|h|²] accumulated in float64 over
        # all slots and RX antennas; NMSE = ratio of the two totals (not a mean
        # of per-slot ratios).
        stats = {name: ErrorStats() for name in names}
        sums = {name: {region: [0., 0.] for region in masks} for name in names}
        snapshot = None
        for offset in range(0, args.slots, args.batch_size):
            count = min(args.batch_size, args.slots - offset)
            with torch.no_grad():
                # One batch through TX, CDL channel and AWGN at IoT 0.
                # y: [B, 1, RX, T, Nfft]; truth: [B, 1, RX, 1, 1, T, F]
                slot = sim.generate_slot(count, snr, 0.)
                truth = sim.true_channel(slot["h"])
                bits = to_numpy(slot["b"])
                estimates = {name: estimator(slot["y"], slot["no"])
                             for name, estimator in estimators.items()}
                estimates["perfect"] = (truth, torch.zeros((), device=sim.device))
                # Same LMMSE detector and LDPC decoder for every estimate.
                for name, (h, variance) in estimates.items():
                    decoded = sim.rx.decode(slot["y"], h, variance, slot["no"], "lmmse")
                    stats[name].update(bits, to_numpy(decoded))
                    error = to_numpy((h-truth).abs().square())
                    power = to_numpy(truth.abs().square())
                    for region, mask in masks.items():
                        sums[name][region][0] += float(error[..., mask].sum(dtype=np.float64))
                        sums[name][region][1] += float(power[..., mask].sum(dtype=np.float64))
                # Snapshot of the first slot of the point, every RX antenna:
                # truth / received / estimate_<i>: [RX, T, F], pilots and
                # grid_type: [T, F], frequency_weights_<i>: [F, P],
                # time_weights_<i>: [T, D]; <i> indexes ``names``.
                if snapshot is None:
                    snapshot = {"truth": to_numpy(truth[0, 0, :, 0, 0]),
                                "received": to_numpy(strip_guard_subcarriers(slot["y"], cfg.guard_carriers)[0, 0]),
                                "pilots": pilot, "grid_type": grid_type,
                                **{f"estimate_{i}": to_numpy(estimates[name][0][0, 0, :, 0, 0])
                                   for i, name in enumerate(names)}}
                    for i, estimator in enumerate(estimators.values()):
                        snapshot[f"frequency_weights_{i}"] = to_numpy(estimator.wf)
                        snapshot[f"time_weights_{i}"] = to_numpy(estimator.wt)
        trace = f"{case_id}_snr{snr_index}.npz"
        np.savez_compressed(outdir / trace, **snapshot, methods=np.array(names))
        # Browser view is one antenna of the first slot; NPZ preserves all antennas.
        def pack(z):
            return {"real": z.real.tolist(), "imag": z.imag.tolist()}
        views.append({"label": f"{case_id} | SNR {snr:g} dB", "case": case_id,
                      "snr_db": snr, "trace": trace, "grid": grid_type.tolist(),
                      "truth": pack(snapshot["truth"][0]),
                      "estimates": {name: pack(snapshot[f"estimate_{i}"][0])
                                    for i, name in enumerate(names)}})
        # Metrics row per method. Goodput = TB_bits · (1 − BLER) per slot and
        # divided by the slot duration for Mbit/s (no HARQ, single attempt).
        for name in names:
            st = stats[name]
            lo, hi = wilson_interval(st.block_errors, st.num_blocks)
            row = {"case": case_id, "snr_db": snr, "point_seed": point_seed,
                   "method": name, "speed_kmh": cfg.speed_kmh,
                   "delay_spread_ns": cfg.delay_spread_ns,
                   "additional_position": cfg.dmrs_additional_position,
                   "dmrs_symbols": ",".join(map(str, sim.rx.dmrs_syms)),
                   "reserved_fraction": meta["reserved_fraction"], "tb_bits": meta["tb_bits"],
                   **st.as_dict(), "bler_ci_low": lo, "bler_ci_high": hi,
                   "goodput_bits_per_slot": meta["tb_bits"] * (1-st.bler),
                   "goodput_mbps": meta["tb_bits"] * (1-st.bler) / meta["slot_duration_s"] / 1e6}
            for region, (error, power) in sums[name].items():
                row[f"nmse_{region}"] = error / power if power > 0 else None
            rows.append(row)
        print(f"{case_id}: SNR={snr:g}, slots={args.slots}, DMRS={sim.rx.dmrs_syms}", flush=True)
    return meta, rows, views


def build_parser():
    p = argparse.ArgumentParser(description=_DESCRIPTION)
    p.add_argument("--out", type=Path, default=Path("results/dmrs_lab"))
    p.add_argument("--quick", action="store_true", help="small smoke experiment (not a reliable BLER estimate)")
    p.add_argument("--positions", nargs="+", type=int, choices=range(4), default=None)
    p.add_argument("--length", type=int, choices=(1, 2), default=1)
    p.add_argument("--mapping", choices=("A", "B"), default="A")
    p.add_argument("--cdm-groups", type=int, choices=(1, 2), default=1)
    p.add_argument("--frequency", nargs="+", choices=METHODS, default=["linear_hold"])
    p.add_argument("--time", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--speeds", nargs="+", type=float, default=None, help="km/h")
    p.add_argument("--delays", nargs="+", type=float, default=[300.], help="RMS delay spread in ns")
    p.add_argument("--snr", nargs="+", type=float, default=None, help="per-RE SNR in dB, not Eb/N0")
    p.add_argument("--channel", choices=("cdl-b", "cdl-c", "cdl-d"), default="cdl-c")
    p.add_argument("--modulation", choices=("qpsk", "qam16", "qam64"), default="qpsk")
    p.add_argument("--prb", type=int, default=8)
    p.add_argument("--rx-ant", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=4)
    p.add_argument("--slots", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--threads", type=int, default=4, help="Torch CPU threads; small grids benefit from a small pool")
    p.add_argument("--seed", type=int, default=42)
    return p


def validate_args(args):
    """Fill the quick/full defaults and reject invalid or duplicate sweep values."""
    args.positions = args.positions if args.positions is not None else ([0, 1] if args.length == 2 else [0, 3])
    args.speeds = args.speeds if args.speeds is not None else ([120.] if args.quick else [3., 120.])
    args.snr = args.snr if args.snr is not None else ([0., 15.] if args.quick else [0., 10., 20.])
    args.slots = args.slots if args.slots is not None else (2 if args.quick else 32)
    if args.length == 2 and max(args.positions) > 1:
        raise ValueError("double-symbol DMRS supports additional positions 0 and 1 only")
    for field in ("slots", "batch_size", "prb", "rx_ant", "threads"):
        if getattr(args, field) < 1:
            raise ValueError(f"{field} must be positive")
    if args.prb > 275:
        raise ValueError("prb must not exceed 275")
    if args.seed < 0 or args.seed + len(args.snr) >= 2**32:
        raise ValueError("seed and point seeds must fit in an unsigned 32-bit integer")
    for field in ("snr", "speeds", "delays"):
        values = np.asarray(getattr(args, field))
        if not np.isfinite(values).all() or (field != "snr" and np.any(values < 0)):
            raise ValueError(f"{field} must contain finite values (nonnegative for speed/delay)")
    for field in ("positions", "speeds", "delays", "snr", "frequency", "time"):
        if len(set(getattr(args, field))) != len(getattr(args, field)):
            raise ValueError(f"duplicate {field} values")
    return args


def main(argv=None):
    p = build_parser()
    try:
        args = validate_args(p.parse_args(argv))
        configs = [make_config(args, *case) for case in itertools.product(args.positions, args.speeds, args.delays)]
        # Validate all layouts before creating output or starting a campaign.
        for cfg in configs:
            for pc in build_pusch_configs(cfg):
                pc.check_config()
        if args.out.exists():
            raise ValueError(f"output already exists: {args.out}; choose a fresh directory")
    except (ValueError, AssertionError) as exc:
        p.error(str(exc))
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True)
    # results.json is rewritten after every case with status "running", so an
    # interrupted campaign leaves a valid partial manifest.
    manifest = {"schema_version": 1, "status": "running",
                "versions": {name: version(name) for name in ("sionna", "torch", "numpy")},
                "arguments": {k: v for k, v in vars(args).items() if k != "out"},
                "cases": [], "rows": []}
    result_path = args.out / "results.json"
    result_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    views = []
    for i, cfg in enumerate(configs):
        meta, rows, case_views = run_case(NRUplinkSimulator(cfg), args, f"case{i:03d}", args.out)
        manifest["cases"].append(meta)
        manifest["rows"].extend(rows)
        views.extend(case_views)
        result_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest["rows"][0]))
        writer.writeheader()
        writer.writerows(manifest["rows"])
    from .dmrs_lab_report import write_report
    write_report(args.out, manifest, views)
    manifest["status"] = "complete"
    result_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Open {args.out / 'index.html'} in a browser. Raw arrays: *.npz; metrics: metrics.csv")


if __name__ == "__main__":
    main()
