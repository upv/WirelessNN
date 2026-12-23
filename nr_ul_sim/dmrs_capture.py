"""Python-first DMRS lab: capture arrays, estimate, decode, inspect and replay.

Public arrays use [slot, RX antenna, OFDM symbol, used subcarrier]. A reference
pilot grid [symbol, subcarrier] describes one isolated TX port. Nothing here
infers a real recording's allocation, DMRS sequence, timing or MCS.

In the notation of the rest of the package these are ``[B, RX, T, F]`` and
``[T, F]``. The workflow (``notebooks/01_dmrs_simulation.ipynb``,
``02_dmrs_iq_recording.ipynb``):

1. :func:`capture_simulation` runs one batch through the simulator
   (TX -> CDL channel -> AWGN) and keeps every intermediate array, or a real
   grid is built from :mod:`nr_ul_sim.iq_recording`;
2. :meth:`Capture.save` / :meth:`Capture.load` store it as one pickle-free NPZ;
3. :func:`estimate_grid` computes pilot LS and separable interpolation in
   NumPy (same weights and formulas as :class:`nr_ul_sim.dmrs_lab.PilotEstimator`);
   the user may modify the returned :class:`Estimate`;
4. :func:`evaluate_simulation` replays the captured Y through the simulator's
   LMMSE detector, demapper and LDPC decoder for every estimate; no new
   bits, channel or noise are drawn, so estimates are compared on identical data;
5. :func:`held_out_pilot_error` scores an estimator without ground truth by
   predicting a withheld DMRS symbol (useful for real recordings).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch

from .dmrs_lab import interpolation_weights, to_numpy, wilson_interval
from .interference import serving_plus_interference
from .metrics import ErrorStats
from .pusch import strip_guard_subcarriers


@dataclass
class Capture:
    """Named numeric arrays plus JSON metadata (``schema`` = ``dmrs-capture-v1``).

    Arrays of a simulated capture, see :func:`capture_simulation`:
    ``received`` / ``clean_received`` / ``noise`` / ``truth`` [B, RX, T, F]
    complex, ``transmitted`` [B, T, F] complex, ``bits`` [B, 1, Nb] (TB bits),
    ``pilots`` [T, F] complex and ``data_mask`` [T, F] bool.
    """

    arrays: dict[str, np.ndarray]
    metadata: dict

    def save(self, path):
        """One portable, pickle-free NPZ; refuses to overwrite an existing capture."""
        path = Path(path)
        if "metadata" in self.arrays or any(np.asarray(a).dtype.hasobject for a in self.arrays.values()):
            raise ValueError("capture arrays must be numeric and cannot use the key 'metadata'")
        metadata = np.array(json.dumps(self.metadata, allow_nan=False))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez_compressed(f, metadata=metadata, **self.arrays)

    @classmethod
    def load(cls, path):
        """Load a capture written by :meth:`save`; rejects other schemas."""
        with np.load(path, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata"].item()))
            if metadata.get("schema") != "dmrs-capture-v1":
                raise ValueError("unsupported capture schema")
            return cls({k: z[k] for k in z.files if k != "metadata"}, metadata)


@dataclass
class Estimate:
    """Result of :func:`estimate_grid`.

    ``h`` [B, RX, T, F] complex channel estimate; ``variance`` [T, F] its
    thermal-noise error variance; ``ls`` [B, RX, D, P] raw LS samples;
    ``time_weights`` [T, D] and ``frequency_weights`` [F, P] interpolation
    matrices; ``symbols`` [D] and ``carriers`` [P] pilot coordinates.
    """

    h: np.ndarray
    variance: np.ndarray
    ls: np.ndarray
    time_weights: np.ndarray
    frequency_weights: np.ndarray
    symbols: np.ndarray
    carriers: np.ndarray


def estimate_grid(received, pilots, *, frequency="linear_hold", time="linear_hold", noise_variance=0.):
    """Independent pilot LS and separable interpolation, without CDM averaging.

    received: complex [slot, rx, symbol, carrier]; pilots: complex [symbol, carrier].
    noise_variance is scalar thermal noise power in the same units as received.

    With d/k indexing DMRS symbols/pilot subcarriers:
    ls[d, k] = y[d, k] / p[d, k],
    h[t, f] = Σ_d Σ_k Wt[t, d] · ls[d, k] · Wf[f, k],
    var[t, f] = Σ_d Σ_k Wt[t, d]² · (N0 / |p[d, k]|²) · Wf[f, k]²,
    with Wt, Wf from :func:`nr_ul_sim.dmrs_lab.interpolation_weights`.
    """
    y, p = np.asarray(received), np.asarray(pilots)
    if (y.ndim != 4 or p.ndim != 2 or y.shape[-2:] != p.shape
            or not np.iscomplexobj(y) or not np.iscomplexobj(p)
            or not all(y.shape) or not np.isfinite(y).all() or not np.isfinite(p).all()):
        raise ValueError("finite complex received [slot,rx,symbol,carrier] and matching pilots required")
    if not np.isscalar(noise_variance) or not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("noise_variance must be a nonnegative finite scalar")
    # Pilot comb: DMRS symbols [D] and pilot subcarriers [P], which must be the
    # same on every DMRS symbol so that the interpolation is separable.
    active = abs(p) > 0
    symbols = np.flatnonzero(active.any(axis=1))
    if len(symbols) == 0:
        raise ValueError("no nonzero reference pilots")
    carriers = np.flatnonzero(active[symbols[0]])
    if not np.all(active[symbols] == active[symbols[0]]):
        raise ValueError("the same pilot comb is required on each DMRS symbol")
    # reference: [D, P]; ls: [B, RX, D, P]; h: [B, RX, T, F]; variance: [T, F]
    reference = p[np.ix_(symbols, carriers)]
    ls = y[..., symbols, :][..., carriers] / reference
    wf = interpolation_weights(carriers, p.shape[1], frequency)
    wt = interpolation_weights(symbols, p.shape[0], time)
    h = np.einsum("td,...dk,fk->...tf", wt, ls, wf, optimize=True)
    variance = np.einsum("td,dk,fk->tf", wt**2, noise_variance/abs(reference)**2, wf**2, optimize=True)
    return Estimate(h.astype(y.dtype), variance, ls, wt, wf, symbols, carriers)


def capture_simulation(sim, *, snr_db=10., slots=4):
    """Capture one batch, including TX, clean RX, noise, channel and payload bits.

    Uses the simulator's current RNG state. Construct a new simulator with the
    same SimConfig to repeat the capture. Retains every slot and every RX antenna.
    """
    cfg = sim.cfg
    if cfg.num_ue != 1 or cfg.num_layers != 1 or cfg.resolved_ue_ant != 1:
        raise ValueError("capture lab requires one UE, layer and TX antenna")
    if cfg.channel not in ("cdl-b", "cdl-c", "cdl-d") or cfg.num_interferers != 0:
        raise ValueError("capture lab requires a CDL channel and num_interferers=0")
    if slots < 1 or not isinstance(slots, int) or not np.isfinite(snr_db) or not -100 <= snr_db <= 100:
        raise ValueError("positive integer slots and finite SNR in [-100,100] required")
    # N0 = 10^(-SNR_dB/10) per RX antenna and RE (unit average channel energy).
    # Same stage order as NRUplinkSimulator.generate_slot for a CDL channel:
    # x: [B, 1, 1, T, Nfft], h: [B, 1, RX, 1, 1, T, Nfft],
    # clean / received: [B, 1, RX, T, Nfft]; received = clean + CN(0, N0) noise.
    # ``noise`` is stored as received − clean (exact up to float32 rounding).
    no = 10. ** (-snr_db/10.)
    with torch.no_grad():
        x, bits = sim.transmit(slots)
        h = sim.gen_serving(slots)
        clean = sim.apply_channel(x, h)
        received = serving_plus_interference(clean, None, no, 0., 0)
        # Keep the used subcarriers and drop the receiver axis (and the UE /
        # TX-antenna axes for x); truth is the effective channel of the receiver.
        used = lambda a: to_numpy(strip_guard_subcarriers(a, cfg.guard_carriers))
        arrays = {
            "received": used(received)[:, 0], "clean_received": used(clean)[:, 0],
            "noise": used(received-clean)[:, 0], "transmitted": used(x)[:, 0, 0],
            "truth": to_numpy(sim.true_channel(h))[:, 0, :, 0, 0],
            "bits": to_numpy(bits), "pilots": to_numpy(sim.rx.pilot_grid[0, 0]),
            "data_mask": ~to_numpy(sim.transmitter.pilot_pattern.mask[0, 0]).astype(bool),
        }
    return Capture(arrays, {"schema": "dmrs-capture-v1", "source": "simulation",
                           "config": asdict(cfg), "snr_db": float(snr_db), "noise_variance": no,
                           "versions": {n: version(n) for n in ("numpy", "torch", "sionna")}})


def evaluate_simulation(sim, capture, estimates):
    """Decode named Estimate objects (including user-modified ones) on captured Y.

    Returns ordinary dictionaries: metrics, demapper LLRs, decoded bits and CRC.
    Reuses the same received data; no new channel, bits or noise are generated.

    Metrics per estimate: BER/BLER from ErrorStats with the 95 % Wilson BLER
    interval, data-RE NMSE = Σ_data |h_hat − h|² / Σ_data |h|² (over all slots
    and antennas) and goodput = TB_bits · (1 − BLER) per slot.
    """
    a = capture.arrays
    if capture.metadata.get("source") != "simulation":
        raise ValueError("real recordings need verified scheduling/decoder metadata; no simulated BER")
    if json.dumps(capture.metadata["config"], sort_keys=True) != json.dumps(asdict(sim.cfg), sort_keys=True):
        raise ValueError("simulator configuration differs from capture; recreate it from metadata")
    # Rebuild the simulator layout: y [B, 1, RX, T, Nfft] with zero guard bins.
    no = capture.metadata["noise_variance"]
    y = torch.as_tensor(a["received"], device=sim.device)[:, None]
    y = torch.nn.functional.pad(y, sim.cfg.guard_carriers)
    data = a["data_mask"]
    output = {"metrics": [], "llr": {}, "decoded": {}, "crc": {}}
    with torch.no_grad():
        for name, estimate in estimates.items():
            if estimate.h.shape != a["truth"].shape or not np.isfinite(estimate.h).all():
                raise ValueError("estimate must match captured channel shape and be finite")
            if estimate.variance.shape != data.shape or not np.isfinite(estimate.variance).all() or np.any(estimate.variance < 0):
                raise ValueError("variance must be finite, nonnegative and match the resource grid")
            # h: [B, 1, RX, 1, 1, T, F]; var: [1, 1, 1, 1, 1, T, F]. Same steps as
            # PuschRx.decode, unrolled to keep LLRs and CRC:
            # LMMSE + max-log demapping -> layer demapping -> LDPC + CRC.
            h = torch.as_tensor(estimate.h, device=sim.device, dtype=y.dtype)[:, None, :, None, None]
            var = torch.as_tensor(estimate.variance, device=sim.device, dtype=y.real.dtype)[None, None, None, None, None]
            llr = sim.rx.detectors["lmmse"](y, h, var, no)
            llr = sim.rx.layer_demapper(llr)
            decoded, crc = sim.rx.tb_decoder(llr)
            decoded = to_numpy(decoded)
            stats = ErrorStats()
            stats.update(a["bits"], decoded)
            error, power = abs(estimate.h-a["truth"])**2, abs(a["truth"])**2
            denominator = power[..., data].sum(dtype=np.float64)
            lo, hi = wilson_interval(stats.block_errors, stats.num_blocks)
            output["metrics"].append({"method": name, **stats.as_dict(),
                                      "bler_ci_low": lo, "bler_ci_high": hi,
                                      "nmse_data": float(error[..., data].sum(dtype=np.float64)/denominator) if denominator else None,
                                      "goodput_bits_per_slot": a["bits"].shape[-1]*(1-stats.bler)})
            output["llr"][name], output["decoded"][name], output["crc"][name] = to_numpy(llr), decoded, to_numpy(crc)
    return output


def held_out_pilot_error(received, pilots, symbol, *, frequency="linear_hold", time="linear_hold"):
    """Predict an entirely withheld DMRS symbol; return per-RX residual ratios.

    This is noisy held-out prediction error, NOT channel NMSE, BER or BLER.
    It is useful with real recordings lacking ground truth.

    The pilots of ``symbol`` are removed from the reference grid, the channel
    is re-estimated from the remaining DMRS symbols, and the withheld received
    pilots are predicted as y_pred[k] = h_hat[k] · p[k]. Per slot and RX:

        ratio = Σ_k |y[k] − y_pred[k]|² / Σ_k |y[k]|²

    The residual includes the noise on y, so even a perfect estimate scores
    about N0 / (E|h·p|² + N0), i.e. 1/(1 + SNR) for unit-power pilots and unit
    channel energy. Returns [B, RX], NaN where y is zero.
    """
    p = np.array(pilots, copy=True)
    if not isinstance(symbol, (int, np.integer)) or not 0 <= symbol < p.shape[0] or not np.any(p[symbol]):
        raise ValueError("choose an existing pilot symbol")
    keep = abs(p[symbol]) > 0
    reference = p[symbol, keep].copy()
    p[symbol] = 0
    estimate = estimate_grid(received, p, frequency=frequency, time=time)
    observed = np.asarray(received)[..., symbol, keep]
    predicted = estimate.h[..., symbol, keep] * reference
    denominator = np.sum(abs(observed)**2, axis=-1)
    return np.divide(np.sum(abs(observed-predicted)**2, axis=-1), denominator,
                     out=np.full(denominator.shape, np.nan), where=denominator > 0)


def plot_estimate(capture, estimate, *, slot=0, antenna=0, carrier=0, symbol=0):
    """Notebook figure: pilot layout, |Hhat|, time/frequency real-channel cuts.

    Shows one slot and RX antenna; the true channel is overlaid when the
    capture has one (simulation), and DMRS symbols are marked on the time cut.
    """
    import matplotlib.pyplot as plt
    a = capture.arrays
    h = estimate.h[slot, antenna]
    truth = a.get("truth")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].imshow(abs(a["pilots"]) > 0, aspect="auto", origin="lower")
    axes[0, 0].set(title="Nonzero DMRS reference", xlabel="Subcarrier", ylabel="OFDM symbol")
    im = axes[0, 1].imshow(abs(h), aspect="auto", origin="lower")
    fig.colorbar(im, ax=axes[0, 1], label="|Hhat|")
    axes[0, 1].set(title=f"Slot {slot}, RX {antenna}", xlabel="Subcarrier", ylabel="OFDM symbol")
    axes[1, 0].plot(h[:, carrier].real, label="estimate")
    axes[1, 1].plot(h[symbol].real, label="estimate")
    if truth is not None:
        axes[1, 0].plot(truth[slot, antenna, :, carrier].real, label="truth")
        axes[1, 1].plot(truth[slot, antenna, symbol].real, label="truth")
    for t in estimate.symbols:
        axes[1, 0].axvline(t, color="grey", alpha=.3)
    axes[1, 0].set(xlabel="OFDM symbol", ylabel="Re(H)", title=f"Carrier {carrier}")
    axes[1, 1].set(xlabel="Subcarrier", ylabel="Re(H)", title=f"Symbol {symbol}")
    for ax in axes[1]:
        ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    return fig
