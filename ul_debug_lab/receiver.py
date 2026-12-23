"""Expose existing Sionna/PuschRx stages without replacing their algorithms.

Private Sionna stage methods are isolated here and covered by equivalence tests.
Weight matrices are diagnostic reconstructions, not a second detection path.

Axis names:
    B   independent attempts
    BS  base station, always 1
    RX  receive antennas
    UE  scheduled users
    L   layers per UE
    K   streams, UE-major, K = UE * L
    T   OFDM symbols
    F   allocated subcarriers
    Qm  bits per QAM symbol
"""

from dataclasses import dataclass, field

import torch

from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.interference import irc_interference_covariance
from nr_ul_sim.receivers import build_receivers


@dataclass
class ReceiverTrace:
    """All grids retain B, BS, T, F axes; K flattens UE then layer."""

    channel: torch.Tensor  # [B, 1, RX, UE, L, T, F] effective channel used by the detector
    error_variance: torch.Tensor  # same layout as channel, or a scalar for perfect CSI
    detector_y: torch.Tensor  # [B, 1, T, F, RX] received grid in detector order
    detector_h: torch.Tensor  # [B, 1, T, F, RX, K] channel in detector order
    covariance: torch.Tensor  # [B, 1, T, F, RX, RX] noise plus CE / interference
    weights: torch.Tensor  # [B, 1, T, F, K, RX] diagnostic equalizer, gain-normalized
    symbols: torch.Tensor  # [B, 1, T, F, K] equalized symbols, pilots included
    symbol_variance: torch.Tensor  # same layout as symbols
    llr_grid: torch.Tensor  # [B, 1, T, F, K, Qm] max-log LLRs; positive => bit one
    llr_layers: torch.Tensor  # [B, UE, L, data_RE * Qm] LLRs on data REs only
    llr_tb: torch.Tensor  # [B, UE, coded_bit] after layer demapping
    decoded: torch.Tensor  # [B, UE, TB_bit] LDPC output
    crc_ok: torch.Tensor  # [B, UE] decoder CRC verdict
    metrics: dict = field(default_factory=dict)


@dataclass
class SlotTrace:
    """Named variables for the IDE; arrays are also exported to NPZ."""

    useful_iq: torch.Tensor  # [B, RX, T, Nfft] samples after CP removal
    fft_grid: torch.Tensor  # [B, 1, RX, T, Nfft] unitary FFT, fftshift order
    pilot_grid: torch.Tensor  # [UE, L, T, F] known DMRS, zeros elsewhere
    reserved_mask: torch.Tensor  # [UE, L, T, F] reserved REs, including zero pilots
    pilot_indices: torch.Tensor  # [UE, L, N_reserved] flattened T * F indices
    pilot_observations: torch.Tensor  # [B, 1, RX, UE, L, N_reserved] raw Y at pilots
    ls_pilots: torch.Tensor  # CDM-despread LS, same axes as observations
    ls_grid: torch.Tensor  # [B, 1, RX, UE, L, T, F] linearly interpolated LS
    comparisons: dict[str, ReceiverTrace]


def diagnostic_weights(h, s, receiver):
    """Return W such that x_hat = W y, without interpolating receiver coefficients.

    h: [..., RX, K] channel at one resource element, already in detector order.
    s: [..., RX, RX] covariance at the same resource element.
    W: [..., K, RX].
    """
    from sionna.phy.mimo import lmmse_matrix

    if receiver in ("lmmse", "irc_real"):
        # Unnormalized LMMSE matrix, then divide by the diagonal effective gain.
        raw = lmmse_matrix(h, s)  # [..., K, RX]
        gain = torch.diagonal(raw @ h, dim1=-2, dim2=-1)  # [..., K]
        return raw / gain[..., :, None]

    if receiver == "zf":
        # Pseudoinverse of H; no noise covariance enters this diagnostic.
        return torch.linalg.pinv(h)  # [..., K, RX]

    if receiver == "mr":
        # Matched filter: conjugate transpose of H, normalized per stream.
        energy = h.abs().square().sum(-2)  # [..., K]
        return h.mH / energy[..., :, None]

    raise ValueError(f"Unsupported debug receiver: {receiver}")


def block_metrics(decoded, crc_ok, payload, unselected, channel, truth):
    """CRC is observable; BLER needs unselected attempts and reference TBs.

    decoded: [B, UE, TB_bit]
    crc_ok:  [B, UE]
    payload: [B, UE, TB_bit] or None
    channel / truth: [B, 1, RX, UE, L, T, F] or truth is None
    """
    result = dict(
        crc_attempts=crc_ok.numel(),
        crc_failures=int((~crc_ok.bool()).sum()),
        tb_attempts=0,
        tb_errors=None,
        bler=None,
        nmse_linear=None,
        nmse_db=None,
        channel_error_energy=None,
        channel_energy=None,
    )

    if payload is not None and unselected:
        if payload.shape != decoded.shape:
            raise ValueError("Reference TB shape does not match the decoder")

        # A transport block fails if any payload bit differs.
        errors = (decoded != payload).any(-1)  # [B, UE]
        result.update(
            tb_attempts=errors.numel(),
            tb_errors=int(errors.sum()),
            bler=float(errors.float().mean()),
        )

    if truth is not None:
        if truth.shape != channel.shape:
            raise ValueError("Reference H shape does not match the CE output")

        energy = float(truth.abs().square().sum())
        error = float((channel - truth).abs().square().sum())
        if energy <= 0:
            raise ValueError("Reference channel energy must be positive")

        nmse = error / energy
        import math

        result.update(
            nmse_linear=nmse,
            nmse_db=10 * math.log10(max(nmse, 1e-30)),
            channel_error_energy=error,
            channel_energy=energy,
        )

    return result


def run_receiver(rx, y, no, h, err, name):
    """Break here for covariance -> equalizer -> QAM LLR -> layers -> LDPC/CRC.

    y:   [B, 1, RX, T, Nfft] received FFT grid
    h:   [B, 1, RX, UE, L, T, F] channel estimate on used subcarriers
    err: error variance, same layout as h, or a scalar
    no:  scalar noise variance
    """
    detector = rx.detectors[name]

    # Sionna rearranges the grids into detector order and builds S = N0 I + CE error.
    y_mimo, h_mimo, covariance = detector._preprocess_inputs(y, h, err, no)
    # y_mimo:      [B, 1, T, F, RX]
    # h_mimo:      [B, 1, T, F, RX, K]
    # covariance:  [B, 1, T, F, RX, RX]

    # The existing IRC adds residual covariance inside its equalizer. Preserve
    # that path and expose the same complete covariance for weight inspection.
    full_covariance = covariance
    if name == "irc_real" and torch.is_tensor(rx.irc_eq.r_int):
        r = rx.irc_eq.r_int  # [B, RX, RX] or [B, F, RX, RX]
        r = r.reshape(r.shape[0], *([1] * (covariance.ndim - r.ndim)), *r.shape[1:])
        full_covariance = covariance + r

    # Linear equalization: symbols and post-equalization variance.
    mimo = detector._detector
    symbols, variance = mimo._equalizer(
        y_mimo, h_mimo, covariance, precision=mimo.precision
    )
    # symbols / variance: [B, 1, T, F, K]

    weights = diagnostic_weights(h_mimo, full_covariance, name)  # [B, 1, T, F, K, RX]

    # Same max-log demapper and exact extraction order as LinearDetector.call.
    llr_flat = mimo._demapper(symbols, variance)  # [B, 1, T, F, K * Qm]
    qm = mimo._constellation.num_bits_per_symbol
    llr_grid = llr_flat.reshape(*llr_flat.shape[:-1], h_mimo.shape[-1], qm)
    # llr_grid: [B, 1, T, F, K, Qm]

    llr_layers = detector._extract_datasymbols(llr_grid)  # [B, UE, L, data_RE * Qm]
    llr_tb = rx.layer_demapper(llr_layers)  # [B, UE, coded_bit]
    decoded, crc_ok = rx.tb_decoder(llr_tb)  # [B, UE, TB_bit], [B, UE]

    return ReceiverTrace(
        h,
        err,
        y_mimo,
        h_mimo,
        full_covariance,
        weights,
        symbols,
        variance,
        llr_grid,
        llr_layers,
        llr_tb,
        decoded,
        crc_ok,
    )


def process(tx, cfg, capture, useful, y):
    """Every estimator/receiver sees the same y, noise, DMRS, and reference TB.

    useful: [B, RX, T, Nfft]
    y:      [B, 1, RX, T, Nfft]
    """
    from sionna.phy.nr import PUSCHLSChannelEstimator

    rx = build_receivers(tx, cfg)
    no = torch.as_tensor(capture.noise_var, device=y.device, dtype=y.real.dtype)

    # Reference LS path used only for inspection; estimators below call rx.estimate.
    ls = PUSCHLSChannelEstimator(*estimator_args(tx), interpolation_type="lin")
    observations = ls._extract_pilots(y)  # [B, 1, RX, UE, L, N_reserved]
    ls_pilots, pilot_variance = ls.estimate_at_pilot_locations(observations, no)
    ls_grid, _ = ls._interpol(ls_pilots, pilot_variance)  # [B, 1, RX, UE, L, T, F]

    # Flattened pilot locations, one row per UE/layer.
    indices = torch.stack(
        [
            torch.stack([torch.where(mask.flatten())[0] for mask in ue])
            for ue in tx.pilot_pattern.mask
        ]
    )  # [UE, L, N_reserved]

    comparisons = {}
    for estimator_name in cfg.channel_estimators:
        if estimator_name == "perfect":
            if capture.truth is None:
                raise ValueError("Perfect CSI requires a known reference channel")
            h, err = capture.truth, torch.zeros((), device=y.device)
        else:
            h, err = rx.estimate(y, no, estimator_name)
        # h: [B, 1, RX, UE, L, T, F]

        if h.shape != ls_grid.shape or not torch.isfinite(h).all():
            raise ValueError(f"Invalid channel shape or values from {estimator_name}")

        for receiver_name in cfg.receivers:
            if receiver_name == "irc_real":
                # Covariance uses its own soft-window CSI, not the detector estimate.
                covariance_h = rx.real_cov_estimator(y, no)[0]
                r = irc_interference_covariance(
                    None,
                    y,
                    no,
                    0.0,
                    method="incm_oas",
                    h_hat=covariance_h,
                    pilot_grid=rx.pilot_grid,
                    dmrs_syms=rx.dmrs_syms,
                    guard_carriers=cfg.guard_carriers,
                    band_sc=cfg.incm_band_sc,
                )
                rx.irc_eq.set_covariance(r)
            else:
                rx.irc_eq.set_covariance(0.0)

            trace = run_receiver(rx, y, no, h, err, receiver_name)
            trace.metrics = block_metrics(
                trace.decoded,
                trace.crc_ok,
                capture.payload,
                capture.unselected,
                h,
                capture.truth,
            )
            comparisons[f"{estimator_name}__{receiver_name}"] = trace

    return SlotTrace(
        useful,
        y,
        rx.pilot_grid,
        tx.pilot_pattern.mask,
        indices,
        observations,
        ls_pilots,
        ls_grid,
        comparisons,
    )
