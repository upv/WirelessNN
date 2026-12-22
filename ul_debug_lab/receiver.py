"""Expose existing Sionna/PuschRx stages without replacing their algorithms.

Private Sionna stage methods are isolated here and covered by equivalence tests.
Weight matrices are diagnostic reconstructions, not a second detection path.
"""

from dataclasses import dataclass, field

import torch

from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.interference import irc_interference_covariance
from nr_ul_sim.receivers import build_receivers


@dataclass
class ReceiverTrace:
    """All grids retain B,BS,T,F axes; K flattens UE then layer."""

    channel: torch.Tensor  # [B,1,RX,UE,L,T,F_used]
    error_variance: torch.Tensor
    detector_y: torch.Tensor  # [B,1,T,F,RX]
    detector_h: torch.Tensor  # [B,1,T,F,RX,K]
    covariance: torch.Tensor  # [B,1,T,F,RX,RX], including CE errors
    weights: torch.Tensor  # [B,1,T,F,K,RX], gain-normalized
    symbols: torch.Tensor  # [B,1,T,F,K], includes pilot locations
    symbol_variance: torch.Tensor
    llr_grid: torch.Tensor  # [B,1,T,F,K,Qm], positive => bit one
    llr_layers: torch.Tensor  # [B,UE,L,data_RE * Qm]
    llr_tb: torch.Tensor  # [B,UE,coded_bit], after layer demapping
    decoded: torch.Tensor  # [B,UE,TB_bit]
    crc_ok: torch.Tensor  # [B,UE], decoder CRC verdict
    metrics: dict = field(default_factory=dict)


@dataclass
class SlotTrace:
    """Named variables for the IDE; arrays are also exported to NPZ."""

    useful_iq: torch.Tensor
    fft_grid: torch.Tensor
    pilot_grid: torch.Tensor  # [UE,L,T,F_used], zeros include reserved REs
    reserved_mask: torch.Tensor  # [UE,L,T,F_used], distinct from active pilots
    pilot_indices: torch.Tensor  # [UE,L,N_reserved], flattened T*F index
    pilot_observations: torch.Tensor  # [B,1,RX,UE,L,N_reserved]
    ls_pilots: torch.Tensor  # CDM-despread LS, same axes as observations
    ls_grid: torch.Tensor  # linearly interpolated [B,1,RX,UE,L,T,F]
    comparisons: dict[str, ReceiverTrace]


def diagnostic_weights(h, s, receiver):
    """W such that x_hat = W y, without interpolating receiver coefficients."""
    from sionna.phy.mimo import lmmse_matrix

    if receiver in ("lmmse", "irc_real"):
        raw = lmmse_matrix(h, s)
        gain = torch.diagonal(raw @ h, dim1=-2, dim2=-1)
        return raw / gain[..., :, None]
    if receiver == "zf":
        return torch.linalg.pinv(h)
    if receiver == "mr":
        return h.mH / h.abs().square().sum(-2)[..., :, None]
    raise ValueError(f"Unsupported debug receiver: {receiver}")


def block_metrics(decoded, crc_ok, payload, unselected, channel, truth):
    """CRC is observable; BLER needs unselected attempts and reference TBs."""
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
        errors = (decoded != payload).any(-1)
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
    """Break here for covariance -> equalizer -> QAM LLR -> layers -> LDPC/CRC."""
    detector = rx.detectors[name]
    y_mimo, h_mimo, covariance = detector._preprocess_inputs(y, h, err, no)

    # The existing IRC adds residual covariance inside its equalizer. Preserve
    # that path and expose the same complete covariance for weight inspection.
    full_covariance = covariance
    if name == "irc_real" and torch.is_tensor(rx.irc_eq.r_int):
        r = rx.irc_eq.r_int
        r = r.reshape(r.shape[0], *([1] * (covariance.ndim - r.ndim)), *r.shape[1:])
        full_covariance = covariance + r
    mimo = detector._detector
    symbols, variance = mimo._equalizer(
        y_mimo, h_mimo, covariance, precision=mimo.precision
    )
    weights = diagnostic_weights(h_mimo, full_covariance, name)

    # Same max-log demapper and exact extraction order as LinearDetector.call.
    llr_flat = mimo._demapper(symbols, variance)
    qm = mimo._constellation.num_bits_per_symbol
    llr_grid = llr_flat.reshape(*llr_flat.shape[:-1], h_mimo.shape[-1], qm)
    llr_layers = detector._extract_datasymbols(llr_grid)
    llr_tb = rx.layer_demapper(llr_layers)
    decoded, crc_ok = rx.tb_decoder(llr_tb)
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
    """Every estimator/receiver sees the same y, noise, DMRS, and reference TB."""
    from sionna.phy.nr import PUSCHLSChannelEstimator

    rx = build_receivers(tx, cfg)
    no = torch.as_tensor(capture.noise_var, device=y.device, dtype=y.real.dtype)
    ls = PUSCHLSChannelEstimator(*estimator_args(tx), interpolation_type="lin")
    observations = ls._extract_pilots(y)
    ls_pilots, pilot_variance = ls.estimate_at_pilot_locations(observations, no)
    ls_grid, _ = ls._interpol(ls_pilots, pilot_variance)
    indices = torch.stack(
        [
            torch.stack([torch.where(mask.flatten())[0] for mask in ue])
            for ue in tx.pilot_pattern.mask
        ]
    )
    comparisons = {}
    for estimator_name in cfg.channel_estimators:
        if estimator_name == "perfect":
            if capture.truth is None:
                raise ValueError("Perfect CSI requires a known reference channel")
            h, err = capture.truth, torch.zeros((), device=y.device)
        else:
            h, err = rx.estimate(y, no, estimator_name)
        if h.shape != ls_grid.shape or not torch.isfinite(h).all():
            raise ValueError(f"Invalid channel shape or values from {estimator_name}")
        for receiver_name in cfg.receivers:
            if receiver_name == "irc_real":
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
