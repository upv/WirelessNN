"""Expose existing Sionna/PuschRx stages without replacing their algorithms.

Private Sionna stage methods are isolated here and covered by equivalence tests.
Weight matrices are diagnostic reconstructions, not a second detection path.

Receiver half of the IQ debugger. ``process`` takes the FFT grid y produced by
``waveform.demodulate`` and runs, for every configured (estimator, receiver)
pair on the same y, N0, DMRS and reference TBs:

    y -> DMRS extraction -> CDM-despread LS -> channel estimate h_hat
      -> covariance S -> linear equalizer (x̂, σ²) -> max-log LLRs
      -> layer demapping -> LDPC decode + CRC -> BLER / NMSE counts

``run_receiver`` breaks one LinearDetector call into these stages so that every
intermediate is a named variable (``ReceiverTrace``); ``block_metrics`` counts
TB errors and channel error energy. DMRS is type 1 (TS 38.211 clause 6.4.1.1)
with frequency OCC/CDM despreading; LDPC and CRC follow TS 38.212.

Axis names:
    B      independent attempts
    1      base station (Sionna num_rx), always 1
    RX     receive antennas
    UE     scheduled users
    L      layers per UE
    UE·L   detector streams, UE-major (stream = ue · L + layer); the plot labels
           in ``gallery`` call this axis K
    T      OFDM symbols
    Nfft   FFT bins including guards
    F      used (allocated) subcarriers
    Nres   reserved DMRS REs per UE/layer, flattened over T · F (both CDM
           groups, including the zero-power REs of the other group)
    Ndata  data REs per layer
    Qm     bits per QAM symbol
    Nb     transport-block payload bits per UE
    Ncb    coded bits per UE after layer demapping, Ncb = L · Ndata · Qm
"""

from dataclasses import dataclass, field

import torch

from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.interference import irc_interference_covariance
from nr_ul_sim.receivers import build_receivers


@dataclass
class ReceiverTrace:
    """All grids retain B, BS, T, F axes; the UE·L stream axis flattens UE then layer."""

    channel: torch.Tensor  # [B, 1, RX, UE, L, T, F] effective channel used by the detector
    error_variance: torch.Tensor  # same layout as channel, or a scalar for perfect CSI
    detector_y: torch.Tensor  # [B, 1, T, F, RX] received grid in detector order
    detector_h: torch.Tensor  # [B, 1, T, F, RX, UE·L] channel in detector order
    covariance: torch.Tensor  # [B, 1, T, F, RX, RX] S = N0 I + CE error (+ R_int for IRC)
    weights: torch.Tensor  # [B, 1, T, F, UE·L, RX] diagnostic equalizer, gain-normalized
    symbols: torch.Tensor  # [B, 1, T, F, UE·L] equalized symbols, pilots included
    symbol_variance: torch.Tensor  # same layout as symbols, post-equalization noise
    llr_grid: torch.Tensor  # [B, 1, T, F, UE·L, Qm] max-log LLRs; positive => bit one
    llr_layers: torch.Tensor  # [B, UE, L, Ndata · Qm] LLRs on data REs only
    llr_tb: torch.Tensor  # [B, UE, Ncb] after layer demapping
    decoded: torch.Tensor  # [B, UE, Nb] LDPC output
    crc_ok: torch.Tensor  # [B, UE] decoder CRC verdict
    metrics: dict = field(default_factory=dict)


@dataclass
class SlotTrace:
    """Named variables for the IDE; arrays are also exported to NPZ."""

    useful_iq: torch.Tensor  # [B, RX, T, Nfft] samples after CP removal
    fft_grid: torch.Tensor  # [B, 1, RX, T, Nfft] unitary FFT, fftshift order
    pilot_grid: torch.Tensor  # [UE, L, T, F] known DMRS, zeros elsewhere
    reserved_mask: torch.Tensor  # [UE, L, T, F] reserved REs, including zero pilots
    pilot_indices: torch.Tensor  # [UE, L, Nres] flattened T * F indices
    pilot_observations: torch.Tensor  # [B, 1, RX, UE, L, Nres] raw Y at pilots
    ls_pilots: torch.Tensor  # CDM-despread LS, same axes as observations
    ls_grid: torch.Tensor  # [B, 1, RX, UE, L, T, F] linearly interpolated LS
    comparisons: dict[str, ReceiverTrace]


def diagnostic_weights(h, s, receiver):
    """Return W such that x_hat = W y, without interpolating receiver coefficients.

    Rebuilds, per RE, the linear filter that the Sionna equalizer applies
    implicitly; it is only used for plots, never for detection.

        lmmse / irc_real: G = Hᴴ (H Hᴴ + S)⁻¹, W = diag(G H)⁻¹ G (unbiased LMMSE)
        zf:               W = H⁺ = (Hᴴ H)⁻¹ Hᴴ
        mr:               W_k = h_kᴴ / ‖h_k‖² (matched filter, unit gain per stream)

    Args:
        h: [..., RX, UE·L] channel at one resource element, in detector order.
        s: [..., RX, RX] noise-plus-CE (and for IRC interference) covariance.

    Returns:
        W: [..., UE·L, RX], each row scaled so that [W H]_kk = 1.
    """
    from sionna.phy.mimo import lmmse_matrix

    if receiver in ("lmmse", "irc_real"):
        # Unnormalized LMMSE matrix, then divide each row by its effective
        # gain [G H]_kk to remove the LMMSE shrinkage bias.
        raw = lmmse_matrix(h, s)  # [..., UE·L, RX]
        gain = torch.diagonal(raw @ h, dim1=-2, dim2=-1)  # [..., UE·L]
        return raw / gain[..., :, None]
    if receiver == "zf":
        # Pseudoinverse of H; no noise covariance enters this diagnostic.
        return torch.linalg.pinv(h)
    if receiver == "mr":
        # Matched filter: conjugate transpose of H, normalized per stream.
        energy = h.abs().square().sum(-2)  # [..., UE·L]
        return h.mH / energy[..., :, None]
    raise ValueError(f"Unsupported debug receiver: {receiver}")


def block_metrics(decoded, crc_ok, payload, unselected, channel, truth):
    """CRC is observable; BLER needs unselected attempts and reference TBs.

    Counts (all pooled over B and UE):
        crc_failures / crc_attempts: decoder CRC verdicts, always available.
        tb_errors / tb_attempts:     a TB is in error if any payload bit differs
                                     from the reference; BLER = tb_errors / (B · UE).
                                     Only when the reference is known and the
                                     attempts were not selected by outcome.
        NMSE = Σ |h_hat - h|² / Σ |h|² over every axis (all RX, UE, L, T, F,
        pilots included); the two energies are kept so slots can be pooled.

    Args:
        decoded: [B, UE, Nb]
        crc_ok:  [B, UE]
        payload: [B, UE, Nb] or None
        channel / truth: [B, 1, RX, UE, L, T, F] or truth is None

    Returns:
        dict of counts; unavailable metrics are None, never zero.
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

    Same stages, in the same order, as ``PuschRx.decode`` (Sionna
    ``LinearDetector.call`` followed by layer demapping and the TB decoder).

    Args:
        rx:   ``PuschRx`` holding the detectors, layer demapper and TB decoder.
        y:    [B, 1, RX, T, Nfft] received FFT grid.
        no:   scalar noise variance N0 per RX antenna and RE.
        h:    [B, 1, RX, UE, L, T, F] channel estimate on used subcarriers.
        err:  CE error variance, same layout as h, or a scalar.
        name: receiver, one of zf / lmmse / mr / irc_real.

    Returns:
        ``ReceiverTrace`` with every intermediate; ``metrics`` is filled later.
    """
    detector = rx.detectors[name]

    # Sionna drops the guard bins, moves RX last and builds the per-RE
    # covariance S = N0 I + diag(Σ_streams err_var) (CE error treated as extra
    # white noise per RX antenna; all UEs are desired streams, so no
    # interference term is added here).
    # y_mimo: [B, 1, T, F, RX], h_mimo: [B, 1, T, F, RX, UE·L],
    # covariance: [B, 1, T, F, RX, RX]
    y_mimo, h_mimo, covariance = detector._preprocess_inputs(y, h, err, no)

    # The existing IRC adds residual covariance inside its equalizer. Preserve
    # that path and expose the same complete covariance for weight inspection.
    # r_int: [B, RX, RX] wideband or [B, F, RX, RX] per subcarrier, reshaped to
    # broadcast over T (and F).
    full_covariance = covariance
    if name == "irc_real" and torch.is_tensor(rx.irc_eq.r_int):
        r = rx.irc_eq.r_int
        r = r.reshape(r.shape[0], *([1] * (covariance.ndim - r.ndim)), *r.shape[1:])
        full_covariance = covariance + r

    # Linear equalization per RE. For LMMSE (Sionna lmmse_equalizer):
    #   G = Hᴴ (H Hᴴ + S)⁻¹,  x̂ = diag(G H)⁻¹ G y,  σ²_k = 1 / [G H]_kk - 1,
    # so x̂_k = x_k + e_k with E|e_k|² = σ²_k and post-equalization
    # SINR_k = 1 / σ²_k. ZF: x̂ = H⁺ y, σ²_k = [H⁺ S H⁺ᴴ]_kk. MR: x̂ = W y,
    # σ²_k = [(I - W H)(I - W H)ᴴ + W S Wᴴ]_kk (inter-stream leakage counted).
    # symbols, variance: [B, 1, T, F, UE·L]
    mimo = detector._detector
    symbols, variance = mimo._equalizer(
        y_mimo, h_mimo, covariance, precision=mimo.precision
    )

    weights = diagnostic_weights(h_mimo, full_covariance, name)  # [B, 1, T, F, UE·L, RX]

    # Same max-log demapper and exact extraction order as LinearDetector.call.
    # Each stream is treated as x̂ = x + e with Gaussian e of variance σ²:
    #   LLR_i = max_{s: b_i=1} (-|x̂ - s|²/σ²) - max_{s: b_i=0} (-|x̂ - s|²/σ²),
    # i.e. log P(b_i = 1) / P(b_i = 0) under the max-log approximation.
    # llr_flat: [B, 1, T, F, UE·L · Qm] -> llr_grid: [B, 1, T, F, UE·L, Qm]
    llr_flat = mimo._demapper(symbols, variance)
    qm = mimo._constellation.num_bits_per_symbol
    llr_grid = llr_flat.reshape(*llr_flat.shape[:-1], h_mimo.shape[-1], qm)

    # Keep data REs only (DMRS and reserved REs dropped), undo the layer
    # mapping (TS 38.211 clause 6.3.1.3), then LDPC decode and check the TB CRC.
    llr_layers = detector._extract_datasymbols(llr_grid)  # [B, UE, L, Ndata · Qm]
    llr_tb = rx.layer_demapper(llr_layers)  # [B, UE, Ncb]
    decoded, crc_ok = rx.tb_decoder(llr_tb)  # [B, UE, Nb], [B, UE]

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

    Args:
        tx:      Sionna ``PUSCHTransmitter`` (DMRS pattern, layer mapper, TB encoder).
        cfg:     ``SimConfig`` with ``channel_estimators`` and ``receivers``.
        capture: ``waveform.Capture``; uses noise_var, truth, payload, unselected.
        useful:  [B, RX, T, Nfft] CP-removed samples (stored for inspection).
        y:       [B, 1, RX, T, Nfft] unitary FFT grid.

    Returns:
        ``SlotTrace``; ``comparisons`` is keyed "<estimator>__<receiver>".
    """
    from sionna.phy.nr import PUSCHLSChannelEstimator

    rx = build_receivers(tx, cfg)
    no = torch.as_tensor(capture.noise_var, device=y.device, dtype=y.real.dtype)

    # Reference LS path used only for inspection; estimators below call rx.estimate.
    # 1. Gather y at the reserved DMRS REs of every UE/layer.
    # 2. LS: h_ls = y / p with error variance N0 / |p|² (zero where p = 0, i.e.
    #    the REs of the other CDM group), then FD-OCC despreading: average the
    #    two consecutive pilots of each comb pair (subcarriers k, k+2 of one
    #    4-subcarrier block). This separates the two ports sharing a CDM group
    #    and halves the error variance, assuming H is constant over the block.
    # 3. Linear interpolation in frequency, then in time, to the full T x F grid.
    # observations, ls_pilots: [B, 1, RX, UE, L, Nres]
    # ls_grid: [B, 1, RX, UE, L, T, F]
    ls = PUSCHLSChannelEstimator(*estimator_args(tx), interpolation_type="lin")
    observations = ls._extract_pilots(y)
    ls_pilots, pilot_variance = ls.estimate_at_pilot_locations(observations, no)
    ls_grid, _ = ls._interpol(ls_pilots, pilot_variance)

    # Flattened (t · F + f) positions of the reserved REs, one row per UE/layer.
    indices = torch.stack(
        [
            torch.stack([torch.where(mask.flatten())[0] for mask in ue])
            for ue in tx.pilot_pattern.mask
        ]
    )  # [UE, L, Nres]

    comparisons = {}
    for estimator_name in cfg.channel_estimators:
        # h, err: [B, 1, RX, UE, L, T, F]; perfect CSI uses the true effective
        # channel with zero error variance.
        if estimator_name == "perfect":
            if capture.truth is None:
                raise ValueError("Perfect CSI requires a known reference channel")
            h, err = capture.truth, torch.zeros((), device=y.device)
        else:
            h, err = rx.estimate(y, no, estimator_name)
        if h.shape != ls_grid.shape or not torch.isfinite(h).all():
            raise ValueError(f"Invalid channel shape or values from {estimator_name}")

        for receiver_name in cfg.receivers:
            # IRC adds a measured residual covariance R_int to S: the sample
            # covariance of the DMRS residual y - H_hat·p per 2 PRB with OAS
            # shrinkage, minus N0 I, returned per subcarrier [B, F, RX, RX]
            # (EqDeepRx INCM, method "incm_oas"). Covariance uses its own
            # soft-window CSI, not the detector estimate. Other receivers
            # reset R_int to 0.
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
