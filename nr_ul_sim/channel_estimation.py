"""DMRS channel estimators used by the PUSCH receiver.

Fourth stage of the uplink chain (TX -> channel -> noise/interference -> CE ->
detection -> ...). :func:`build_estimator` turns an estimator name into a
callable ``(y, no) -> (h_hat, err_var)`` with ``y [B, 1, RX, T, Nfft]`` and
``h_hat, err_var [B, 1, RX, UE, L, T, F]`` (``err_var`` may be broadcastable
instead of full size). :class:`~nr_ul_sim.receivers.PuschRx` owns one per
configured name.

``perfect`` is the true frequency-domain channel (genie). The LS variants
reuse Sionna's PUSCH LS estimator with different interpolators. ``lmmse_ce``
applies LMMSE interpolation with a TDL covariance prior built from the
scenario delay spread and speed: the TDL-B/C tap delays are the CDL-B/C
cluster delays, so on CDL this prior *is* the channel's PDP (a genie prior,
which collapses as soon as the delay spread is off by 20 %). ``lmmse_exp``
uses a smooth exponential PDP with the same RMS delay spread, the robust
prior a real receiver would use. ``ls_hard_window`` / ``ls_soft_window``
denoise the LS estimate in the delay (tap) domain, see
:mod:`nr_ul_sim.windowed_ce`.

All Sionna PUSCH estimators start from the CDM-aware LS estimate at the DMRS
REs: ĥ = y / p on each pilot (|p|² = 2, so the noise variance becomes
N0 / 2), then OCC despreading, the mean of the two pilots of a CDM group in a
4-subcarrier block (w_f = [+1, ±1] cancels the other port of the group when
the channel is flat over the block), which halves the error variance again:
err_var = N0 / 4 per despread estimate (double-symbol DMRS also averages the
time OCC pair). Interpolation from there:

    ls_nn             nearest pilot in frequency and time
    ls_lin            linear across subcarriers, then linear across OFDM symbols
    ls_lin_time_avg   linear across subcarriers, mean over the DMRS symbols
    lmmse_ce/_exp     LMMSE interpolation in time, then frequency, with the
                      prior covariances R_t [T, T] and R_f [F, F]

Learned estimators of the papers (``PAPER_ESTIMATORS``) live in
:mod:`nr_ul_sim.paper_ce`; plugin estimators come from
:func:`nr_ul_sim.parameters.register_estimator`.
"""

from __future__ import annotations

import numpy as np
import torch

from .parameters import PLUGIN_ESTIMATORS, SimConfig

LS_INTERPOLATION = {
    "ls_nn": "nn",
    "ls_lin": "lin",
    "ls_lin_time_avg": "lin_time_avg",
}
WINDOW_MODE = {
    "ls_hard_window": "hard",
    "ls_soft_window": "soft",
}

# EqDeepRx (arXiv 2602.11834) and A-MMSE (arXiv 2506.00452), see paper_ce.py
PAPER_ESTIMATORS = {
    "ls_fir": ("FirSmoothingEstimator", {}),
    "denoise_nn": ("DenoiseNNEstimator", {}),
    "lmmse_data": ("DataLMMSEEstimator", {"mode": "2d"}),
    "lmmse_data_1d": ("DataLMMSEEstimator", {"mode": "1d"}),
    "a_mmse": ("AMMSEEstimator", {}),
    "ra_a_mmse": ("AMMSEEstimator", {"rank_adaptive": True}),
}

ROBUST_PRIOR_DS_SYSTEM_LEVEL = 1000e-9  # exponential prior for UMi/UMa drops [s]

# CDL letter ≈ TDL letter; UMi/UMa use a typical NLoS urban prior.
TDL_PRIOR = {
    "cdl-b": "B",
    "cdl-c": "C",
    "cdl-d": "D",
    "umi": "C",
    "uma": "C",
}


def lmmse_covariances(cfg: SimConfig, resource_grid):
    """Time / frequency covariance of a TDL prior matched to the scenario.

    Frequency (38.901 TDL PDP scaled to ``cfg.delay_spread``):
    R_f[u, v] = Σ_ℓ P_ℓ exp(-j 2π τ_ℓ Δf (u - v)), ``[F, F]``.
    Time (Jakes, NLoS): R_t[u, v] = J0(2π f_D T_sym (u - v)) with
    f_D = v · f_c / c and ``T_sym`` the OFDM symbol duration incl. CP; Sionna
    adds the LoS component for TDL-D. ``[T, T]``.

    Returns:
        ``(cov_time [T, T], cov_freq [F, F])`` complex.
    """
    from sionna.phy.ofdm import tdl_freq_cov_mat, tdl_time_cov_mat

    model = TDL_PRIOR.get(cfg.channel, "C")
    cov_freq = tdl_freq_cov_mat(
        model,
        float(resource_grid.subcarrier_spacing),
        int(resource_grid.num_effective_subcarriers),
        cfg.delay_spread,
    )
    cov_time = tdl_time_cov_mat(
        model,
        cfg.speed_mps,
        cfg.carrier_frequency,
        float(resource_grid.ofdm_symbol_duration),
        int(resource_grid.num_ofdm_symbols),
    )
    return cov_time, cov_freq


def exp_pdp_freq_cov_mat(num_subcarriers: int, subcarrier_spacing: float, rms_delay_spread: float):
    """Frequency covariance of an exponential PDP: R(df) = 1 / (1 + j 2 pi df tau_rms).

    For P(τ) = e^(-τ/τ_rms) / τ_rms (τ ≥ 0, unit power, RMS delay spread
    τ_rms), R(Δf) = ∫ P(τ) e^(-j2πΔfτ) dτ = 1 / (1 + j2πΔf τ_rms), with
    Δf = (u - v) · subcarrier_spacing (same sign convention as Sionna's TDL
    covariance).

    Returns:
        ``[num_subcarriers, num_subcarriers]`` complex64 (Hermitian Toeplitz).
    """
    k = np.arange(num_subcarriers)
    df = (k[:, None] - k[None, :]) * float(subcarrier_spacing)
    r = 1.0 / (1.0 + 2j * np.pi * df * float(rms_delay_spread))
    return torch.as_tensor(r.astype(np.complex64))


def robust_lmmse_covariances(cfg: SimConfig, resource_grid):
    """Jakes time covariance (as lmmse_ce) and an exponential-PDP frequency prior.

    Prior delay spread: ``cfg.ce_lmmse_prior_ds_ns`` if given; else 1 µs on
    UMi/UMa (the drop's delay spread is unknown); else the scenario value.

    Returns:
        ``(cov_time [T, T], cov_freq [F, F])`` complex.
    """
    from sionna.phy.ofdm import tdl_time_cov_mat

    if cfg.ce_lmmse_prior_ds_ns is not None:
        ds = float(cfg.ce_lmmse_prior_ds_ns) * 1e-9
    elif cfg.channel in ("umi", "uma"):
        # the drop draws its own delay spread; a long prior only costs a little
        # noise, a short one over-smooths the channel (UMi 129 ns: -12 dB floor)
        ds = ROBUST_PRIOR_DS_SYSTEM_LEVEL
    else:
        ds = cfg.delay_spread
    cov_freq = exp_pdp_freq_cov_mat(
        int(resource_grid.num_effective_subcarriers), float(resource_grid.subcarrier_spacing), ds
    )
    cov_time = tdl_time_cov_mat(
        TDL_PRIOR.get(cfg.channel, "C"),
        cfg.speed_mps,
        cfg.carrier_frequency,
        float(resource_grid.ofdm_symbol_duration),
        int(resource_grid.num_ofdm_symbols),
    )
    return cov_time, cov_freq


def estimator_args(transmitter) -> tuple:
    """Positional DMRS arguments of the Sionna PUSCH estimators (and of plugins).

    ``(resource_grid, dmrs_length, dmrs_additional_position,
    num_cdm_groups_without_data)`` of ``transmitter``.
    """
    return (
        transmitter.resource_grid,
        transmitter._dmrs_length,
        transmitter._dmrs_additional_position,
        transmitter._num_cdm_groups_without_data,
    )


def build_estimator(name: str, transmitter, cfg: SimConfig):
    """Return a callable ``(y, no) -> (h_hat, err_var)``, or ``None`` for perfect CSI.

    Plugin names are looked up first, then the built-in families. Raises
    ``ValueError`` for an unknown name.
    """
    if name == "perfect":
        return None
    if name in PLUGIN_ESTIMATORS:
        return PLUGIN_ESTIMATORS[name](transmitter, cfg)

    from sionna.phy.nr import PUSCHLMMSEChannelEstimator, PUSCHLSChannelEstimator

    from .windowed_ce import WindowedLSChannelEstimator

    args = estimator_args(transmitter)
    if name in LS_INTERPOLATION:
        return PUSCHLSChannelEstimator(*args, interpolation_type=LS_INTERPOLATION[name])
    if name in WINDOW_MODE:
        return WindowedLSChannelEstimator(
            *args,
            mode=WINDOW_MODE[name],
            soft_noise_mode=cfg.ce_soft_noise_mode,
            window_pos_us=cfg.ce_window_pos_us,
            window_neg_us=cfg.ce_window_neg_us,
            soft_threshold=cfg.ce_soft_threshold,
            soft_within_window=cfg.ce_soft_within_window,
            time_interp=cfg.ce_time_interp,
        )
    if name in PAPER_ESTIMATORS:
        from . import paper_ce

        kw = {} if name == "ls_fir" else {
            "model_dir": cfg.ce_model_dir or paper_ce.DEFAULT_MODEL_DIR}
        cls, extra = PAPER_ESTIMATORS[name]
        return getattr(paper_ce, cls)(*args, **kw, **extra)
    if name in ("lmmse_ce", "lmmse_exp"):
        # Sionna's LMMSE interpolator, default order "t-f": time first, then
        # frequency; per RX antenna (no spatial prior).
        build = lmmse_covariances if name == "lmmse_ce" else robust_lmmse_covariances
        cov_time, cov_freq = build(cfg, transmitter.resource_grid)
        return PUSCHLMMSEChannelEstimator(
            *args, cov_mat_time=cov_time, cov_mat_freq=cov_freq
        )
    raise ValueError(f"Unknown channel estimator {name!r}")
