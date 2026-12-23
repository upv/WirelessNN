"""Other-cell interference, thermal noise and the interference covariance for IRC.

Third stage of the uplink chain (TX -> channel -> noise/interference -> CE ->
detection -> ...), plus the covariance input of the IRC detector.

Received grid (:func:`serving_plus_interference`), per RX antenna and RE::

    y = y_s + √(INR · N0 / N_I) · y_i + w,    w ~ CN(0, N0)

``y_s`` is the serving signal through its channel, ``y_i`` the interferers'
unit-power Gaussian symbols (:func:`random_ofdm_grid`) through their own
unit-energy channels, and ``N_I = I · A`` the number of interferer streams
(every interferer antenna radiates an independent stream). Each stream adds
unit power per RX antenna on average, so the total interference power per RX
antenna is INR · N0. ``iot_db`` in this code base is this INR in dB, i.e.
interference power over thermal noise (not (I + N) / N); ``iot_db <= 0``
means no interference at all.

IRC covariance (:func:`irc_interference_covariance`): the IRC detector uses
S = N0 I + R_iot, and ``R_iot [B, RX, RX]`` (wideband) or
``[B, F, RX, RX]`` (per subcarrier) comes from one of ``IOT_COV_METHODS``:

    perfect    INR · N0 / N_I · E[H_i H_iᴴ] from the true interferer channels
    estimated  R_yy of the whole received grid minus N0 I
    residual   covariance of the DMRS residual y - Ĥ p minus N0 I, wideband
    incm_oas   DMRS residual covariance per band of ``band_sc`` subcarriers
               with OAS shrinkage (EqDeepRx, arXiv 2602.11834), minus N0 I

Wideband estimates are projected onto the PSD cone (:func:`project_psd`).
"""

from __future__ import annotations

import torch

from .parameters import db_to_lin
from .pusch import strip_guard_subcarriers


def random_ofdm_grid(
    batch_size: int,
    num_tx: int,
    num_tx_ant: int,
    num_ofdm_symbols: int,
    fft_size: int,
    *,
    dtype,
    device,
    guard_carriers: tuple[int, int],
) -> torch.Tensor:
    """Unit-power complex Gaussian symbols on the used subcarriers, zeros on the guards.

    Every interferer antenna sends an independent CN(0, 1) stream on every RE
    (a Gaussian stand-in for another cell's PUSCH, no DMRS structure).

    Returns:
        ``[B, I, A, T, Nfft]`` complex, ``I = num_tx``, ``A = num_tx_ant``.
    """
    # Real and imaginary parts N(0, 1/2) each: E|x|² = 1. The real part is
    # drawn first, then the imaginary part (fixed RNG order).
    x = torch.randn(
        batch_size, num_tx, num_tx_ant, num_ofdm_symbols, fft_size,
        device=device, dtype=dtype,
    )
    x = torch.complex(x, torch.randn_like(x)) / (2.0 ** 0.5)
    left, right = guard_carriers
    if left:
        x[..., :left] = 0
    if right:
        x[..., fft_size - right :] = 0
    return x


def spatial_covariance_from_channel(h: torch.Tensor) -> torch.Tensor:
    """E[H H^H] averaged over REs, summed over streams.

    R = (1 / (T · K)) Σ_RE H_RE H_REᴴ with ``H_RE [RX, I·A]``, i.e. the
    spatial covariance a unit-power stream per TX antenna would produce.

    Args:
        h: ``[B, 1, RX, I, A, T, K]`` complex channel; ``K`` is whatever
            frequency axis is passed (the simulator passes all ``Nfft`` bins).

    Returns:
        ``[B, RX, RX]`` complex.
    """
    b, _, rx_ant, num_tx, tx_ant, num_sym, num_sc = h.shape
    # One [RX, streams] channel matrix per RE: h_re [B, T·K, RX, I·A].
    h_re = h[:, 0].reshape(b, rx_ant, num_tx * tx_ant, num_sym * num_sc)
    h_re = h_re.permute(0, 3, 1, 2)
    return torch.matmul(h_re, h_re.conj().transpose(-1, -2)).mean(dim=1)


def sample_covariance(samples: torch.Tensor) -> torch.Tensor:
    """R = mean_n s_n s_n^H for samples [B, N, M] -> [B, M, M].

    Zero-mean sample covariance over the ``N`` axis, R[m, k] = (1/N) Σ_n s[n, m] · conj(s[n, k]).
    """
    n = samples.shape[1]
    return torch.einsum("bnm,bnk->bmk", samples, samples.conj()) / n


def sample_covariance_from_y(y: torch.Tensor) -> torch.Tensor:
    """R_yy over every RE of the grid.

    Args:
        y: ``[B, 1, RX, T, K]`` complex; the simulator passes the full grid
            ``K = Nfft``, so noise-only guard bins are included in the average.

    Returns:
        ``[B, RX, RX]`` complex.
    """
    b, _, rx_ant, num_sym, num_sc = y.shape
    # One RX-antenna vector per RE: y_mat [B, T·K, RX] (N = T·K samples).
    y_mat = y[:, 0].permute(0, 2, 3, 1).reshape(b, num_sym * num_sc, rx_ant)
    return sample_covariance(y_mat)


def residual_covariance_from_dmrs(
    y: torch.Tensor,
    h_hat: torch.Tensor,
    pilot_grid: torch.Tensor,
    dmrs_syms: list[int],
    guard_carriers: tuple[int, int],
) -> torch.Tensor:
    """Covariance of y - H_hat p on the DMRS resource elements.

    With two CDM groups without data every RE of a DMRS symbol is either a
    pilot or empty, so the residual contains only other-cell interference,
    thermal noise and channel-estimation error.

    e[RE] = y[RE] - Σ_{UE, L} ĥ[RE] · p[RE], R = (1 / (D · F)) Σ_RE e eᴴ.

    Args:
        y: ``[B, 1, RX, T, Nfft]`` received grid.
        h_hat: ``[B, 1, RX, UE, L, T, F]`` channel estimate.
        pilot_grid: ``[UE, L, T, F]`` DMRS symbols (zero off the pilots).
        dmrs_syms: indices of the ``D`` DMRS symbols in the slot.

    Returns:
        ``[B, RX, RX]`` complex.
    """
    # DMRS symbols on the used subcarriers: y_eff [B, 1, RX, D, F],
    # p [UE, L, D, F], h [B, 1, RX, UE, L, D, F].
    y_eff = strip_guard_subcarriers(y, guard_carriers)[:, :, :, dmrs_syms, :]
    p = pilot_grid[:, :, dmrs_syms, :].to(device=y.device, dtype=y.dtype)
    h = h_hat[:, :, :, :, :, dmrs_syms, :]

    # Reconstructed DMRS, summed over UEs and layers: y_hat [B, 1, RX, D, F].
    y_hat = torch.einsum("brmtsdn,tsdn->brmdn", h, p)
    e = y_eff - y_hat
    b, _, rx_ant, num_d, num_sc = e.shape
    # Residual vectors per RE: e [B, D·F, RX].
    e = e[:, 0].permute(0, 2, 3, 1).reshape(b, num_d * num_sc, rx_ant)
    return sample_covariance(e)


def dmrs_residual(y, h_hat, pilot_grid, dmrs_syms, guard_carriers):
    """y - H_hat p on the DMRS symbols: [B, num_dmrs_sym, num_sc, rx].

    Same residual as :func:`residual_covariance_from_dmrs`, returned per RE
    as ``[B, D, F, RX]`` instead of as a covariance.
    """
    y_eff = strip_guard_subcarriers(y, guard_carriers)[:, :, :, dmrs_syms, :]
    p = pilot_grid[:, :, dmrs_syms, :].to(device=y.device, dtype=y.dtype)
    h = h_hat[:, :, :, :, :, dmrs_syms, :]
    e = y_eff - torch.einsum("brmtsdn,tsdn->brmdn", h, p)
    return e[:, 0].permute(0, 2, 3, 1)


def incm_oas_covariance(y, h_hat, pilot_grid, dmrs_syms, guard_carriers, band_sc: int = 24):
    """EqDeepRx INCM: sample covariance of the DMRS residual per band of
    ``band_sc`` subcarriers, shrunk towards tr(S)/p I with the OAS-type weight.

    Per band k with n = D · band_sc residual samples (p = RX):

        S_k = (1/n) Σ e eᴴ,  μ_k = tr(S_k) / p,  R_k = (1 - ρ_k) S_k + ρ_k μ_k I

    with ρ_k from :func:`nr_ul_sim.paper_ce.oas_shrinkage`. Shrinkage keeps
    R_k well conditioned when n is not much larger than RX (24 · 2 = 48
    samples against 64 antennas in the 64R case). Each band's matrix is then
    used on all of its subcarriers.

    Returns the interference-plus-noise covariance [B, num_sc, rx, rx].
    """
    from .paper_ce import oas_shrinkage

    e = dmrs_residual(y, h_hat, pilot_grid, dmrs_syms, guard_carriers)  # [B, D, F, RX]
    b, d, n, m = e.shape
    num_bands = -(-n // band_sc)
    pad = num_bands * band_sc - n
    if pad:
        # A short last band is filled up by reusing its last subcarriers.
        e = torch.cat([e, e[:, :, -pad:]], dim=2)

    # Residual samples grouped by band: e_band [B, bands, D·band_sc, RX].
    e_band = (
        e.reshape(b, d, num_bands, band_sc, m)
        .permute(0, 2, 1, 3, 4)
        .reshape(b, num_bands, d * band_sc, m)
    )

    # Per-band sample covariance s [B, bands, RX, RX], OAS weight rho and
    # shrinkage target mu · I with mu = tr(s) / RX.
    s = torch.einsum("bknm,bknl->bkml", e_band, e_band.conj()) / (d * band_sc)
    rho = oas_shrinkage(s, d * band_sc)[..., None, None]
    eye = torch.eye(m, device=s.device, dtype=s.dtype)
    mu = torch.diagonal(s, dim1=-2, dim2=-1).real.sum(-1)[..., None, None] / m

    # Shrink, then repeat every band onto its subcarriers: [B, F, RX, RX].
    r = (1 - rho) * s + rho * mu * eye
    return r.repeat_interleave(band_sc, dim=1)[:, :n]


def project_psd(r: torch.Tensor, min_eig: float = 1e-8) -> torch.Tensor:
    """Nearest Hermitian positive-definite matrix: eigenvalues clipped at ``min_eig``.

    R_h = (R + Rᴴ) / 2 = U Λ Uᴴ  ->  U max(Λ, min_eig) Uᴴ. Needed because
    "estimate minus N0 I" can have negative eigenvalues.
    """
    r_h = 0.5 * (r + r.transpose(-1, -2).conj())
    eigvals, eigvecs = torch.linalg.eigh(r_h)
    eigvals = torch.clamp(eigvals.real, min=min_eig).to(eigvals.dtype)
    return eigvecs @ torch.diag_embed(eigvals.to(eigvecs.dtype)) @ eigvecs.transpose(-1, -2).conj()


def interference_scale(no: float, iot_db: float, num_streams: int) -> float:
    """Amplitude of the interferer grid so that the total INR per antenna is ``iot_db``.

    α = √(10^(iot_db/10) · N0 / N_I) with ``N_I = num_streams`` (at least 1).
    """
    return (db_to_lin(iot_db) * float(no) / max(int(num_streams), 1)) ** 0.5


def serving_plus_interference(y_s, y_i, no: float, iot_db: float, num_streams: int = 1):
    """y = y_s + sqrt(INR * N0 / num_streams) y_i + w. IoT 0 dB → no interferer.

    Every interferer stream has unit symbol power and a unit-energy channel, so
    dividing by the number of interferer streams makes the *total* interference
    power per receive antenna equal to ``INR * N0``.

    Args:
        y_s: ``[B, 1, RX, T, Nfft]`` noiseless serving signal.
        y_i: ``[B, 1, RX, T, Nfft]`` unscaled interference, or ``None``.
        no: N0, noise variance per RX antenna and RE.

    Returns:
        ``[B, 1, RX, T, Nfft]`` received grid. The noise is drawn even
        without interference (and on the guard bins).
    """
    y = y_s
    if y_i is not None and iot_db > 0.0:
        y = y + interference_scale(no, iot_db, num_streams) * y_i
    # Circularly symmetric complex Gaussian noise, CN(0, N0) per RE: real then
    # imaginary part, each N(0, N0/2).
    noise = torch.complex(torch.randn_like(y.real), torch.randn_like(y.real))
    return y + noise * ((float(no) / 2.0) ** 0.5)


def irc_interference_covariance(
    h_int,
    y,
    no: float,
    iot_db: float,
    method: str = "perfect",
    *,
    h_hat=None,
    pilot_grid=None,
    dmrs_syms=None,
    guard_carriers=(0, 0),
    band_sc: int = 24,
):
    """Other-cell interference covariance R_iot used by the IRC receiver.

    perfect   -- INR * N0 * E[H_int H_int^H] / num_streams from the true interferer channels
    estimated -- sample covariance of the whole received grid minus N0 I
                 (contains the serving users' signal, kept for backwards compatibility)
    residual  -- covariance of the DMRS residual y - H_hat p minus N0 I
    incm_oas  -- EqDeepRx INCM: residual covariance per 2 PRB with OAS shrinkage,
                 minus N0 I; returned per subcarrier [B, num_sc, rx, rx]

    Args:
        h_int: ``[B, 1, RX, I, A, T, Nfft]`` true interferer channels (only
            ``perfect`` uses them).
        y: ``[B, 1, RX, T, Nfft]`` received grid.
        h_hat: ``[B, 1, RX, UE, L, T, F]`` serving channel estimate
            (``residual``, ``incm_oas``).
        pilot_grid: ``[UE, L, T, F]`` DMRS symbols; ``dmrs_syms`` their symbol indices.

    Returns:
        ``[B, RX, RX]`` (``perfect``, ``estimated``, ``residual``; PSD-projected)
        or ``[B, F, RX, RX]`` (``incm_oas``, not projected). The detector adds
        N0 I, so the estimated methods subtract it here.
    """
    b, rx_ant = y.shape[0], y.shape[2]
    if iot_db <= 0.0 and method == "perfect":
        return torch.zeros(b, rx_ant, rx_ant, device=y.device, dtype=y.dtype)
    eye = torch.eye(rx_ant, device=y.device, dtype=y.dtype).expand(b, -1, -1)
    if method == "perfect":
        if h_int is None:
            raise ValueError("perfect IoT covariance requires interferer channels")
        # Same α² as applied to y_i; the expected covariance of the interference
        # given its channels (the Gaussian symbols are averaged out).
        num_streams = h_int.shape[3] * h_int.shape[4]
        scale = interference_scale(no, iot_db, num_streams) ** 2
        return project_psd(scale * spatial_covariance_from_channel(h_int))
    if method == "estimated":
        return project_psd(sample_covariance_from_y(y) - float(no) * eye)
    if method == "residual":
        if h_hat is None or pilot_grid is None or dmrs_syms is None:
            raise ValueError("residual IoT covariance needs h_hat, pilot_grid and dmrs_syms")
        r = residual_covariance_from_dmrs(y, h_hat, pilot_grid, dmrs_syms, guard_carriers)
        return project_psd(r - float(no) * eye)
    if method == "incm_oas":
        if h_hat is None or pilot_grid is None or dmrs_syms is None:
            raise ValueError("incm_oas needs h_hat, pilot_grid and dmrs_syms")
        r = incm_oas_covariance(y, h_hat, pilot_grid, dmrs_syms, guard_carriers, band_sc)
        # the equalizer adds N0 I back: S = N0 I + (R_in - N0 I) = R_in
        return r - float(no) * torch.eye(rx_ant, device=y.device, dtype=y.dtype)
    raise ValueError(f"unknown IoT covariance method {method!r}")
