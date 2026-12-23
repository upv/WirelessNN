"""Channel estimators from two papers, on the PUSCH DMRS of this simulator.

Place in the uplink chain: TX -> channel -> noise/interference -> **CE** ->
detection -> demapping -> LDPC -> metrics. Every estimator here is a drop-in
Sionna channel estimator: ``call(y, no)`` takes the received grid
``y [B, 1, RX, T, Nfft]`` and the noise variance ``N0`` and returns
``(h_hat, err_var)``, both ``[B, 1, RX, UE, L, T, F]``.

EqDeepRx (Honkala et al., arXiv 2602.11834), Sec. II-B / III-A:

``ls_fir``         LS at the DMRS, a static frequency-domain smoothing filter
                   over the pilots, linear interpolation (the paper's baseline).
``denoise_nn``     LS, the learned DenoiseNN instead of the static filter
                   (per RX-antenna / layer pilot grid, 1D residual convolutions
                   along frequency with down/up-sampling, a 1x1 mixer across
                   the DMRS symbols), linear interpolation.

A-MMSE (Ha et al., arXiv 2506.00452):

``lmmse_data``     2D LMMSE with the time-frequency covariance estimated from
                   training channels (the paper's practical "LMMSE mismatch").
``lmmse_data_1d``  1D frequency-domain LMMSE (paper eq. 9) with the same
                   covariance, linear interpolation over time.
``a_mmse``         fixed linear filter learned with the two-stage (frequency,
                   then temporal) Attention encoder and a residual FC decoder.
``ra_a_mmse``      rank-reduced A-MMSE filter W U V^T.

Adaptation to the 5G NR uplink of this simulator:

* Every estimator works on the CDM-despread LS estimates of one RX antenna and
  one layer: per DMRS symbol one value per 4-subcarrier DMRS block, at the
  block centre ``4k + c + 1`` (``c`` = CDM-group comb offset). 68 PRB give
  2 x 204 inputs per layer and antenna.
* A-MMSE learns its filter per chunk of 4 PRB (48 subcarriers x 14 symbols
  from 2 x 12 pilot values) and applies the same filter to every chunk; the
  paper's transformer is sized for 6 RB and does not scale to 816 x 14
  outputs. One filter is trained per SNR and comb offset; the receiver picks
  the one closest to its noise level.
* The learned estimators (DenoiseNN, A-MMSE) report an error variance from a
  table measured on validation data; the LMMSE ones report it analytically.

Shared front end (``BlockEstimator.blocks``), DMRS type 1, two CDM groups
without data:

1. Sionna's CDM-aware LS: ``h_ls = y / p`` at every pilot, then OCC
   despreading, the average of the two pilots ``4k + c`` and ``4k + c + 2`` of
   the comb. It cancels the other port of the CDM group if the channel is flat
   over the block. Error variance per block: ``N0 / |p|² / 2 = N0 / 4``
   (pilot power ``|p|² = 2``, the 3 dB DMRS boost of 38.214 Table 6.2.2-1).
2. One representative per block: ``h_blk [B, 1, RX, UE, L, D, M]`` with
   ``M = F / 4`` blocks per DMRS symbol, located at subcarrier ``4k + c + 1``.
3. ``process`` maps the blocks to the full grid ``[B, 1, RX, UE, L, T, F]``.

Local notation besides the shared symbols: ``C`` chunks per DMRS symbol,
``Mc`` blocks and ``Fc = 4 Mc`` subcarriers per chunk (A-MMSE), ``S``
training grids (one per slot, antenna and layer).

The trained weights and statistics live in ``models/paper_ce`` and are made
by ``scripts/training/train_paper_ce.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from .windowed_ce import WindowedLSChannelEstimator

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "paper_ce"
CHUNK_PRB = 4
BLOCK_SC = 4


# --------------------------------------------------------------------------- #
# shared front end: despread LS block estimates, interpolation
# --------------------------------------------------------------------------- #

def linear_interp_matrix(num_sc: int, positions: np.ndarray) -> np.ndarray:
    """[num_sc, len(positions)] linear interpolation, constant beyond the ends.

    Row ``n`` holds the weights that build subcarrier ``n`` from the samples at
    the (sorted) ``positions``: two neighbours ``1 - t`` and ``t`` inside, the
    nearest sample alone outside (no extrapolation). float32.
    """
    m = len(positions)
    out = np.zeros((num_sc, m), dtype=np.float32)
    for n in range(num_sc):
        if n <= positions[0]:
            out[n, 0] = 1.0
        elif n >= positions[-1]:
            out[n, -1] = 1.0
        else:
            j = int(np.searchsorted(positions, n, side="right")) - 1
            t = (n - positions[j]) / (positions[j + 1] - positions[j])
            out[n, j] = 1.0 - t
            out[n, j + 1] = t
    return out


class BlockEstimator(WindowedLSChannelEstimator):
    """Despread LS block estimates plus a per-estimator ``process`` step.

    Reuses the despreading and block gathering of the windowed LS estimator
    (``mode="hard"`` only configures the unused delay window). Subclasses
    implement ``process(h_blk, var)`` with ``h_blk [B, 1, RX, UE, L, D, M]``
    and ``var [B]`` and return ``(h_hat, err_var)`` on ``[B, 1, RX, UE, L, T, F]``.
    """

    def __init__(self, resource_grid, dmrs_length, dmrs_additional_position,
                 num_cdm_groups_without_data, **kwargs):
        super().__init__(resource_grid, dmrs_length, dmrs_additional_position,
                         num_cdm_groups_without_data, mode="hard", **kwargs)
        self.rg = resource_grid
        # Comb offset c = centre - 1 of every (UE, layer): [UE, L] int.
        self.comb = (np.asarray(self._centre) - 1).astype(int)
        # One frequency interpolation matrix [F, M] per comb offset, from the
        # block centres 4k + c + 1 to every used subcarrier.
        self._interp = {}
        for c in range(self.block_spacing // 2):  # comb offsets of all CDM groups
            pos = np.arange(self.num_blocks) * self.block_spacing + c + 1
            self._interp[int(c)] = torch.as_tensor(linear_interp_matrix(self.num_sc, pos))

    # -- helpers ----------------------------------------------------------
    def blocks(self, y, no):
        """[B,1,Rx,Tx,S,Nd,M] block estimates and the LS error variance per block [B].

        ``Tx, S, Nd`` are ``UE, L, D`` of the shared notation. ``var`` is the
        despread LS error variance averaged over the slot, ``N0 / 4`` for unit
        noise per RE (see the module docstring).
        """
        # Pilot REs and Sionna's CDM-aware LS with OCC despreading:
        # h_p, err_p [B, 1, RX, UE, L, D·F] (zeros on the other CDM comb).
        y_p = self._extract_pilots(y)
        h_p, err_p = self.estimate_at_pilot_locations(y_p, no)
        err_p = torch.broadcast_to(err_p, h_p.shape)
        # One despread value per 4-subcarrier block: h_blk [B, 1, RX, UE, L, D, M].
        h_blk = self._block_estimates(h_p)
        err_blk = self._block_estimates(err_p.to(h_p.dtype)).real
        var = err_blk.reshape(err_blk.shape[0], -1).mean(dim=1)
        return h_blk, var

    def per_stream(self, x: torch.Tensor, fn):
        """Apply ``fn(x_ts, comb)`` to every (tx, stream) slice of dim 3/4.

        ``x [B, 1, RX, UE, L, ...]``; ``fn`` gets the ``[B, 1, RX, ...]`` slice
        of one (UE, layer) and its comb offset, the outputs are stacked back
        into dims 3 (UE) and 4 (L).
        """
        outs = []
        for t in range(x.shape[3]):
            row = [fn(x[:, :, :, t, s], int(self.comb[t, s])) for s in range(x.shape[4])]
            outs.append(torch.stack(row, dim=3))
        return torch.stack(outs, dim=3)

    def freq_interp(self, blk: torch.Tensor, comb: int) -> torch.Tensor:
        """Linear interpolation along frequency, [..., M] -> [..., F]."""
        f = self._interp[comb].to(blk.device, blk.real.dtype)
        return torch.einsum("nm,...m->...n", f.to(blk.dtype), blk)

    def interp_time(self, h_d: torch.Tensor) -> torch.Tensor:
        """Linear interpolation over OFDM symbols, [..., D, F] -> [..., T, F].

        ``_time_w [T, D]`` interpolates between the DMRS symbols and holds the
        first / last DMRS value constant before / after them.
        """
        w = self._time_w.to(h_d.device, h_d.real.dtype).to(h_d.dtype)
        return torch.einsum("ld,...dn->...ln", w, h_d)

    def interp_grid(self, blk: torch.Tensor) -> torch.Tensor:
        """Linear interpolation of block values [B,1,Rx,Tx,S,Nd,M] to [..,14,N]."""
        h_d = self.per_stream(blk, self.freq_interp)
        return self.interp_time(h_d)

    @staticmethod
    def snr_db_from_block_var(var: torch.Tensor) -> torch.Tensor:
        """Per-antenna SNR of the slot from the despread LS variance N0 / 4.

        SNR_dB = -10 log10(N0) = -10 log10(4 · var), unit average channel energy.
        """
        return -10.0 * torch.log10(4.0 * var.clamp(min=1e-30))

    def call(self, y, no):
        h_blk, var = self.blocks(y, no)
        return self.process(h_blk, var)

    def process(self, h_blk, var):  # pragma: no cover - abstract
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# EqDeepRx baseline: static frequency-domain smoothing filter
# --------------------------------------------------------------------------- #

def smoothing_taps(num_taps: int, block_spacing_hz: float, tau_lo: float, tau_hi: float):
    """Hann-windowed complex FIR passing delays in [tau_lo, tau_hi] (seconds).

    With h[k] = sum_p a_p exp(-j 2 pi k df tau_p), the output sum_m g[m] h[k-m]
    scales path p by G(tau_p) = sum_m g[m] exp(+j 2 pi m df tau_p).
    Returns (complex taps g, real low-pass prototype used for edge normalisation).

    Design: ``lp[m] = df·W·sinc(m·df·W)`` with ``W = tau_hi - tau_lo`` is the
    sampled ideal low-pass of delay bandwidth ``W`` (a rectangle of width W in
    the delay domain), Hann-windowed and normalised to unit DC gain
    (``Σ lp = 1``). The modulation ``g[m] = lp[m] · exp(-j 2π m df τc)``,
    ``τc = (tau_lo + tau_hi) / 2``, shifts the passband to be centred on τc, so
    ``G(τ) = LP(τ - τc)``. ``m = -num_taps//2 .. num_taps//2``; ``df`` is the
    spacing of the samples being filtered (here the DMRS block spacing).
    """
    k = np.arange(num_taps) - num_taps // 2
    width = tau_hi - tau_lo
    centre = 0.5 * (tau_lo + tau_hi)
    lp = block_spacing_hz * width * np.sinc(k * block_spacing_hz * width)
    lp = lp * np.hanning(num_taps + 2)[1:-1]
    lp = lp / lp.sum()
    g = lp * np.exp(-2j * np.pi * k * block_spacing_hz * centre)
    return g.astype(np.complex64), lp.astype(np.float32)


class FirSmoothingEstimator(BlockEstimator):
    """EqDeepRx baseline: LS, static frequency smoothing, linear interpolation.

    The despread blocks of each DMRS symbol are filtered along frequency by the
    FIR of ``smoothing_taps`` (delay passband ``[tau_lo_us, tau_hi_us]``),
    written as a dense ``[M, M]`` matrix so that the taps falling outside the
    band are dropped and the remaining ones renormalised, then interpolated
    linearly to the full grid. The reported error variance is the filtered LS
    noise ``var · Σ|g|²`` (noise only; no bias or interpolation error).
    """

    def __init__(self, *args, num_taps: int = 17, tau_lo_us: float = -1.0,
                 tau_hi_us: float = 3.0, **kwargs):
        super().__init__(*args, **kwargs)
        # The FIR runs on the block grid: sample spacing df = 4 · subcarrier spacing.
        df = self.block_spacing * float(self.rg.subcarrier_spacing)
        g, lp = smoothing_taps(num_taps, df, tau_lo_us * 1e-6, tau_hi_us * 1e-6)
        self.taps = torch.as_tensor(g)
        m = self.num_blocks
        half = num_taps // 2
        # Dense [M, M] convolution matrix, smooth[i, j] = g[i - j] for |i - j| <= half.
        # Near the band edges part of the taps fall outside; the row is divided by
        # the sum of the low-pass prototype taps that remain, which keeps the DC
        # gain at 1 (a flat channel passes unchanged up to the band edge).
        mat = np.zeros((m, m), dtype=np.complex64)
        for i in range(m):
            lo, hi = max(0, i - half), min(m, i + half + 1)
            idx = np.arange(lo, hi)
            taps = g[i - idx + half]
            mat[i, lo:hi] = taps / lp[i - idx + half].sum()
        self.smooth = torch.as_tensor(mat)
        # White-noise power gain of the interior rows; edge rows have a larger one.
        self.noise_gain = float((np.abs(g) ** 2).sum())

    def process(self, h_blk, var):
        # Smoothing along the block axis, h_sm[k] = Σ_m smooth[k, m] h_blk[m]:
        # sm [B, 1, RX, UE, L, D, M]; then the full grid [B, 1, RX, UE, L, T, F].
        s = self.smooth.to(h_blk.device)
        sm = torch.einsum("km,...m->...k", s, h_blk)
        h_hat = self.interp_grid(sm)
        err = (var * self.noise_gain).reshape(-1, 1, 1, 1, 1, 1, 1)
        return h_hat, torch.broadcast_to(err, h_hat.shape).contiguous()


# --------------------------------------------------------------------------- #
# EqDeepRx DenoiseNN
# --------------------------------------------------------------------------- #
#
# The network sees one pilot grid at a time, as an image with 2 channels
# (Re, Im), height D (DMRS symbols) and width M (despread blocks along
# frequency): [N, 2, D, M], N = B · RX · UE · L. All convolution kernels are
# (1, kernel), i.e. 1D along frequency; the only coupling across DMRS symbols
# is the SymbolMixer. The output is a residual correction of the LS input of
# the same shape, then linear interpolation gives the full grid.

class SubsampledResBlock(nn.Module):
    """Conv (stride 2 along frequency) -> GELU -> conv -> upsample, residual.

    ``x [N, ch, D, M]`` -> ``x + up(conv(GELU(down(x))))``, same shape. The
    stride-2 conv halves the frequency resolution (``ceil(M / 2)`` columns),
    doubling the receptive field per block; bilinear interpolation restores M.
    """

    def __init__(self, ch: int, kernel: int = 5):
        super().__init__()
        pad = kernel // 2
        self.down = nn.Conv2d(ch, ch, (1, kernel), stride=(1, 2), padding=(0, pad))
        self.conv = nn.Conv2d(ch, ch, (1, kernel), padding=(0, pad))
        self.act = nn.GELU()

    def forward(self, x):
        z = self.conv(self.act(self.down(x)))
        z = nn.functional.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + z


class SymbolMixer(nn.Module):
    """1x1 mixing of a channel subset across the DMRS symbols, per subcarrier.

    The first ``mix_ch`` feature channels of ``x [N, ch, D, M]`` are reshaped
    to ``[N, mix_ch · D, 1, M]`` and mixed by a 1x1 convolution, i.e. a full
    linear map over (channel, DMRS symbol) at each block; the result is added
    to those channels. The other channels pass through. Same output shape.
    """

    def __init__(self, mix_ch: int, num_sym: int):
        super().__init__()
        self.mix_ch, self.num_sym = mix_ch, num_sym
        self.conv = nn.Conv2d(mix_ch * num_sym, mix_ch * num_sym, 1)

    def forward(self, x):
        b, c, s, f = x.shape
        sub = x[:, : self.mix_ch].reshape(b, self.mix_ch * s, 1, f)
        sub = self.conv(sub).reshape(b, self.mix_ch, s, f)
        return torch.cat([x[:, : self.mix_ch] + sub, x[:, self.mix_ch:]], dim=1)


class DenoiseNN(nn.Module):
    """Pilot-domain denoiser: [B, 2 (re/im), Nd, M] -> same shape.

    stem conv (2 -> ``channels``), ``depth`` x (SubsampledResBlock,
    SymbolMixer), 1x1 head (``channels`` -> 2) added to the input. The head is
    zero-initialised, so the untrained network is the identity (plain LS).
    """

    def __init__(self, num_sym: int = 2, channels: int = 32, depth: int = 4,
                 mix_ch: int = 8, kernel: int = 5):
        super().__init__()
        self.config = dict(num_sym=num_sym, channels=channels, depth=depth, mix_ch=mix_ch, kernel=kernel)
        self.stem = nn.Conv2d(2, channels, (1, kernel), padding=(0, kernel // 2))
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(SubsampledResBlock(channels, kernel))
            self.blocks.append(SymbolMixer(mix_ch, num_sym))
        self.head = nn.Conv2d(channels, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        z = self.stem(x)
        for blk in self.blocks:
            z = blk(z)
        return x + self.head(z)


def complex_to_ch(x: torch.Tensor) -> torch.Tensor:
    """[..., Nd, M] complex -> [N, 2, Nd, M] real.

    ``N`` flattens all leading dims (for ``h_blk``: ``B · 1 · RX · UE · L``).
    """
    return torch.stack([x.real, x.imag], dim=-3).reshape(-1, 2, *x.shape[-2:])


def ch_to_complex(x: torch.Tensor, shape) -> torch.Tensor:
    """Inverse of ``complex_to_ch``: [N, 2, D, M] real -> complex ``shape``."""
    return torch.complex(x[:, 0], x[:, 1]).reshape(shape)


class ErrVarTable:
    """Error variance vs SNR, measured on validation data (interpolated in dB).

    Piecewise-linear interpolation of ``log10(MSE)`` over SNR [dB]; constant
    beyond the measured range (``np.interp``). Returns float32 on the device of
    ``snr_db``.
    """

    def __init__(self, snr_db, mse):
        self.snr = np.asarray(snr_db, dtype=float)
        self.log_mse = np.log10(np.maximum(np.asarray(mse, dtype=float), 1e-12))

    def __call__(self, snr_db: torch.Tensor) -> torch.Tensor:
        s = snr_db.detach().cpu().double().numpy()
        v = 10.0 ** np.interp(s, self.snr, self.log_mse)
        return torch.as_tensor(v, dtype=torch.float32, device=snr_db.device)


class DenoiseNNEstimator(BlockEstimator):
    """EqDeepRx: LS, DenoiseNN on the despread pilot grid, linear interpolation.

    Loads ``denoise_nn.pt`` (config, weights and the validation error table).
    One network for both comb offsets and all SNRs; the noise level is not an
    input. The error variance is looked up from the SNR estimated from ``var``.
    """

    def __init__(self, *args, model_dir=DEFAULT_MODEL_DIR, **kwargs):
        super().__init__(*args, **kwargs)
        ckpt = torch.load(Path(model_dir) / "denoise_nn.pt", map_location="cpu", weights_only=False)
        self.net = DenoiseNN(**ckpt["config"])
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.err_table = ErrVarTable(ckpt["errvar_snr_db"], ckpt["errvar_mse"])

    @torch.no_grad()
    def process(self, h_blk, var):
        # Every (slot, antenna, UE, layer) pilot grid is denoised independently:
        # [B, 1, RX, UE, L, D, M] -> [N, 2, D, M] -> network -> back, then the full grid.
        net = self.net.to(h_blk.device)
        den = ch_to_complex(net(complex_to_ch(h_blk)), h_blk.shape)
        h_hat = self.interp_grid(den)
        err = self.err_table(self.snr_db_from_block_var(var)).reshape(-1, 1, 1, 1, 1, 1, 1)
        return h_hat, torch.broadcast_to(err, h_hat.shape).contiguous()


# --------------------------------------------------------------------------- #
# A-MMSE paper: data-driven LMMSE (2D and 1D)
# --------------------------------------------------------------------------- #
#
# The channel of one (antenna, layer) is modelled as wide-sense stationary in
# frequency, so its covariance is a function of the two OFDM symbols and the
# subcarrier lag only: R[t1, t2, Δn] = E[H(t1, n + Δn) H*(t2, n)]. It is
# measured once on training channels (``freq_cov_from_samples``), and the
# LMMSE filter from the despread blocks x [D·M] to the grid h [T·F] is
#
#     W = R_hx (R_xx + σ² I)^-1,    h_hat = W x,
#
# with σ² = var the despread LS noise variance of the slot and
# MSE = mean diag(R_hh - W R_hxᴴ).

def freq_cov_from_samples(h: torch.Tensor) -> torch.Tensor:
    """Sum over samples of the time-frequency autocorrelation (wide-sense stationary in f).

    h: [S, T, N] channel grids. Returns the sum over the S grids of
    R[t1, t2, d] = sum_n h[t1, n + Δn] h*[t2, n] with d = Δn + N - 1, shape
    [T, T, 2N - 1] complex. The caller divides by S · N (biased lag estimate,
    which keeps the block-Toeplitz covariance built from it positive
    semi-definite).

    Computed with an FFT of length >= 2N - 1, so the circular correlation equals
    the linear one: R[a, b, :] = IFFT(Σ_s FFT(h_a) · conj(FFT(h_b))).
    """
    s, t, n = h.shape
    nfft = 1 << int(math.ceil(math.log2(2 * n - 1)))
    f = torch.fft.fft(h, n=nfft, dim=-1)                      # [S, T, nfft]
    cross = torch.einsum("sak,sbk->abk", f, f.conj())         # [T, T, nfft]
    r = torch.fft.ifft(cross, dim=-1)                         # lag axis, circular
    lags = torch.arange(-(n - 1), n, device=h.device) % nfft
    return r[..., lags]


class DataCovariance:
    """R[t1, t2, Δn] = E[H(t1, n + Δn) H*(t2, n)] estimated from training grids.

    ``r [T, T, 2N - 1]`` with lag index ``Δn + N - 1``; ``N`` = ``num_sc``.
    """

    def __init__(self, r: torch.Tensor, num_sc: int):
        self.r = r            # [T, T, 2N-1]
        self.num_sc = num_sc

    def at(self, t1, t2, dn):
        """Broadcast lookup; lags outside the band are zero."""
        n = self.num_sc
        idx = dn + n - 1
        valid = (idx >= 0) & (idx < 2 * n - 1)
        out = self.r[t1, t2, idx.clamp(0, 2 * n - 2)]
        return torch.where(valid, out, torch.zeros_like(out))


def lmmse_matrices(cov: DataCovariance, dmrs_syms, num_blocks: int, spacing: int, comb: int,
                   num_sym: int, num_sc: int, device):
    """R_xx [L, L] and R_hx [T*N, L] for x = despread pilot blocks (average of
    the two pilots at 4k + c and 4k + c + 2 on each DMRS symbol).

    Here ``L = len(dmrs_syms) · num_blocks`` is the number of observations
    (``D·M``), ordered DMRS-symbol-major; the grid ``h`` is ordered
    symbol-major (``t · N + n``). With ``x = (h[a] + h[b]) / 2``:

        R_xx[i, j] = 1/4 · Σ_{a, b} R[t_i, t_j, a_i - b_j]
        R_hx[q, j] = 1/2 · Σ_b R[t_q, t_j, n_q - b_j]

    where ``a, b`` run over the two pilot subcarriers of a block.
    """
    d = torch.as_tensor(dmrs_syms, device=device)
    k = torch.arange(num_blocks, device=device)
    pilot_sc = [spacing * k + comb, spacing * k + comb + 2]   # two pilots per block
    nd = len(dmrs_syms)
    # x index = (d, k)
    t_x = d.repeat_interleave(num_blocks)                      # [L]
    rxx = 0
    for a in pilot_sc:
        for b in pilot_sc:
            pa = a.repeat(nd)
            pb = b.repeat(nd)
            rxx = rxx + cov.at(t_x[:, None], t_x[None, :], pa[:, None] - pb[None, :])
    rxx = rxx / 4.0
    t_h = torch.arange(num_sym, device=device).repeat_interleave(num_sc)   # [T*N]
    n_h = torch.arange(num_sc, device=device).repeat(num_sym)
    rhx = 0
    for b in pilot_sc:
        pb = b.repeat(nd)
        rhx = rhx + cov.at(t_h[:, None], t_x[None, :], n_h[:, None] - pb[None, :])
    rhx = rhx / 2.0
    return rxx, rhx


def psd_clip(r: torch.Tensor) -> torch.Tensor:
    """Hermitian part with negative eigenvalues set to zero.

    R ← V · max(Λ, 0) · Vᴴ of (R + Rᴴ)/2: the nearest PSD matrix in Frobenius
    norm, against estimation noise in the measured covariance.
    """
    r = 0.5 * (r + r.conj().transpose(-1, -2))
    ev, vec = torch.linalg.eigh(r)
    return (vec * ev.clamp(min=0.0).to(vec.dtype)[..., None, :]) @ vec.conj().transpose(-1, -2)


class DataLMMSEEstimator(BlockEstimator):
    """LMMSE with the covariance estimated from training channels.

    ``mode="2d"``: joint time-frequency filter from all DMRS blocks to the
    whole slot. ``mode="1d"``: per DMRS symbol frequency-only filter (A-MMSE
    paper eq. 9) followed by linear interpolation over time.

    ``W = R_hx (R_xx + var · I)^-1`` with ``var`` the despread LS noise of the
    slot; filters are cached per (comb, var rounded to 0.1 dB, device). The
    error variance is analytic, ``mean diag(R_hh - W R_hxᴴ)``; in 1D mode it
    covers the frequency filter only, not the time interpolation.
    """

    def __init__(self, *args, model_dir=DEFAULT_MODEL_DIR, mode: str = "2d", **kwargs):
        super().__init__(*args, **kwargs)
        stats = torch.load(Path(model_dir) / "data_cov.pt", map_location="cpu", weights_only=False)
        r = stats["r"]
        # The stored lags cover ±(n_train - 1); keep the central ±(F - 1).
        n_train = r.shape[-1] // 2 + 1
        if self.num_sc > n_train:
            raise ValueError(f"covariance trained for {n_train} subcarriers, need {self.num_sc}")
        mid = n_train - 1
        r = r[..., mid - (self.num_sc - 1): mid + self.num_sc]
        if mode == "1d":
            # frequency correlation only: average the per-symbol autocorrelation
            rf = torch.stack([r[i, i] for i in range(r.shape[0])]).mean(dim=0)
            r = rf.reshape(1, 1, -1).expand(self.num_sym, self.num_sym, -1).clone()
        self.mode = mode
        self.cov_cpu = r
        self._cache: dict = {}

    def _filters(self, comb: int, var: float, device):
        key = (comb, round(10 * math.log10(max(var, 1e-30)), 1), str(device))
        if key not in self._cache:
            cov = DataCovariance(self.cov_cpu.to(device), self.num_sc)
            if self.mode == "2d":
                # All D·M blocks of the slot -> all T·F REs. err = mean power
                # R[t, t, 0] minus the mean of Re(Σ_j W[q, j] conj(R_hx[q, j])).
                rxx, rhx = lmmse_matrices(cov, self.dmrs_syms, self.num_blocks, self.block_spacing,
                                          comb, self.num_sym, self.num_sc, device)
                rxx = psd_clip(rxx)
                eye = torch.eye(rxx.shape[0], device=device, dtype=rxx.dtype)
                w = torch.linalg.solve((rxx + var * eye).T, rhx.T).T    # rhx (rxx + var I)^-1, [T*N, L]
                err = (cov.r[torch.arange(self.num_sym), torch.arange(self.num_sym), self.num_sc - 1].real.mean()
                       - (w * rhx.conj()).sum(-1).real.mean())
            else:
                # One DMRS symbol: M blocks -> F subcarriers, the same filter on
                # every DMRS symbol.
                rxx, rhx = lmmse_matrices(cov, [0], self.num_blocks, self.block_spacing,
                                          comb, 1, self.num_sc, device)
                rxx = psd_clip(rxx)
                eye = torch.eye(rxx.shape[0], device=device, dtype=rxx.dtype)
                w = torch.linalg.solve((rxx + var * eye).T, rhx.T).T    # [N, M]
                err = cov.r[0, 0, self.num_sc - 1].real - (w * rhx.conj()).sum(-1).real.mean()
            self._cache[key] = (w, float(err.clamp(min=1e-9)))
        return self._cache[key]

    def process(self, h_blk, var):
        b = h_blk.shape[0]
        outs, errs = [], []
        for i in range(b):  # noise level is per slot; W is cached per level
            v = float(var[i])

            def apply(x, comb):
                # x [1, 1, RX, D, M] of one (UE, layer).
                w, _ = self._filters(comb, v, x.device)
                if self.mode == "2d":
                    flat = x.reshape(*x.shape[:-2], -1)                       # [.., Nd*M]
                    return (flat @ w.T).reshape(*x.shape[:-2], self.num_sym, self.num_sc)
                return torch.einsum("nm,...dm->...dn", w, x)                  # [.., Nd, N]

            h = self.per_stream(h_blk[i: i + 1], apply)
            if self.mode == "1d":
                h = self.interp_time(h)
            outs.append(h)
            # The error variance of the slot is taken from the comb of (UE 0, layer 0).
            errs.append(self._filters(int(self.comb[0, 0]), v, h_blk.device)[1])
        h_hat = torch.cat(outs, dim=0)
        err = torch.as_tensor(errs, device=h_hat.device, dtype=torch.float32).reshape(-1, 1, 1, 1, 1, 1, 1)
        return h_hat, torch.broadcast_to(err, h_hat.shape).contiguous()


# --------------------------------------------------------------------------- #
# A-MMSE: two-stage Attention encoder that learns the linear filter
# --------------------------------------------------------------------------- #
#
# The network maps the noisy pilots of one chunk to a linear filter W
# [T·Fc, D·Mc] (the estimate is then W x). In training the per-input filters
# are averaged into one fixed W per (comb, SNR) (paper Sec. IV-B3), so at run
# time only the stored matrices are used, not the network. RA-A-MMSE stores
# W U Vᵀ with real U, V [D·Mc, r], fitted on top of the fixed W.

class EncoderBlock(nn.Module):
    """MHA -> Add & LayerNorm -> FFN -> Add & LayerNorm.

    Post-norm Transformer encoder layer on ``[B, tokens, dim]``.
    """

    def __init__(self, dim: int, heads: int, ffn_mult: int = 2):
        super().__init__()
        self.mha = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_mult * dim), nn.GELU(), nn.Linear(ffn_mult * dim, dim))
        self.n2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.n1(x + self.mha(x, x, x, need_weights=False)[0])
        return self.n2(x + self.ffn(x))


class AMMSENet(nn.Module):
    """x_in (2L real) -> W (N*M x L complex), A-MMSE paper Sec. IV-B.

    Frequency encoder: scalar embedding to d_e = N with a learned position
    embedding, MHA with L/2 heads. Temporal encoder: projection to N*M, MHA
    with M heads. Residual FC decoder, rows split into Re / Im of W^T.

    In this docstring and the code ``L = num_pilots`` (pilot inputs of a
    chunk, ``D·Mc``), ``N = num_sc`` (``Fc``) and ``M = num_sym`` (``T``).
    Each of the 2L real inputs (Re parts, then Im parts) is one token. Token
    ``l`` ends as row ``l`` of Re(Wᵀ), token ``L + l`` as row ``l`` of
    Im(Wᵀ): column ``l`` of W is the contribution of pilot ``l`` to the
    ``T·Fc`` outputs (T-major, as ``chunk_targets``).
    """

    def __init__(self, num_pilots: int, num_sc: int, num_sym: int, dec_layers: int = 2):
        super().__init__()
        self.config = dict(num_pilots=num_pilots, num_sc=num_sc, num_sym=num_sym, dec_layers=dec_layers)
        two_l = 2 * num_pilots
        self.l = num_pilots
        self.emb = nn.Linear(1, num_sc)
        self.pos = nn.Parameter(torch.zeros(two_l, num_sc))
        nn.init.normal_(self.pos, std=0.02)
        self.freq = EncoderBlock(num_sc, max(1, num_pilots // 2))
        self.proj = nn.Linear(num_sc, num_sc * num_sym)
        self.temp = EncoderBlock(num_sc * num_sym, num_sym, ffn_mult=1)
        self.dec = nn.ModuleList([nn.Linear(num_sc * num_sym, num_sc * num_sym) for _ in range(dec_layers)])
        self.act = nn.GELU()

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        """x_in [B, 2L] -> W [B, N*M, L] complex."""
        z = self.emb(x_in.unsqueeze(-1)) + self.pos               # [B, 2L, N]
        z = self.freq(z)
        z = self.temp(self.proj(z))                               # [B, 2L, N*M]
        for lin in self.dec:
            z = z + lin(self.act(z))
        w_out = torch.complex(z[:, : self.l], z[:, self.l:])      # [B, L, N*M]
        return w_out.transpose(1, 2)


class AMMSEEstimator(BlockEstimator):
    """Fixed learned filter per 4-PRB chunk, chosen by the SNR of the slot.

    ``a_mmse.pt`` holds per comb offset a bank ``[n_snr, T·Fc, D·Mc]`` of
    filters (``w``, or ``w_ra`` for RA-A-MMSE) and an error table. The band is
    cut into ``C = M / Mc`` chunks, each chunk estimated as ``h_c = W x_c``
    with the filter trained closest to the slot SNR. The error variance comes
    from the validation table.
    """

    def __init__(self, *args, model_dir=DEFAULT_MODEL_DIR, rank_adaptive: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        ckpt = torch.load(Path(model_dir) / "a_mmse.pt", map_location="cpu", weights_only=False)
        key = "w_ra" if rank_adaptive else "w"
        self.snr_bank = np.asarray(ckpt["snr_db"], dtype=float)
        self.w = {int(c): ckpt[key][c] for c in ckpt[key]}            # [n_snr, N*M, L]
        self.chunk_blocks = int(ckpt["chunk_blocks"])
        self.chunk_sc = int(ckpt["chunk_sc"])
        if self.num_blocks % self.chunk_blocks:
            raise ValueError("number of DMRS blocks must be a multiple of the A-MMSE chunk")
        tab = ckpt["errvar_ra" if rank_adaptive else "errvar"]
        self.err_table = ErrVarTable(tab["snr_db"], tab["mse"])

    def process(self, h_blk, var):
        snr = self.snr_db_from_block_var(var)
        sel = [int(np.argmin(np.abs(self.snr_bank - float(s)))) for s in snr]
        nchunk = self.num_blocks // self.chunk_blocks
        outs = []
        for i, j in enumerate(sel):
            # Per (UE, layer): [.., D, M] -> chunks [.., C, D·Mc] (D-major, as
            # chunk_inputs) -> W -> [.., C, T, Fc] -> [.., T, F].
            def apply(x, comb, j=j):
                w = self.w[comb][j].to(x.device)                         # [chunk_sc*T, L]
                xc = x.reshape(*x.shape[:-2], x.shape[-2], nchunk, self.chunk_blocks)
                xc = xc.movedim(-2, -3).reshape(*x.shape[:-2], nchunk, -1)   # [.., C, Nd*Kb]
                hc = (xc @ w.T).reshape(*x.shape[:-2], nchunk, self.num_sym, self.chunk_sc)
                return hc.movedim(-3, -2).reshape(*x.shape[:-2], self.num_sym, self.num_sc)
            outs.append(self.per_stream(h_blk[i: i + 1], apply))
        h_hat = torch.cat(outs, dim=0)
        err = self.err_table(snr).reshape(-1, 1, 1, 1, 1, 1, 1)
        return h_hat, torch.broadcast_to(err, h_hat.shape).contiguous()


def chunk_inputs(blk: torch.Tensor, chunk_blocks: int) -> torch.Tensor:
    """[S, Nd, M] -> [S * C, Nd * Kb] (Nd-major inside a chunk).

    ``Kb = chunk_blocks`` (``Mc``), ``C = M / Kb``: the training inputs of A-MMSE.
    """
    s, nd, m = blk.shape
    c = m // chunk_blocks
    return blk.reshape(s, nd, c, chunk_blocks).permute(0, 2, 1, 3).reshape(s * c, nd * chunk_blocks)


def chunk_targets(grid: torch.Tensor, chunk_sc: int) -> torch.Tensor:
    """[S, T, N] -> [S * C, T * chunk_sc] (T-major inside a chunk).

    The true channel of every chunk, the training targets of A-MMSE.
    """
    s, t, n = grid.shape
    c = n // chunk_sc
    return grid.reshape(s, t, c, chunk_sc).permute(0, 2, 1, 3).reshape(s * c, t * chunk_sc)


def oas_shrinkage(s: torch.Tensor, n: int) -> torch.Tensor:
    """Shrinkage weight rho for (1-rho) S + rho tr(S)/p I, complex Gaussian data.

    Oracle weight minimising E||rho F + (1-rho) S - Sigma||_F^2 with the random
    target F = tr(S)/p I, using the complex-Wishart moments
    E tr S^2 = a + b/n, E tr^2 S = b + a/n (a = tr Sigma^2, b = tr^2 Sigma):

        rho* = (b/n - a/(n p)) / (a + b/n - b/p - a/(n p)),

    with a, b replaced by their unbiased estimates from S (oracle-approximating
    shrinkage in the spirit of OAS, cf. the complex-valued OAS cited by EqDeepRx).

    Args:
        s: sample covariances ``[..., p, p]`` complex, ``S = (1/n) Σ e eᴴ``.
        n: number of samples behind each ``S``.

    Returns:
        ``rho [...]`` real, clamped to [0, 1]; 1 (full shrinkage) when the
        denominator is not positive. Used by ``interference.incm_oas_covariance``.
    """
    p = s.shape[-1]
    tr = torch.diagonal(s, dim1=-2, dim2=-1).real.sum(-1)
    tr_s2 = (s * s.conj()).real.sum((-2, -1))                     # tr(S S^H) = sum |s_ij|^2 = tr(S^2)
    tr2_s = tr ** 2
    # Invert the moment equations: tr S² = a + b/n, tr² S = b + a/n.
    a = (n * n * tr_s2 - n * tr2_s) / (n * n - 1)                  # tr Sigma^2
    b = (n * n * tr2_s - n * tr_s2) / (n * n - 1)                  # tr^2 Sigma
    num = b / n - a / (n * p)
    den = a + b / n - b / p - a / (n * p)
    rho = torch.where(den > 0, num / den.clamp(min=1e-30), torch.ones_like(tr))
    return rho.clamp(0.0, 1.0)
