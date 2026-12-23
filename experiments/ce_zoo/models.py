"""Channel estimators from the 2026-11 literature survey, adapted to the nr_ul_sim
4x2 PUSCH setting (one sample = one (rx antenna, layer) slice of a slot).

Place in the uplink chain: these models replace the channel-estimation (CE) step
between the received grid and the MIMO detector. The simulator front end
(``nr_ul_sim.paper_ce.BlockEstimator.blocks``) does the LS estimate on the DMRS
resource elements and the OCC/CDM despreading (DMRS type 1: the two pilots of one
CDM group inside a 4-subcarrier block are averaged), giving one complex value per
4-subcarrier block, per DMRS symbol, per (rx antenna, layer). ``plugin.py`` cuts
that tensor into slices, ``estimate_slices`` runs a model on every slice, and the
detector receives the full-slot estimate. Training is in ``train.py``.

Common interface (shape letters: N slices, D DMRS symbols = ``nd``, M blocks per
DMRS symbol = 3 per PRB, T OFDM symbols of the slot = ``n_sym``, F = 4M subcarriers)
  input   x  [N, 2, D, M]   OCC-despread DMRS LS blocks, channel 0 = real, 1 = imag,
                            RMS-normalised per slice by ``to_input``
  output  y  [N, 2, T, F]   channel on the whole slot (real/imag, symbol, subcarrier),
                            in the same normalised units; ``estimate_slices`` undoes
                            the normalisation
Every model works for any PRB count (M multiple of 3). The learned models add their
output to a fixed linear interpolation of the input (``LSGrid``) and zero-initialise
their last layer, so an untrained network equals plain LS interpolation and training
learns only the correction.

Models (deviations from the papers are listed in each docstring)
  chea      CHEA d=16        Abdollahpour et al., arXiv 2607.16462
  chea_xl   CHEA-XL d=64     same paper
  helena    HELENA           Camelo Botero et al., arXiv 2506.13408
  swift     SwiftChannel     Lyu et al., arXiv 2605.01931 (student network, no KD/QAT)
  denoiserx EqDeepRx DenoiseNN + fixed linear interpolation, Honkala et al., arXiv 2602.11834

Classical baselines in the same interface (no weights)
  hard_window, soft_window   delay-domain windowed LS as nr_ul_sim ls_hard_window / ls_soft_window
  lmmse_exp                  frequency LMMSE with an exponential delay prior (fixed tau)

Checkpoints (written by ``train.py``) store ``class``, ``config`` and ``state_dict``;
``from_checkpoint`` rebuilds the model from them.
"""

from __future__ import annotations

import bisect
import math

import torch
import torch.nn.functional as F
from torch import nn

BLOCK_SC = 4          # subcarriers per despread DMRS block
BLOCKS_PER_PRB = 3
NUM_SYM = 14
DEFAULT_DMRS = (2, 11)


# ----------------------------------------------------------------------------- helpers
def to_input(blk: torch.Tensor):
    """Complex LS blocks [N, D, M] -> real normalised [N, 2, D, M] and RMS scale [N].

    scale = sqrt(mean over (D, M) of |blk|²), clamped at 1e-12, so every slice
    enters the network with unit mean power whatever the SNR or path gain. The
    network output is multiplied by the same scale (``estimate_slices``), and the
    training target is divided by it (``train.make_batch``).
    """
    scale = blk.reshape(len(blk), -1).abs().pow(2).mean(1).sqrt().clamp(min=1e-12)
    x = blk / scale[:, None, None]
    return torch.stack([x.real, x.imag], 1).float(), scale


def time_interp_matrix(dmrs, n_sym=NUM_SYM) -> torch.Tensor:
    """[n_sym, D] piecewise-linear interpolation/extrapolation through the DMRS symbols.

    Symbol t between DMRS symbols d_j and d_j+1 gets h(t) = (1 - a) h(d_j) + a h(d_j+1)
    with a = (t - d_j) / (d_j+1 - d_j). Symbols before the first (after the last) DMRS
    symbol use the first (last) pair with a < 0 (a > 1): linear extrapolation, which
    follows a Doppler phase rotation instead of holding the edge value. One DMRS
    symbol: constant in time. Used by ``LSGrid``, i.e. by all learned models.
    """
    d = list(dmrs)
    w = torch.zeros(n_sym, len(d))
    if len(d) == 1:
        w[:, 0] = 1.0
        return w
    for t in range(n_sym):
        j = max(0, min(len(d) - 2, bisect.bisect_right(d, t) - 1))
        a = (t - d[j]) / (d[j + 1] - d[j])
        w[t, j], w[t, j + 1] = 1 - a, a
    return w


class LSGrid(nn.Module):
    """Fixed interpolation of block LS to the slot: linear in frequency (block centres),
    linear in time through the DMRS symbols.  [B, 2, D, M] -> [B, 2, T, 4M].

    Frequency: ``F.interpolate(scale_factor=4, mode="linear", align_corners=False)``
    puts block m at subcarrier 4m + 1.5 (the geometric middle of its 4 subcarriers)
    and holds the edge values beyond the first/last centre. The despread pilot
    centroid of CDM group 0 is subcarrier 4m + 1; the learned correction absorbs
    the half-subcarrier offset. Time: ``time_interp_matrix`` (linear extrapolation
    outside the DMRS span).
    """

    def __init__(self, dmrs=DEFAULT_DMRS, n_sym=NUM_SYM):
        super().__init__()
        self.register_buffer("w", time_interp_matrix(dmrs, n_sym), persistent=False)

    def forward(self, x):
        b, c, nd, m = x.shape
        # Frequency first on every (re/im, DMRS symbol) row: [B, 2, D, M] -> [B, 2, D, 4M];
        # then time: y[t] = Σ_n w[t, n] · x[n] over the D DMRS symbols -> [B, 2, T, 4M].
        xf = F.interpolate(x.reshape(b, c * nd, m), scale_factor=BLOCK_SC, mode="linear",
                           align_corners=False).reshape(b, c, nd, m * BLOCK_SC)
        return torch.einsum("tn,bcnf->bctf", self.w, xf)


def zero_filled_grid(x, dmrs, n_sym=NUM_SYM):
    """Block LS placed on the DMRS symbols (each block value on its 4 subcarriers), zeros elsewhere.

    [B, 2, D, M] -> [B, 2, T, 4M]; the image-like input of HELENA's convolutions.
    """
    b, c, nd, m = x.shape
    g = x.new_zeros(b, c, n_sym, m * BLOCK_SC)
    g[:, :, list(dmrs), :] = x.repeat_interleave(BLOCK_SC, dim=-1)
    return g


class TBlock(nn.Module):
    """Pre-norm transformer block, optional cross-attention.

    x [S, L, d] (S sequences of L tokens) ->
      x + MHA(LN(x))                      self-attention among the L tokens
      x + MHA(LN(x), LN(ctx), LN(ctx))    if ``cross``: queries from x, keys/values
                                          from ctx [S, Lc, d]
      x + FFN(LN(x))                      FFN = Linear(d, dff) GELU Linear(dff, d)
    -> [S, L, d]. No attention mask: padded tokens are attended to like the others.
    """

    def __init__(self, d, heads, dff, cross=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross = cross
        if cross:
            self.lnq, self.lnkv = nn.LayerNorm(d), nn.LayerNorm(d)
            self.catt = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))

    def forward(self, x, ctx=None):
        h = self.ln1(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        if self.cross:
            q, kv = self.lnq(x), self.lnkv(ctx)
            x = x + self.catt(q, kv, kv, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))


# ----------------------------------------------------------------------------- CHEA
class CHEA(nn.Module):
    """CHEA: multi-resolution windowed attention (arXiv 2607.16462).

    Per stage: high-resolution encoder block inside windows of `hi_win` tokens,
    low-resolution encoder block on tokens average-pooled by `pool` inside windows of
    `hi_win` pooled tokens (= pool x wider), decoder block (self-attention in the
    high-resolution window, cross-attention to the low-resolution window that contains
    it, FFN). A per-PRB linear upsampler maps the PRB's tokens to its 14 x 12 slot,
    added to the fixed LS interpolation.

    Data flow (W = ``hi_win`` = 18 tokens = 6 PRB, pool = 4, so one low-resolution
    window spans W·pool = 72 blocks = 24 PRB; Mp = M rounded up to a multiple of 72;
    Nprb = M / 3 PRBs; d = model width):
      token      one 4-subcarrier block, features (re, im) x D DMRS symbols plus a
                 validity flag (1 = real block, 0 = padding)          [B, Mp, 2D+1]
      embed      Linear(2D+1 -> d)                                    [B, Mp, d]
      stage s    (odd s: tokens cyclically rolled by W/2 first, so window borders move
                 and information crosses the previous borders; rolled back after)
        hi       TBlock on Mp/W windows of W tokens + learned position pos_hi
                                                                      [B·Mp/W, W, d]
        lo       avg-pool by 4 along the band, TBlock on Mp/72 windows of W pooled
                 tokens + pos_lo; every pooled token summarises 4 blocks (2 MHz at
                 30 kHz SCS), so a window sees 24 PRB of context  [B·Mp/72, W, d]
        dec      TBlock with cross-attention: each high-resolution window queries
                 the low-resolution window that contains it        [B·Mp/W, W, d]
      ln_out     LayerNorm, padding dropped                           [B, M, d]
      up         the 3 tokens of one PRB concatenated, Linear(3d -> 2·T·12) gives that
                 PRB's real/imag correction on its 12 subcarriers x T symbols
                                                                      [B, 2, T, 4M]
      output     LSGrid(x) + correction                               [B, 2, T, 4M]

    Deviations: token = one 4-subcarrier DMRS block with both DMRS symbols (paper: 3
    subcarriers), so 6 PRB = 18 tokens (paper 24); heads d/8; odd stages use windows
    shifted by half a window (paper: not stated); zero padding to whole low-res windows
    plus a validity feature; residual over LS interpolation.
    """

    def __init__(self, d=16, stages=2, heads=None, dff=None, hi_win=18, pool=4,
                 nd=2, dmrs=DEFAULT_DMRS, shift=True, n_sym=NUM_SYM):
        super().__init__()
        heads = heads or max(1, d // 8)
        dff = dff or 2 * d
        self.config = dict(d=d, stages=stages, heads=heads, dff=dff, hi_win=hi_win, pool=pool,
                           nd=nd, dmrs=tuple(dmrs), shift=shift, n_sym=n_sym)
        self.n_sym = n_sym
        self.hi_win, self.pool, self.shift = hi_win, pool, shift
        self.lo_span = hi_win * pool                                  # blocks per low-res window
        self.embed = nn.Linear(2 * nd + 1, d)
        self.pos_hi = nn.Parameter(torch.zeros(hi_win, d))
        self.pos_lo = nn.Parameter(torch.zeros(hi_win, d))
        nn.init.normal_(self.pos_hi, std=0.02)
        nn.init.normal_(self.pos_lo, std=0.02)
        self.hi = nn.ModuleList(TBlock(d, heads, dff) for _ in range(stages))
        self.lo = nn.ModuleList(TBlock(d, heads, dff) for _ in range(stages))
        self.dec = nn.ModuleList(TBlock(d, heads, dff, cross=True) for _ in range(stages))
        self.ln_out = nn.LayerNorm(d)
        # Zero-initialised: the untrained model returns the LS interpolation.
        self.up = nn.Linear(BLOCKS_PER_PRB * d, 2 * n_sym * BLOCKS_PER_PRB * BLOCK_SC)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.ls = LSGrid(dmrs, n_sym)

    def forward(self, x):
        b, _, nd, m = x.shape
        base = self.ls(x)                                              # [B, 2, T, 4M]
        # Tokens: one per block, features (re d0..d(D-1), im d0..d(D-1), valid). The band
        # is zero-padded to Mp blocks (whole low-resolution windows); padded tokens have
        # valid = 0, which is the only way the attention can tell them apart.
        mp = math.ceil(m / self.lo_span) * self.lo_span
        tok = torch.cat([x.reshape(b, 2 * nd, m), x.new_ones(b, 1, m)], 1)
        tok = F.pad(tok, (0, mp - m)).transpose(1, 2)                 # [B, Mp, 2D+1]
        h = self.embed(tok)                                            # [B, Mp, d]
        nw, nl = mp // self.hi_win, mp // self.lo_span
        for s, (hi, lo, dec) in enumerate(zip(self.hi, self.lo, self.dec)):
            # Shifted windows on odd stages. The roll is cyclic over the padded band,
            # so the last shifted window joins the band end, the padding and the band start.
            sh = (self.hi_win // 2) if (self.shift and s % 2 == 1) else 0
            if sh:
                h = torch.roll(h, -sh, dims=1)
            # High resolution: self-attention inside each window of W neighbouring blocks.
            hw = h.reshape(b * nw, self.hi_win, -1) + self.pos_hi
            hw = hi(hw)                                                # [B·nw, W, d]
            # Low resolution: average 4 neighbouring tokens over the whole band, then
            # self-attention inside windows of W pooled tokens (4x the bandwidth).
            l = F.avg_pool1d(hw.reshape(b, mp, -1).transpose(1, 2), self.pool).transpose(1, 2)
            lw = lo(l.reshape(b * nl, self.hi_win, -1) + self.pos_lo)        # [B*nl, hi_win, d]
            # Context of each high-resolution window: the low-resolution window covering
            # it. nl·pool == nw, so repeating every low window `pool` times aligns them.
            ctx = lw.reshape(b, nl, self.hi_win, -1).repeat_interleave(self.pool, dim=1)
            hw = dec(hw, ctx.reshape(b * nw, self.hi_win, -1))         # [B·nw, W, d]
            h = hw.reshape(b, mp, -1)
            if sh:
                h = torch.roll(h, sh, dims=1)
        h = self.ln_out(h[:, :m])                                      # [B, M, d]
        # Per-PRB upsampler: the 3 tokens of a PRB -> its 2 x T x 12 correction, then
        # PRBs and their 12 subcarriers are merged into the subcarrier axis.
        p = m // BLOCKS_PER_PRB
        u = self.up(h.reshape(b, p, -1))                               # [B, Nprb, 2*14*12]
        u = u.reshape(b, p, 2, self.n_sym, BLOCKS_PER_PRB * BLOCK_SC).permute(0, 2, 3, 1, 4)
        return base + u.reshape(b, 2, self.n_sym, m * BLOCK_SC)


def chea_xl(**kw):
    """CHEA-XL: CHEA with model width d = 64 (heads 8, FFN 128)."""
    return CHEA(d=64, **kw)


# ----------------------------------------------------------------------------- HELENA
class SE(nn.Module):
    """Squeeze-and-excitation over tokens: x [B, L, d] * sigmoid(MLP(mean over L of x)).

    The squeeze averages the L tokens (PRBs); the excitation MLP d -> d/r -> d gives one
    gate in (0, 1) per feature, shared by all tokens of the sample.
    """

    def __init__(self, d, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d, d // r), nn.ReLU(), nn.Linear(d // r, d), nn.Sigmoid())

    def forward(self, x):                                              # [B, L, d]
        return x * self.fc(x.mean(1, keepdim=True))


class HELENA(nn.Module):
    """HELENA (arXiv 2506.13408): two Conv2D+ReLU on the zero-filled LS grid (kernels
    12x2 and 6x7 in subcarrier x symbol), dropout 0.1, per-PRB patches (12 subcarriers x
    14 symbols) embedded to d=64, 4-head self-attention over PRB tokens + LayerNorm,
    squeeze-and-excitation (r=4), linear head per PRB, global residual.

    Data flow (Nprb = M / 3 PRBs):
      grid     ``zero_filled_grid``: block values on the DMRS symbols, zeros elsewhere
                                                                      [B, 2, T, 4M]
      conv1    Conv2d(2 -> c1, kernel 2 symbols x 12 subcarriers), ReLU [B, c1, T, 4M]
      conv2    Conv2d(c1 -> c2, kernel 7 symbols x 6 subcarriers), ReLU, dropout;
               the 7-symbol kernel spreads the DMRS rows over the slot [B, c2, T, 4M]
      patches  one token per PRB: its c2 x T x 12 features flattened  [B, Nprb, c2·T·12]
      embed    Linear(c2·T·12 -> d)                                   [B, Nprb, d]
      att      post-norm self-attention over all PRBs of the band, LN(t + MHA(t));
               no positional encoding, so PRB order is known only through the
               convolution features                                   [B, Nprb, d]
      se       ``SE`` gates                                           [B, Nprb, d]
      head     Linear(d -> 2·T·12), zero-initialised, back to the grid [B, 2, T, 4M]
      output   LSGrid(x) + correction                                 [B, 2, T, 4M]

    Deviations: conv widths 16 and 8 (paper: not stated; gives ~0.13M params vs 0.116M);
    the global residual is the fixed LS interpolation instead of the zero-filled input.
    """

    def __init__(self, d=64, heads=4, c1=16, c2=8, dropout=0.1, nd=2, dmrs=DEFAULT_DMRS, n_sym=NUM_SYM):
        super().__init__()
        self.config = dict(d=d, heads=heads, c1=c1, c2=c2, dropout=dropout, nd=nd, dmrs=tuple(dmrs), n_sym=n_sym)
        self.n_sym = n_sym
        self.dmrs = tuple(dmrs)
        self.conv1 = nn.Conv2d(2, c1, (2, 12), padding="same")
        self.conv2 = nn.Conv2d(c1, c2, (7, 6), padding="same")
        self.drop = nn.Dropout(dropout)
        self.psc = BLOCKS_PER_PRB * BLOCK_SC
        self.embed = nn.Linear(c2 * n_sym * self.psc, d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.se = SE(d)
        self.head = nn.Linear(d, 2 * n_sym * self.psc)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.ls = LSGrid(dmrs, n_sym)

    def forward(self, x):
        b, _, nd, m = x.shape
        base = self.ls(x)                                              # [B, 2, T, 4M]
        g = zero_filled_grid(x, self.dmrs, self.n_sym)                 # [B, 2, T, 4M]
        f = self.drop(F.relu(self.conv2(F.relu(self.conv1(g)))))       # [B, c2, T, 4M]
        # Cut the subcarrier axis into PRBs and make each PRB's features one token.
        p = m // BLOCKS_PER_PRB
        t = f.reshape(b, f.shape[1], self.n_sym, p, self.psc).permute(0, 3, 1, 2, 4).reshape(b, p, -1)
        t = self.embed(t)                                              # [B, Nprb, d]
        t = self.ln(t + self.att(t, t, t, need_weights=False)[0])
        t = self.se(t)
        u = self.head(t).reshape(b, p, 2, self.n_sym, self.psc).permute(0, 2, 3, 1, 4)
        return base + u.reshape(b, 2, self.n_sym, m * BLOCK_SC)


# ----------------------------------------------------------------------------- SwiftChannel
class SPAB(nn.Module):
    """Parameter-free attention block: y = (c3 + x) * (sigmoid(c3) - 0.5).

    o = c3(ReLU(c2(ReLU(c1(x))))) with three Conv1d(c -> c, k) along the block axis;
    the gate sigmoid(o) - 0.5 lies in (-0.5, 0.5) and needs no extra weights, it is
    computed from the block's own output. [B, c, M] -> [B, c, M].
    """

    def __init__(self, c, k=3):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, k, padding=k // 2)
        self.c2 = nn.Conv1d(c, c, k, padding=k // 2)
        self.c3 = nn.Conv1d(c, c, k, padding=k // 2)

    def forward(self, x):
        o = self.c3(F.relu(self.c2(F.relu(self.c1(x)))))
        return (o + x) * (torch.sigmoid(o) - 0.5)


class SwiftChannel(nn.Module):
    """SwiftChannel student (arXiv 2605.01931): conv to 12 channels, 4 SPABs, conv +
    pixel shuffle x4 upscaling, ~8k params.

    Data flow (1D convolutions along the M blocks, kernel k = 3):
      entry    Conv1d(2D -> c): input channels are (re, im) x D DMRS symbols
                                                                      [B, c, M]
      blocks   4 ``SPAB`` in sequence plus a skip around all of them  [B, c, M]
      tail     Conv1d(c -> 2·T·4), zero-initialised: for every block, the real/imag
               correction of its 4 subcarriers on all T symbols       [B, 2·T·4, M]
      shuffle  1D pixel shuffle: channel j of block m goes to subcarrier 4m + j
                                                                      [B, 2, T, 4M]
      output   LSGrid(x) + correction                                 [B, 2, T, 4M]

    Deviations: the paper upsamples a 2D (subcarrier x antenna) SRS grid; here each
    (rx antenna, layer) slice is processed alone, so the network is 1D over DMRS blocks
    with (re/im x DMRS symbol) as input channels and (re/im x 14 symbols) x 4 output
    channels shuffled to subcarriers; residual over LS interpolation; no distillation,
    re-parameterisation or QAT (training recipe only).
    """

    def __init__(self, c=12, n_blocks=4, k=3, nd=2, dmrs=DEFAULT_DMRS, n_sym=NUM_SYM):
        super().__init__()
        self.config = dict(c=c, n_blocks=n_blocks, k=k, nd=nd, dmrs=tuple(dmrs), n_sym=n_sym)
        self.n_sym = n_sym
        self.entry = nn.Conv1d(2 * nd, c, k, padding=k // 2)
        self.blocks = nn.Sequential(*(SPAB(c, k) for _ in range(n_blocks)))
        self.tail = nn.Conv1d(c, 2 * n_sym * BLOCK_SC, k, padding=k // 2)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)
        self.ls = LSGrid(dmrs, n_sym)

    def forward(self, x):
        b, _, nd, m = x.shape
        base = self.ls(x)                                              # [B, 2, T, 4M]
        h = self.entry(x.reshape(b, 2 * nd, m))                        # [B, c, M]
        h = self.blocks(h) + h
        u = self.tail(h).reshape(b, 2 * self.n_sym, BLOCK_SC, m)       # pixel shuffle 1D
        u = u.permute(0, 1, 3, 2).reshape(b, 2, self.n_sym, m * BLOCK_SC)
        return base + u


# ----------------------------------------------------------------------------- EqDeepRx DenoiseNN
class SepRes(nn.Module):
    """Residual block of two depthwise-separable (1 x k) convs along frequency, then a
    symbol mixer (learned Nd x Nd mixing per channel, zero-initialised residual).

    x + pw2(dw2(ReLU(pw1(dw1(ReLU(x))))))   dw = depthwise (1 x k) conv along the blocks,
                                            pw = 1x1 conv mixing the c channels
    x + Σ_j mix[c, i, j] · x[c, j]          per-channel D x D mix across DMRS symbols
                                            (time filtering), identity at init
    [B, c, D, M'] -> [B, c, D, M'] for any block count M'.
    """

    def __init__(self, c, nd, k=13):
        super().__init__()
        self.dw1 = nn.Conv2d(c, c, (1, k), padding=(0, k // 2), groups=c)
        self.pw1 = nn.Conv2d(c, c, 1)
        self.dw2 = nn.Conv2d(c, c, (1, k), padding=(0, k // 2), groups=c)
        self.pw2 = nn.Conv2d(c, c, 1)
        self.mix = nn.Parameter(torch.zeros(c, nd, nd))

    def forward(self, x):                                              # [B, C, Nd, M]
        x = x + self.pw2(self.dw2(F.relu(self.pw1(self.dw1(F.relu(x))))))
        return x + torch.einsum("cij,bcjm->bcim", self.mix, x)


class DenoiseRx(nn.Module):
    """EqDeepRx DenoiseNN (arXiv 2602.11834): ResNet on the pilot positions of each
    RX-TX pair, filters [64, 64, 64, 2], subsampling 1, 4, 2, 1, 13x1 kernels along
    frequency, 1x1 symbol mixer after each block; the denoised pilots are then
    interpolated by the fixed linear LS interpolator (as in the paper's receiver).

    Unlike the other learned models the residual is on the pilots, not on the grid:
    the network outputs denoised block values, and ``LSGrid`` is the only path to
    the full slot. Data flow (Mp = M rounded up to a multiple of 8):
      pad      replicate the last block up to Mp                      [B, 2, D, Mp]
      entry    1x1 Conv2d(2 -> c)                                     [B, c, D, Mp]
      b1       ``SepRes`` at full resolution                          [B, c, D, Mp]
      b2       avg-pool 4 along frequency, SepRes                     [B, c, D, Mp/4]
      b3       avg-pool 2 more, SepRes (each tap spans 8 blocks = 32 subcarriers)
                                                                      [B, c, D, Mp/8]
      b4       bilinear upsampling of b3 and b2 to Mp, added to b1, SepRes
                                                                      [B, c, D, Mp]
      out      1x1 Conv2d(c -> 2), zero-initialised, added to the input blocks, crop
                                                                      [B, 2, D, M]
      output   LSGrid(denoised blocks)                                [B, 2, T, 4M]

    Deviations: depthwise-separable convs (paper: not stated) to keep the parameter
    budget small; the 1/8-resolution path is upsampled back and added to the full-resolution
    features before the 2-channel output (U-Net style skip).
    """

    def __init__(self, c=64, k=13, nd=2, dmrs=DEFAULT_DMRS, n_sym=NUM_SYM):
        super().__init__()
        self.config = dict(c=c, k=k, nd=nd, dmrs=tuple(dmrs), n_sym=n_sym)
        self.entry = nn.Conv2d(2, c, 1)
        self.b1 = SepRes(c, nd, k)          # full resolution
        self.b2 = SepRes(c, nd, k)          # 1/4
        self.b3 = SepRes(c, nd, k)          # 1/8
        self.b4 = SepRes(c, nd, k)          # back at full resolution
        self.out = nn.Conv2d(c, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.ls = LSGrid(dmrs, n_sym)

    def forward(self, x):
        b, _, nd, m = x.shape
        mp = math.ceil(m / 8) * 8
        xp = F.pad(x, (0, mp - m, 0, 0), mode="replicate") if mp > m else x
        h1 = self.b1(self.entry(xp))
        h2 = self.b2(F.avg_pool2d(h1, (1, 4)))
        h3 = self.b3(F.avg_pool2d(h2, (1, 2)))
        up = F.interpolate(h3, size=(nd, mp), mode="bilinear", align_corners=False)
        up = up + F.interpolate(h2, size=(nd, mp), mode="bilinear", align_corners=False)
        h4 = self.b4(h1 + up)
        den = (xp + self.out(h4))[..., :m]                             # [B, 2, D, M]
        return self.ls(den)


def time_weights(dmrs, n_sym) -> torch.Tensor:
    """[n_sym, D] weights: linear in time between the DMRS symbols, held outside them.

    Same as the ``_time_w`` of ``nr_ul_sim/windowed_ce.py`` (time_interp="linear"):
    unlike ``time_interp_matrix`` the edge DMRS symbol is held constant before the
    first and after the last DMRS symbol (no extrapolation). Used by the classical
    baselines ``DelayWindow`` and ``LmmseExp``.
    """
    d = list(dmrs)
    w = torch.zeros(n_sym, len(d))
    for t in range(n_sym):
        if len(d) == 1 or t <= d[0]:
            w[t, 0] = 1.0
        elif t >= d[-1]:
            w[t, -1] = 1.0
        else:
            j = bisect.bisect_right(d, t) - 1
            a = (t - d[j]) / (d[j + 1] - d[j])
            w[t, j], w[t, j + 1] = 1 - a, a
    return w


class DelayWindow(nn.Module):
    """Delay-domain windowed LS, the ``ls_hard_window`` / ``ls_soft_window`` estimators of
    ``nr_ul_sim/windowed_ce.py`` on one (rx antenna, layer) slice; no trainable weights.

    Per DMRS symbol the M block values go to the delay domain (M-point IDFT), are
    weighted per tap, and come back on all 4M subcarriers (zero-padded 4M-point DFT,
    block value on subcarrier 4m + ``centre``), then linear in time through the DMRS
    symbols, held constant outside them. Tap spacing 1 / (4M * scs); the window keeps
    taps in [-neg_us, +pos_us].

    Delay domain: taps[k] = (1/M) Σ_m h[m] · e^{+j2πkm/M}. A path at delay τ makes
    h[m] ∝ e^{-j2π·4m·scs·τ}, so it appears at tap k = τ / (1 / (4M·scs)); taps
    0 .. ceil(M/2)-1 are positive delays, the wrapped end M - neg .. M-1 negative
    delays (leakage of a fractional-delay first path, timing offsets). The DFT back
    evaluates the same tap sum on the 4x finer subcarrier grid, which is exact for a
    channel whose taps lie in the kept window.

    hard   gain 1 inside the window, 0 outside.
    soft   per-tap Wiener gain max(P_k - a s2, 0) / P_k, P_k the tap power averaged over
           the DMRS symbols, s2 the median tap power outside the window (Wilson-Hilferty
           corrected), a = ``threshold``.

    Difference from nr_ul_sim: there the tap power is also averaged over the receive
    antennas and s2 is bounded below by the LS error variance / M. Here each slice is
    estimated alone (the zoo interface) from normalised input, so only the
    outside-window median sets s2.

    In particular the soft mode has no thermal lower bound on its noise floor: the
    input carries no noise variance (``to_input`` removes the scale, and the zoo
    interface does not pass N0), so nothing like ``soft_noise_mode="thermal"`` or the
    ``max(err_var / M, median)`` of nr_ul_sim exists here. When the window leaves
    fewer than 8 outside taps (small M), s2 = 0 and the soft gain is 1 on every tap
    with nonzero power, i.e. no denoising at all (e.g. 4 PRB: M = 12, 6 kept taps).
    Otherwise s2 depends on the outside taps alone: channel energy leaking there
    (fractional delays, timing offsets) raises it, and nothing keeps it from falling
    below the LS noise level, which nr_ul_sim's floor err_var / M would prevent.
    """

    def __init__(self, mode="soft", pos_us=3.0, neg_us=1.0, threshold=1.5, within_window=False,
                 scs_khz=30.0, centre=1, nd=2, dmrs=DEFAULT_DMRS, n_sym=NUM_SYM):
        super().__init__()
        if mode not in ("hard", "soft"):
            raise ValueError("mode must be 'hard' or 'soft'")
        self.config = dict(mode=mode, pos_us=pos_us, neg_us=neg_us, threshold=threshold,
                           within_window=within_window, scs_khz=scs_khz, centre=centre,
                           nd=nd, dmrs=tuple(dmrs), n_sym=n_sym)
        self.mode, self.threshold, self.within = mode, float(threshold), bool(within_window)
        self.pos_s, self.neg_s, self.scs = pos_us * 1e-6, neg_us * 1e-6, scs_khz * 1e3
        self.centre = int(centre)
        self.register_buffer("w", time_weights(dmrs, n_sym), persistent=False)

    def window(self, m, device):
        """[M] 0/1 mask of kept taps: 0 .. pos (positive delays) and M-neg .. M-1 (negative).

        pos = floor(pos_us / tap), neg = floor(neg_us / tap), tap = 1 / (4M · scs),
        clamped so the two parts never overlap (pos < ceil(M/2), neg <= M - ceil(M/2)).
        The 1e-9 guards against a floor just below an integer. Same rule as nr_ul_sim.
        """
        n = BLOCK_SC * m
        tap = 1.0 / (n * self.scs)
        half = (m + 1) // 2
        pos = max(0, min(int(math.floor(self.pos_s / tap + 1e-9)), half - 1))
        neg = max(0, min(int(math.floor(self.neg_s / tap + 1e-9)), m - half))
        win = torch.zeros(m, device=device)
        win[:pos + 1] = 1.0
        if neg:
            win[m - neg:] = 1.0
        return win

    def forward(self, x):
        b, _, nd, m = x.shape
        n = BLOCK_SC * m
        h = torch.complex(x[:, 0].float(), x[:, 1].float())                 # [B, Nd, M]
        taps = torch.fft.ifft(h, dim=-1)                                     # [B, D, M]
        win = self.window(m, x.device)
        if self.mode == "hard":
            gain = win.expand(b, 1, m)
        else:
            # Soft: tap power averaged over the D DMRS symbols, P_k = mean_d |taps[d, k]|².
            # Noise power per tap s2 = median of P_k over the outside-window taps (the
            # median ignores a few leaking channel taps). P_k is a mean of D exponential
            # variables (Gamma(D)), whose median is below its mean; Wilson-Hilferty:
            # median ≈ mean · (1 - 1/(9D))³, so dividing by that factor estimates the mean.
            power = taps.abs().square().mean(1, keepdim=True)              # [B, 1, M]
            out = win == 0
            if int(out.sum()) >= 8:
                corr = (1.0 - 1.0 / (9.0 * nd)) ** 3
                s2 = power[..., out].quantile(0.5, dim=-1, keepdim=True) / corr
            else:
                s2 = torch.zeros_like(power[..., :1])
            # Wiener-like gain g_k = clamp((P_k - a·s2) / P_k, 0, 1): P_k - s2 estimates
            # the channel power of tap k; a > 1 also removes noise taps whose sample power
            # exceeds the mean. No thermal lower bound on s2 (see the class docstring).
            gain = ((power - self.threshold * s2) / power.clamp(min=1e-30)).clamp(0.0, 1.0)
            if self.within:
                gain = gain * win
        taps = taps * gain
        # Back to all 4M subcarriers: tap k goes to index k (positive delays) or
        # 4M - (M - k) (negative delays) of a zero vector, then a 4M-point DFT, so
        # g[4m] = h_windowed[m]. The roll by `centre` puts block m on subcarrier
        # 4m + centre (pilot centroid 4m + 1 for CDM group 0).
        k = torch.arange(m, device=x.device)
        half = (m + 1) // 2
        idx = torch.where(k < half, k, n - (m - k))
        padded = taps.new_zeros(b, nd, n)
        padded[..., idx] = taps
        g = torch.roll(torch.fft.fft(padded, dim=-1), shifts=self.centre, dims=-1)   # [B, Nd, N]
        # Time: y[t] = Σ_d w[t, d] · g[d], held constant outside the DMRS span.
        y = torch.einsum("tn,bnf->btf", self.w.to(g.real.dtype).to(torch.complex64), g)
        return torch.stack([y.real, y.imag], 1)                              # [B, 2, T, 4M]


class LmmseExp(nn.Module):
    """Frequency-domain LMMSE with an exponential power-delay-profile prior, the
    ``lmmse_exp`` idea of ``nr_ul_sim`` on one (rx antenna, layer) slice; no weights.

    Each DMRS symbol is interpolated from its M block values to all 4M subcarriers with
    W = R_fp (R_pp + s2 I)^-1, R(df) = 1 / (1 + j 2 pi df scs tau), then linear in time as
    ``DelayWindow``. The noise-to-signal ratio s2 comes from the slice itself (second
    differences of neighbouring blocks), since the zoo input carries no noise level.

    Prior: an exponential power-delay profile p(t) = e^{-t/τ} / τ, t >= 0, has the
    frequency correlation R(Δf) = ∫ p(t) e^{-j2πΔf t} dt = 1 / (1 + j2πΔf τ), with Δf =
    df · scs and df in subcarriers. R(0) = 1, so s2 is a noise-to-signal power ratio.
    R_pp [M, M] correlates the block positions 4m + centre, R_fp [4M, M] all subcarriers
    with the block positions.

    Noise estimate: the second difference e[m] = h[m] - (h[m-1] + h[m+1]) / 2 nearly
    cancels a smooth channel and leaves 1.5 times the white-noise variance
    (1 + 1/4 + 1/4), so noise = mean |e|² / 1.5, signal = mean |h|² - noise, and
    s2 = noise / signal clamped at 1e-4 (an SNR cap of 40 dB). Channel curvature
    within 8 subcarriers is counted as noise, so s2 is overestimated for large delay
    spread.

    derotate=True first removes the mean delay (block-to-block phase slope) and puts it
    back afterwards; the over-the-air replay used that with tau = 100 ns to undo the
    receiver's early FFT window. In simulation (ideal timing) it hurts: the centred channel
    has energy at negative delays, which the causal prior suppresses.

    Difference from nr_ul_sim: there the prior delay spread is the scenario's (CDL) or
    1 us (UMi/UMa), the noise variance is known, and time uses a Jakes covariance. Here
    the slice does not say which channel it came from, so tau is fixed.
    """

    def __init__(self, tau_ns=300.0, derotate=False, scs_khz=30.0, centre=1, nd=2, dmrs=DEFAULT_DMRS,
                 n_sym=NUM_SYM):
        super().__init__()
        self.config = dict(tau_ns=tau_ns, derotate=derotate, scs_khz=scs_khz, centre=centre, nd=nd,
                           dmrs=tuple(dmrs), n_sym=n_sym)
        self.tau, self.scs, self.centre = tau_ns * 1e-9, scs_khz * 1e3, int(centre)
        self.derotate = bool(derotate)
        self.register_buffer("w", time_weights(dmrs, n_sym), persistent=False)
        self._cache = {}

    def _prior(self, m, device):
        """Eigendecomposition of the prior for M blocks, cached per (M, device).

        R_pp = U Λ Uᴴ (Hermitian, R(-x) = conj(R(x))), computed in float64. Returns
        Λ [M] (clamped at 0), U [M, M], R_fp U [4M, M], the block positions [M] and the
        subcarrier indices [4M]. Then W y = (R_fp U) (Λ + s2)^-1 Uᴴ y, so one
        decomposition serves every noise level.
        """
        key = (m, str(device))
        if key not in self._cache:
            pos = torch.arange(m, dtype=torch.float64) * BLOCK_SC + self.centre
            k = torch.arange(BLOCK_SC * m, dtype=torch.float64)

            def r(df):
                return 1.0 / (1.0 + 2j * math.pi * df * self.scs * self.tau)

            lam, u = torch.linalg.eigh(r(pos[:, None] - pos[None, :]))
            rfu = r(k[:, None] - pos[None, :]) @ u
            self._cache[key] = (lam.clamp(min=0).float().to(device), u.to(torch.complex64).to(device),
                                rfu.to(torch.complex64).to(device), pos.float().to(device),
                                k.float().to(device))
        return self._cache[key]

    def forward(self, x):
        b, _, nd, m = x.shape
        h = torch.complex(x[:, 0].float(), x[:, 1].float())                 # [B, Nd, M]
        lam, u, rfu, pos, k = self._prior(m, x.device)
        if self.derotate:
            # Mean-delay derotation: the lag-1 block correlation Σ h[m+1] conj(h[m]) has
            # phase -2π·4·scs·τ_mean; divided by 4 it is the phase slope per subcarrier.
            # Multiplying by e^{-j·slope·pos} centres the channel at zero delay.
            slope = torch.angle((h[..., 1:] * h[..., :-1].conj()).sum((1, 2))) / BLOCK_SC   # [B]
            h = h * torch.exp(-1j * slope[:, None, None] * pos)
        # Per-slice noise-to-signal ratio from second differences (see class docstring).
        sd = h[..., 1:-1] - 0.5 * (h[..., :-2] + h[..., 2:])
        noise = sd.abs().square().mean((1, 2)) / 1.5
        p_sig = (h.abs().square().mean((1, 2)) - noise).clamp(min=1e-12)
        nvar = (noise / p_sig).clamp(min=1e-4)                              # [B]
        # LMMSE interpolation per DMRS symbol: c = (Λ + s2)^-1 Uᴴ h, g = (R_fp U) c.
        c = torch.einsum("mi,bdm->bdi", u.conj(), h) / (lam[None, None] + nvar[:, None, None])
        g = torch.einsum("fi,bdi->bdf", rfu, c)                             # [B, Nd, 4M]
        if self.derotate:
            g = g * torch.exp(1j * slope[:, None, None] * k)
        y = torch.einsum("tn,bnf->btf", self.w.to(torch.complex64), g)
        return torch.stack([y.real, y.imag], 1)                              # [B, 2, T, 4M]


# ----------------------------------------------------------------------------- registry
MODELS = {
    "chea": lambda **kw: CHEA(d=16, **kw),
    "chea_xl": lambda **kw: CHEA(d=64, **kw),
    "helena": HELENA,
    "swift": SwiftChannel,
    "denoiserx": DenoiseRx,
    "hard_window": lambda **kw: DelayWindow(mode="hard", **kw),
    "soft_window": lambda **kw: DelayWindow(mode="soft", **kw),
    "lmmse_exp": LmmseExp,
}
CLASSES = {"CHEA": CHEA, "HELENA": HELENA, "SwiftChannel": SwiftChannel, "DenoiseRx": DenoiseRx,
           "DelayWindow": DelayWindow, "LmmseExp": LmmseExp}


def build(name: str, **kw) -> nn.Module:
    """New model by registry name (``MODELS``), e.g. build("chea", nd=3, dmrs=(0, 5, 10), n_sym=13)."""
    return MODELS[name](**kw)


def from_checkpoint(state: dict) -> nn.Module:
    """Model from a ``train.py`` checkpoint dict (class name, config, weights), in eval mode."""
    net = CLASSES[state["class"]](**state["config"])
    net.load_state_dict(state["state_dict"])
    return net.eval()


@torch.no_grad()
def estimate_slices(net: nn.Module, blk: torch.Tensor, max_batch: int = 2048) -> torch.Tensor:
    """LS blocks [N, Nd, M] complex -> channel [N, 14, 4M] complex (whole band at once).

    Each chunk of at most ``max_batch`` slices is RMS-normalised (``to_input``), run
    through ``net`` and scaled back: h_hat = complex(y[:, 0], y[:, 1]) · scale.
    The output has T = the model's ``n_sym`` symbols (14 by default).
    """
    outs = []
    for i in range(0, len(blk), max_batch):
        x, scale = to_input(blk[i:i + max_batch])
        y = net(x)
        outs.append(torch.complex(y[:, 0], y[:, 1]) * scale[:, None, None])
    return torch.cat(outs, 0)


if __name__ == "__main__":
    for name in MODELS:
        for kw, nd, ns in (({}, 2, NUM_SYM), (dict(nd=3, dmrs=(0, 5, 10), n_sym=13), 3, 13)):
            net = build(name, **kw)
            n = sum(p.numel() for p in net.parameters())
            for m in (12, 72, 204):
                y = net(torch.randn(3, 2, nd, m))
                assert y.shape == (3, 2, ns, 4 * m), (name, y.shape)
            print(f"{name:10s} nd={nd} n_sym={ns} params {n:7d}  ok")
