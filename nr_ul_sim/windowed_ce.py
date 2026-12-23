"""Delay-domain (tap) windowed DMRS channel estimation.

Channel estimators ``ls_hard_window`` and ``ls_soft_window`` of the CE stage
(TX -> channel -> noise/interference -> CE -> detection -> ...), built by
:func:`nr_ul_sim.channel_estimation.build_estimator`. They are also the base
of the block estimators in :mod:`nr_ul_sim.paper_ce`, which reuse the
despreading and block gathering below.

Both estimators start from Sionna's CDM-aware LS estimate at the DMRS
positions (OCC despreading over the two pilots of a 4-subcarrier block).
Per DMRS OFDM symbol the ``M`` block estimates are taken to the delay domain
with an ``M``-point IDFT, denoised, and transformed back onto every used
subcarrier with an ``N``-point DFT (``N = num_effective_subcarriers``), which
is the exact interpolation model for a channel whose taps lie inside the
kept window. Estimates are then interpolated linearly across OFDM symbols.

Tap spacing is ``1 / (N * subcarrier_spacing)``; the unambiguous delay range
of the block grid is ``M`` taps. Positive delays occupy taps ``0 .. M/2-1``,
the wrapped end of the vector ``M/2 .. M-1`` holds "negative" delays that the
band-limited (Dirichlet) leakage of the first path and any residual timing
offset produce. Leakage is the price of a rectangular band: a path at a
fractional delay spreads as ``1/(pi k)`` over the taps, so the energy outside
a window of ``L`` taps on either side is about ``1/(pi^2 L)``. With the
default 1 us (24 taps) negative window the hard estimator floors near
-24 dB NMSE on CDL-C; below ~15 dB SNR it beats linear interpolation.

Default numbers (68 PRB, 30 kHz): ``N = F = 816``, ``M = F/4 = 204``
blocks, tap spacing 40.85 ns, window +3 µs / -1 µs = taps 0..73 and the last
24 taps, 98 taps kept.

hard window
    Taps inside ``[-neg, +pos]`` are kept, all other taps are set to zero.
    The noise part of the estimation-error variance shrinks by ``kept / M``;
    the channel energy of the removed taps is added to it.

soft window
    Per-tap Wiener gain ``g_k = max(P_k - a*s2, 0) / P_k`` where ``P_k`` is the
    tap power averaged over receive antennas and DMRS symbols and ``s2`` the
    disturbance power per tap (outside-window median, bounded below by
    ``err_var / M``; ``soft_noise_mode="thermal"`` uses only the latter).
    ``a`` is a threshold factor that
    protects against noise taps whose sample power exceeds the mean. Optionally
    the gain is applied inside the hard window only.

Processing of :meth:`WindowedLSChannelEstimator.call` (shapes with
``Tx, S, Nd`` = ``UE, L, D``)::

    y [B, 1, RX, T, Nfft]
      -> LS + OCC despreading at the pilots    h_p    [B, 1, RX, UE, L, D·F]
      -> one estimate per 4-subcarrier block   h_blk  [B, 1, RX, UE, L, D, M]
      -> M-point IDFT                           taps   [B, 1, RX, UE, L, D, M]
      -> per-tap gain g (window / Wiener)       taps · g
      -> zero-pad to N, N-point DFT, shift      h_d    [B, 1, RX, UE, L, D, F]
      -> time interpolation over DMRS symbols   h_hat  [B, 1, RX, UE, L, T, F]
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
from sionna.phy.nr import PUSCHLSChannelEstimator


def _dmrs_block_layout(
    mask: np.ndarray, pilots: np.ndarray, n_dmrs: int, pil_per_sym: int, m: int, spacing: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Gather indices of one pilot per despread block, and the block-centre offsets.

    In a DMRS type-1 symbol a port's CDM group c ∈ {0, 1} has pilots on
    subcarriers 4i + c and 4i + c + 2; after despreading both carry the same
    block estimate, which belongs to the block centre 4i + c + 1. For every
    (UE, layer) this returns the flat pilot index of the first pilot of each
    block in each DMRS symbol, ``gather [UE, L, D, M]``, and ``c + 1``,
    ``centre [UE, L]``.
    """
    num_tx, num_s = mask.shape[:2]
    gather = np.zeros((num_tx, num_s, n_dmrs, m), dtype=np.int64)
    centre = np.zeros((num_tx, num_s), dtype=np.int64)
    for t in range(num_tx):
        for s in range(num_s):
            first = pilots[t, s, :pil_per_sym]
            nz = np.where(np.abs(first) > 0)[0]
            if nz.size != 2 * m:
                raise ValueError("unexpected DMRS comb layout")
            rep = nz[0::2]
            c = int(nz[0])
            if not np.all(rep == np.arange(m) * spacing + c):
                raise ValueError("unexpected DMRS comb layout")
            centre[t, s] = c + 1
            for i in range(n_dmrs):
                gather[t, s, i] = i * pil_per_sym + rep
    return gather, centre


def _time_interp_weights(num_sym: int, dmrs_syms: list[int], time_interp: str) -> np.ndarray:
    """Weights ``w [T, D]`` with h(l) = Σ_d w[l, d] h(dmrs_syms[d]).

    ``linear``: linear interpolation between the two neighbouring DMRS
    symbols, the first / last DMRS estimate held before / after them.
    ``avg`` (or a single DMRS symbol): every symbol gets the mean, w = 1/D.
    """
    n_dmrs = len(dmrs_syms)
    w = np.zeros((num_sym, n_dmrs), dtype=np.float32)
    t_d = np.asarray(dmrs_syms, dtype=float)
    for l in range(num_sym):
        if time_interp == "avg" or n_dmrs == 1:
            w[l] = 1.0 / n_dmrs
            continue
        if l <= t_d[0]:
            w[l, 0] = 1.0
        elif l >= t_d[-1]:
            w[l, -1] = 1.0
        else:
            j = int(np.searchsorted(t_d, l, side="right")) - 1
            frac = (l - t_d[j]) / (t_d[j + 1] - t_d[j])
            w[l, j] = 1.0 - frac
            w[l, j + 1] = frac
    return w


class WindowedLSChannelEstimator(PUSCHLSChannelEstimator):
    """Sionna PUSCH LS + delay-domain window + DFT interpolation.

    Args:
        resource_grid, dmrs_length, dmrs_additional_position,
            num_cdm_groups_without_data: as for Sionna's PUSCH estimators
            (see :func:`nr_ul_sim.channel_estimation.estimator_args`). Every
            subcarrier of a DMRS symbol must be a DMRS RE (two CDM groups
            without data).
        mode: ``"hard"`` (rectangular window) or ``"soft"`` (per-tap Wiener gain).
        window_pos_us, window_neg_us: window extent after / before delay 0 [µs].
        soft_threshold: factor ``a`` of the soft gain.
        soft_noise_mode: ``"outside"`` (median of the outside-window taps,
            bounded below by the thermal value) or ``"thermal"`` (``err_var / M``).
        soft_within_window: also zero the soft gain outside the window.
        time_interp: ``"linear"`` or ``"avg"`` across the DMRS symbols.

    Called as ``(y [B, 1, RX, T, Nfft], no) -> (h_hat, err_var)``, both
    ``[B, 1, RX, UE, L, T, F]``.
    """

    def __init__(
        self,
        resource_grid,
        dmrs_length: int,
        dmrs_additional_position: int,
        num_cdm_groups_without_data: int,
        *,
        mode: str = "hard",
        window_pos_us: float = 3.0,
        window_neg_us: float = 1.0,
        soft_threshold: float = 1.5,
        soft_noise_mode: str = "outside",
        soft_within_window: bool = False,
        time_interp: str = "linear",
        precision: Optional[str] = None,
        device: Optional[str] = None,
        **kwargs,
    ):
        # The parent's interpolator is not used (call() is overridden); only its
        # pilot extraction and CDM-aware LS at the pilot locations are.
        super().__init__(
            resource_grid,
            dmrs_length,
            dmrs_additional_position,
            num_cdm_groups_without_data,
            interpolation_type="nn",
            precision=precision,
            device=device,
            **kwargs,
        )
        if mode not in ("hard", "soft"):
            raise ValueError("mode must be 'hard' or 'soft'")
        if time_interp not in ("linear", "avg"):
            raise ValueError("time_interp must be 'linear' or 'avg'")
        self.mode = mode
        if soft_noise_mode not in ("outside", "thermal"):
            raise ValueError("soft_noise_mode must be 'outside' or 'thermal'")
        self.soft_noise_mode = soft_noise_mode
        self.soft_threshold = float(soft_threshold)
        self.soft_within_window = bool(soft_within_window)
        self.time_interp = time_interp

        rg = resource_grid
        self.num_sc = int(rg.num_effective_subcarriers)
        self.num_sym = int(rg.num_ofdm_symbols)
        self.tap_spacing_s = 1.0 / (self.num_sc * float(rg.subcarrier_spacing))

        # DMRS layout from Sionna's pilot pattern: mask [UE, L, T, F] marks the
        # DMRS REs, pilots [UE, L, D·F] lists their symbols (zero on the
        # other CDM group's subcarriers).
        mask = self._pilot_pattern.mask.cpu().numpy()
        pilots = self._pilot_pattern.pilots.cpu().numpy()
        dmrs_syms = np.where(mask[0, 0].any(axis=1))[0]
        self.dmrs_syms = [int(s) for s in dmrs_syms]
        n_dmrs = len(self.dmrs_syms)
        pil_per_sym = int(mask[0, 0].sum() // n_dmrs)
        if pil_per_sym != self.num_sc:
            raise ValueError("windowed CE expects DMRS on every subcarrier of a DMRS symbol")

        spacing = 2 * num_cdm_groups_without_data  # subcarriers per despread block
        self.block_spacing = spacing
        self.num_blocks = self.num_sc // spacing
        m = self.num_blocks
        if m * spacing != self.num_sc:
            raise ValueError("number of subcarriers must be a multiple of the DMRS block")

        gather, centre = _dmrs_block_layout(mask, pilots, n_dmrs, pil_per_sym, m, spacing)
        self.register_buffer("_gather_idx", torch.as_tensor(gather, device=self.device))
        self._centre = centre

        # Delay-domain window [M]: taps 0..pos (delays 0 .. +pos_us) and the
        # last ``neg`` taps (delays -neg_us .. -1 tap), each bounded to its
        # half of the M-tap range.
        pos_taps = int(math.floor(float(window_pos_us) * 1e-6 / self.tap_spacing_s))
        neg_taps = int(math.floor(float(window_neg_us) * 1e-6 / self.tap_spacing_s))
        half = (m + 1) // 2
        pos_taps = max(0, min(pos_taps, half - 1))
        neg_taps = max(0, min(neg_taps, m - half))
        self.window_pos_taps = pos_taps
        self.window_neg_taps = neg_taps
        win = np.zeros(m, dtype=np.float32)
        win[: pos_taps + 1] = 1.0
        if neg_taps:
            win[m - neg_taps :] = 1.0
        self.register_buffer("_window", torch.as_tensor(win, device=self.device))
        self.num_kept_taps = int(win.sum())

        # Position of tap k in the length-N zero-padded vector: positive delays
        # stay at the start, negative delays (k >= M/2) go to the end, so
        # that the N-point DFT evaluates the same delay profile on the N
        # subcarriers (band-limited interpolation by a factor N/M = spacing).
        k = np.arange(m)
        pad_idx = np.where(k < half, k, self.num_sc - (m - k))
        self.register_buffer("_pad_idx", torch.as_tensor(pad_idx, device=self.device))

        # Time interpolation weights [T, D].
        w = _time_interp_weights(self.num_sym, self.dmrs_syms, time_interp)
        self.register_buffer("_time_w", torch.as_tensor(w, device=self.device))

    # ------------------------------------------------------------------ #
    def _block_estimates(self, h_p: torch.Tensor) -> torch.Tensor:
        """[B, Rx, RxAnt, Tx, S, Npil] -> [B, Rx, RxAnt, Tx, S, Ndmrs, M].

        Picks the first pilot of every 4-subcarrier block (it holds the block's
        despread estimate) in every DMRS symbol: ``[..., D·F] -> [..., D, M]``.
        """
        b, rx, rxa, tx, s, _ = h_p.shape
        idx = self._gather_idx.to(h_p.device)
        idx = idx.reshape(1, 1, 1, tx, s, -1).expand(b, rx, rxa, -1, -1, -1)
        out = torch.gather(h_p, -1, idx)
        return out.reshape(b, rx, rxa, tx, s, idx.shape[-1] // self.num_blocks, self.num_blocks)

    def _tap_statistics(self, taps: torch.Tensor, err_p: torch.Tensor):
        """Tap power and per-tap noise power, both [B, 1, 1, Tx, S, 1, M].

        P_k = mean over RX antennas and DMRS symbols of |tap_k|². The thermal
        noise per tap is σ²/M: an M-point IDFT (with its 1/M) of M independent
        block errors of variance σ² (= ``err_p``, N0/4 after despreading)
        gives M · σ² / M² per tap. In soft "outside" mode it is raised to the
        median power of the taps outside the window, when there are at
        least 8 of them.
        """
        m = taps.shape[-1]
        power = taps.abs().square().mean(dim=(1, 2, 5), keepdim=True)
        noise = (err_p.mean(dim=(1, 2, 5), keepdim=True) / m).expand_as(power)
        if self.mode == "soft" and self.soft_noise_mode == "outside":
            outside = self._window == 0
            if int(outside.sum()) >= 8:
                # Median resists a few leaking channel taps. Each power is
                # averaged over K complex samples (Gamma(K)); correct its
                # median with the Wilson-Hilferty approximation. Correlated
                # antennas/DMRS make this calibration approximate.
                # median(Gamma(K, θ)/K) ≈ θ · (1 - 1/(9K))³, so median / (1 - 1/(9K))³ ≈ θ.
                k = taps.shape[1] * taps.shape[2] * taps.shape[5]
                correction = (1.0 - 1.0 / (9.0 * k)) ** 3
                floor = power[..., outside].quantile(0.5, dim=-1, keepdim=True) / correction
                noise = torch.maximum(noise, floor)
        return power, noise

    def _tap_gains(self, taps: torch.Tensor, err_p: torch.Tensor) -> torch.Tensor:
        """Per-tap gain [B, 1, 1, Tx, S, 1, M].

        hard: the 0/1 window. soft: g_k = clip((P_k - a·s2) / P_k, 0, 1), a
        Wiener-like gain P_h / (P_h + s2) with the channel power estimated as
        P_k - a·s2 (a > 1 removes noise taps that happen to exceed the mean).
        The gain is shared by all RX antennas and DMRS symbols of a stream.
        """
        win = self._window.to(taps.device).reshape(1, 1, 1, 1, 1, 1, -1)
        power, noise = self._tap_statistics(taps, err_p)
        if self.mode == "hard":
            return win.expand_as(power)
        gain = torch.clamp(
            (power - self.soft_threshold * noise) / torch.clamp(power, min=1e-30), min=0.0, max=1.0
        )
        if self.soft_within_window:
            gain = gain * win
        return gain

    def _error_variance(self, taps, err_p, gain) -> torch.Tensor:
        """Per-subcarrier error variance of the windowed estimate, [B, 1, 1, Tx, S, 1, 1].

        Tap k contributes ``(1-g_k)^2 P_h,k`` (channel energy removed by the
        window, with ``P_h,k = max(P_k - s2, 0)`` its estimate) plus
        ``g_k^2 s2`` (noise kept). The DFT back to the subcarriers sums these.
        Taps are treated as independent, so the variance is the same on every
        subcarrier.
        """
        power, noise = self._tap_statistics(taps, err_p)
        removed = (1.0 - gain).square() * torch.clamp(power - noise, min=0.0)
        kept = gain.square() * noise
        return (removed + kept).sum(dim=-1, keepdim=True)

    def _to_full_grid(self, taps: torch.Tensor, centre: np.ndarray) -> torch.Tensor:
        """Taps [..., Tx, S, Nd, M] -> channel on all subcarriers [..., Tx, S, Nd, N].

        H[n] = Σ_k tap_k · exp(-j2π k' n / N) with k' the padded position of
        tap k; at n = 4i this reproduces the i-th block estimate (unfiltered
        taps). The result is indexed relative to block 0's centre, so it is
        rolled by ``centre = c + 1`` per stream to land on absolute subcarriers;
        the first ``c + 1`` subcarriers take the circular continuation.
        """
        n = self.num_sc
        padded = torch.zeros(taps.shape[:-1] + (n,), dtype=taps.dtype, device=taps.device)
        idx = self._pad_idx.to(taps.device)
        padded.index_copy_(-1, idx, taps)
        g = torch.fft.fft(padded, dim=-1)
        out = torch.empty_like(g)
        for t in range(g.shape[-4]):
            for s in range(g.shape[-3]):
                out[..., t, s, :, :] = torch.roll(g[..., t, s, :, :], shifts=int(centre[t, s]), dims=-1)
        return out

    def call(self, y: torch.Tensor, no: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(h_hat, err_var)``, both ``[B, 1, RX, UE, L, T, F]``, from ``y [B, 1, RX, T, Nfft]``."""
        # Sionna CDM-aware LS on the DMRS REs: h = y / p, then OCC despreading.
        # h_p, err_p [B, 1, RX, UE, L, D·F] (err_p = N0 / 4 on the pilots).
        y_pilots = self._extract_pilots(y)
        h_p, err_p = self.estimate_at_pilot_locations(y_pilots, no)
        err_p = torch.broadcast_to(err_p, h_p.shape)

        # One estimate per block and DMRS symbol, then to the delay domain:
        # taps[k] = (1/M) Σ_i h_blk[i] · exp(+j2π i k / M). [B, 1, RX, UE, L, D, M]
        h_blk = self._block_estimates(h_p)
        err_blk = self._block_estimates(err_p.to(h_p.dtype)).real
        taps = torch.fft.ifft(h_blk, dim=-1)

        # Gain and error variance from the unfiltered taps, then filter and
        # go back to all F subcarriers: h_d [B, 1, RX, UE, L, D, F].
        gain = self._tap_gains(taps, err_blk)
        err_d = self._error_variance(taps, err_blk, gain)  # [B,1,1,Tx,S,1,1]
        taps = taps * gain.to(taps.dtype)
        h_d = self._to_full_grid(taps, self._centre)
        err_d = torch.broadcast_to(err_d, h_d.shape)

        # Linear combination across DMRS symbols: variance follows the squared weights.
        # h_hat[l] = Σ_d w[l, d] h_d[d], err[l] = Σ_d w[l, d]² err_d[d]
        # (errors of different DMRS symbols assumed independent).
        w = self._time_w.to(h_d.device)
        h_hat = torch.einsum("ld,...dn->...ln", w.to(h_d.dtype), h_d)
        err_var = torch.einsum("ld,...dn->...ln", w * w, err_d)
        return h_hat.contiguous(), err_var.contiguous()
