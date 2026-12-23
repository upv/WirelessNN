"""Unitary OFDM and a finite, slot-static time-domain channel.

Front end of the IQ debugger: it produces (``synthesize``) or demodulates
(``demodulate``) the time-domain samples that the rest of the uplink chain
(DMRS LS -> CE -> detection -> demapping -> LDPC -> metrics, see ``receiver``)
consumes as a frequency-domain grid.

    synthesize:  tx(B) -> x -> modulate -> apply_fir(taps) -> + AWGN -> Capture
    demodulate:  Capture.iq -> remove_cp -> unitary FFT + fftshift -> y

The synthetic channel is a causal, truncated sinc sampling of existing CDL
path gains (TR 38.901), frozen for one slot. Truth is the FFT of these actual
discrete taps, not the untruncated continuous channel. No RF, synchronization,
or CFO search: the FFT window is the last Nfft samples of every symbol.

Conventions:
    * Unitary DFT pair (``norm="ortho"``), so one complex sample of variance N0
      maps to one RE of variance N0, and the per-sample SNR equals the per-RE SNR.
    * Frequency grids are in fftshift order: DC sits at bin Nfft//2, used
      subcarrier k sits at bin left_guard + k.
    * N0 = 10^(-SNR_dB/10) per RX antenna and sample; the channel has unit
      average energy per RE and every UE has unit total power (1/√L per layer).

Axis names (TS 38.211 slot of T = 14 symbols):
    B     independent attempts (slots)
    RX    receive antennas
    UE    scheduled users
    A     UE antenna ports
    L     layers per UE (stored on the truth grid, after precoding)
    T     OFDM symbols
    Nfft  FFT bins including guard bands
    F     used subcarriers, F = 12 · num_prb
    K     delay-domain taps of the FIR channel
    Ns    samples per slot, Ns = Σ_t (cp_t + Nfft)
    Nb    transport-block payload bits per UE
"""

from dataclasses import dataclass

import numpy as np
import torch

from nr_ul_sim.channels import build_cdl_links
from nr_ul_sim.iq_recording import ofdm_demodulate
from nr_ul_sim.receivers import effective_channel, _precoding_w


@dataclass
class Capture:
    """One independent attempt batch; complex samples use normalized amplitude.

    Only ``iq``, the CP list, the sample rate and the noise variance are needed to
    replay a slot; the optional tensors are references kept for synthetic data.
    """

    iq: torch.Tensor  # [B, RX, Ns] received complex samples, CP included
    cp_lengths: list[int]  # CP samples per OFDM symbol, length T
    sample_rate_hz: float  # Nfft · subcarrier spacing
    noise_var: float  # N0 = E[|n|²] per complex sample = per RE for the unitary FFT
    snr_db: float | None
    truth: torch.Tensor | None = None  # [B, 1, RX, UE, L, T, F] effective channel
    payload: torch.Tensor | None = None  # [B, UE, Nb] independent reference TBs
    tx_grid: torch.Tensor | None = None  # [B, UE, A, T, Nfft] power-scaled TX grid
    tx_iq: torch.Tensor | None = None  # [B, UE, A, Ns]
    taps: torch.Tensor | None = None  # [B, RX, UE, A, K] FIR channel
    reference_grid: torch.Tensor | None = None  # [B, 1, RX, T, Nfft] noiseless Σ H·x
    source_kind: str = "synthetic_time_iq"
    unselected: bool = True  # False if attempts were picked by decoder outcome
    generation_seed: int | None = None


def normal_cp(fft_size, symbols=14, scs_khz=30.0):
    """Normal-CP, first slot of a subframe, integer sample representation.

    Supported numerologies 15/30 kHz use N*144/2048 ordinary CP samples.
    Longer prefixes repeat every 7*2**mu symbols. Require integral lengths.

    TS 38.211 clause 5.3.1 at the sample rate Nfft · Δf: the ordinary CP is
    144 · Nfft / 2048 samples; symbol 0 of every half subframe (every 7 · 2^μ
    symbols) gets 16 · 2^μ · Nfft / 2048 extra samples. Example, Nfft = 256 at
    30 kHz: [22, 18, 18, ..., 18].

    Returns a list of ``symbols`` CP lengths in samples.
    """
    if scs_khz not in (15.0, 30.0):
        raise ValueError("Synthetic CP profile supports 15 or 30 kHz")
    mu = int(scs_khz == 30.0)
    ordinary = fft_size * 144 / 2048
    extra = fft_size * 16 * (2**mu) / 2048
    if not ordinary.is_integer() or not extra.is_integer():
        raise ValueError("Choose an FFT size with integral normal-CP lengths")
    return [
        int(ordinary + (extra if t % (7 * 2**mu) == 0 else 0)) for t in range(symbols)
    ]


def modulate(grid, cp_lengths):
    """OFDM modulate one slot and prepend a cyclic prefix to every symbol.

    Args:
        grid: [..., T, Nfft] complex frequency bins in fftshift order, DC at Nfft//2.
        cp_lengths: T integer CP lengths in samples.

    Returns:
        [..., Ns] concatenated CP + useful samples, symbol t occupying
        cp_t + Nfft samples.

    x_t[n] = (1/√Nfft) Σ_k X_t[k] · exp(+j2πkn/Nfft), n = 0..Nfft-1 (unitary IDFT).
    """
    if grid.shape[-2] != len(cp_lengths):
        raise ValueError("One CP length is required per OFDM symbol")
    if any(type(c) is not int or c < 0 or c > grid.shape[-1] for c in cp_lengths):
        raise ValueError("Invalid CP length")

    # Undo the fftshift (DC back to bin 0), then a unitary IDFT per symbol.
    # useful: [..., T, Nfft]
    useful = torch.fft.ifft(torch.fft.ifftshift(grid, dim=-1), norm="ortho")

    # The cyclic prefix is a copy of the last cp samples of the useful symbol,
    # so a channel shorter than the CP acts as a circular convolution inside
    # the FFT window.
    symbols = []
    for t, cp in enumerate(cp_lengths):
        body = useful[..., t, :]  # [..., Nfft]
        if cp:
            symbols.append(torch.cat((body[..., -cp:], body), -1))
        else:
            symbols.append(body)
    return torch.cat(symbols, -1)


def remove_cp(iq, fft_size, cp_lengths):
    """Drop the cyclic prefix of every OFDM symbol.

    Symbol t starts at offset_t = Σ_{t'<t} (cp_t' + Nfft); its FFT window is
    samples [offset_t + cp_t, offset_t + cp_t + Nfft), i.e. the window starts
    right after the CP (no timing back-off into the CP).

    Args:
        iq: [B, RX, Ns], exactly one aligned slot.

    Returns:
        [B, RX, T, Nfft] useful samples, no FFT yet.
    """
    required = sum(cp_lengths) + len(cp_lengths) * fft_size
    if iq.ndim != 3 or iq.shape[-1] != required:
        raise ValueError("Expected an exactly aligned complete IQ slot")
    offset, symbols = 0, []
    for cp in cp_lengths:
        symbols.append(iq[..., offset + cp : offset + cp + fft_size])
        offset += cp + fft_size
    return torch.stack(symbols, -2)


def demodulate(capture, fft_size):
    """Keep CP-removed samples and shifted FFT as separate debug variables.

    Y_t[k] = (1/√Nfft) Σ_n y_t[n] · exp(-j2πkn/Nfft), then fftshift so that DC is
    at bin Nfft//2, the same bin order as the transmitter grid.

    Returns:
        useful: [B, RX, T, Nfft] time samples after CP removal.
        grid:   [B, 1, RX, T, Nfft] Sionna received-grid layout, fftshift order.
    """
    useful = remove_cp(capture.iq, fft_size, capture.cp_lengths)
    grid = torch.fft.fftshift(torch.fft.fft(useful, norm="ortho"), dim=-1)
    return useful, grid[:, None]


def apply_fir(tx_iq, taps):
    """Linear MIMO convolution with zero prehistory; no circular shortcut.

    Sum over UE/antenna and delay. The CP hides previous-symbol interference
    when the largest delay is <= the shortest CP. Tail samples are discarded.

    r_rx[n] = Σ_ue Σ_a Σ_d h[rx, ue, a, d] · s_ue,a[n - d], with s[n] = 0 for n < 0.

    Args:
        tx_iq: [B, UE, A, Ns] transmitted samples.
        taps:  [B, RX, UE, A, K] FIR taps at the sample rate.

    Returns:
        [B, RX, Ns] noiseless received samples (the last K-1 output samples of
        the full convolution are not computed).
    """
    result = torch.zeros(
        tx_iq.shape[0],
        taps.shape[1],
        tx_iq.shape[-1],
        dtype=tx_iq.dtype,
        device=tx_iq.device,
    )
    n_sample = tx_iq.shape[-1]
    for delay in range(taps.shape[-1]):
        # Mix TX ports into RX antennas with tap `delay`, then delay the result
        # by `delay` samples. contribution: [B, RX, Ns - delay]
        contribution = torch.einsum(
            "brua,buas->brs",
            taps[..., delay],
            tx_iq[..., : n_sample - delay],
        )
        result[..., delay:] += contribution
    return result


def synthesize(tx, cfg, snr_db, batch_size=1):
    """Transmit fresh TBs through sampled CDL taps and sample-domain AWGN.

    Args:
        tx: Sionna ``PUSCHTransmitter`` in frequency-domain output mode.
        cfg: ``SimConfig`` (FFT size, numerology, guards, layer power scale).
        snr_db: per-RX-antenna SNR; N0 = 10^(-SNR_dB/10) at unit signal power.
        batch_size: B independent slots.

    Returns:
        ``Capture`` with the noisy IQ and all references (truth channel,
        payload, TX grid/IQ, taps, noiseless grid).
    """
    from sionna.phy.channel import cir_to_time_channel

    cp = normal_cp(cfg.fft_size, cfg.num_ofdm_symbols, cfg.subcarrier_spacing_khz)
    rate = cfg.fft_size * cfg.subcarrier_spacing_khz * 1000

    # PUSCH grid (data + DMRS, after layer mapping and precoding) and its TBs.
    # Scaling by 1/√L gives every UE unit total power; pilots are scaled too,
    # so LS estimates the effective channel H·W/√L that ``truth`` stores.
    # x: [B, UE, A, T, Nfft], payload: [B, UE, Nb]
    x, payload = tx(batch_size)
    x = x * cfg.layer_power_scale
    tx_iq = modulate(x, cp)  # [B, UE, A, Ns]

    # One CIR time sample freezes the channel over the slot. Truncation is an
    # explicit smoke-model approximation; the resulting finite FIR is truth.
    # Sionna samples the band-limited (sinc) CIR at delays 0..min(cp), so
    # K = min(cp) + 1 taps; every delay fits in every CP, so there is no ISI.
    # normalize=True scales the taps to unit average energy per time step,
    # E[Σ_d |h[d]|²] = 1, i.e. unit average channel energy per RE.
    model = build_cdl_links(cfg, cfg.num_ue)
    gains, delays = model(batch_size, 1, rate)
    taps = cir_to_time_channel(rate, gains, delays, 0, min(cp), normalize=True)
    taps = taps[:, 0, :, :, :, 0, :]  # [B, RX, UE, A, K]

    # Sample-domain AWGN: unit-variance complex Gaussian scaled by √N0.
    clean_iq = apply_fir(tx_iq, taps)  # [B, RX, Ns]
    noise_var = 10.0 ** (-snr_db / 10.0)
    iq = clean_iq + torch.randn_like(clean_iq) * noise_var**0.5

    # Frequency response of the same discrete taps, frozen across OFDM symbols.
    # With the unitary DFT pair and a CP longer than the FIR, Y[k] = H[k] · X[k]
    # where H[k] = Σ_d h[d] · exp(-j2πkd/Nfft) is the plain (unnormalised) DFT.
    # h: [B, RX, UE, A, Nfft] -> [B, 1, RX, UE, A, T, Nfft]
    h = torch.fft.fftshift(torch.fft.fft(taps, n=cfg.fft_size), dim=-1)
    h = h[:, None, :, :, :, None, :].expand(
        -1, -1, -1, -1, -1, cfg.num_ofdm_symbols, -1
    )

    # reference: noiseless RX grid Σ_ue Σ_a H · x, [B, 1, RX, T, Nfft].
    # truth: effective channel seen by the detector, guards removed, codebook
    # W and 1/√L applied: [B, 1, RX, UE, L, T, F].
    reference = (h * x[:, None, None]).sum(dim=(3, 4))
    truth = effective_channel(
        h, cfg.guard_carriers, _precoding_w(tx), cfg.layer_power_scale
    )
    return Capture(
        iq, cp, rate, noise_var, snr_db, truth, payload, x, tx_iq, taps, reference
    )


def verify_numpy_demodulator(capture, fft_size, grid):
    """Existing offline adapter is an independent CP/bin/normalization check.

    Compares batch 0 of ``grid`` [B, 1, RX, T, Nfft] with the NumPy
    ``ofdm_demodulate`` of the same IQ; raises if they differ beyond 2e-5.
    """
    expected = ofdm_demodulate(
        capture.iq[0].cpu().numpy(),
        fft_size=fft_size,
        cp_lengths=capture.cp_lengths,
        sample_rate_hz=capture.sample_rate_hz,
    )
    np.testing.assert_allclose(grid[0, 0].cpu().numpy(), expected, rtol=2e-5, atol=2e-5)
