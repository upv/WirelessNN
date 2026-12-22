"""Unitary OFDM and a finite, slot-static time-domain channel.

The synthetic channel is a causal, truncated sinc sampling of existing CDL
path gains, frozen for one slot. Truth is the FFT of these actual discrete taps,
not the untruncated continuous channel. No RF, synchronization, or CFO search.
"""

from dataclasses import dataclass

import numpy as np
import torch

from nr_ul_sim.channels import build_cdl_links
from nr_ul_sim.iq_recording import ofdm_demodulate
from nr_ul_sim.receivers import effective_channel, _precoding_w


@dataclass
class Capture:
    """One independent attempt batch; complex samples use normalized amplitude."""

    iq: torch.Tensor  # [B, RX, sample], received time-domain complex samples
    cp_lengths: list[int]
    sample_rate_hz: float
    noise_var: float  # E[|n|^2], per complex sample = per RE for unitary FFT
    snr_db: float | None
    truth: torch.Tensor | None = None  # [B, 1, RX, UE, L, T, F_used]
    payload: torch.Tensor | None = None  # [B, UE, TB_bit], independent reference
    tx_grid: torch.Tensor | None = None  # [B, UE, antenna, T, FFT]
    tx_iq: torch.Tensor | None = None  # [B, UE, antenna, sample]
    taps: torch.Tensor | None = None  # [B, RX, UE, antenna, delay_sample]
    reference_grid: torch.Tensor | None = None  # noiseless frequency-path check
    source_kind: str = "synthetic_time_iq"
    unselected: bool = True
    generation_seed: int | None = None


def normal_cp(fft_size, symbols=14, scs_khz=30.0):
    """Normal-CP, first slot of a subframe, integer sample representation.

    Supported numerologies 15/30 kHz use N*144/2048 ordinary CP samples.
    Longer prefixes repeat every 7*2**mu symbols. Require integral lengths.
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
    """[... , symbol, shifted_bin] -> [... , sample], DC at FFT//2."""
    if grid.shape[-2] != len(cp_lengths):
        raise ValueError("One CP length is required per OFDM symbol")
    if any(type(c) is not int or c < 0 or c > grid.shape[-1] for c in cp_lengths):
        raise ValueError("Invalid CP length")
    useful = torch.fft.ifft(torch.fft.ifftshift(grid, dim=-1), norm="ortho")
    return torch.cat(
        [
            (
                torch.cat((useful[..., t, -c:], useful[..., t, :]), -1)
                if c
                else useful[..., t, :]
            )
            for t, c in enumerate(cp_lengths)
        ],
        -1,
    )


def remove_cp(iq, fft_size, cp_lengths):
    """[B,RX,sample] -> [B,RX,symbol,useful_sample], no FFT yet."""
    required = sum(cp_lengths) + len(cp_lengths) * fft_size
    if iq.ndim != 3 or iq.shape[-1] != required:
        raise ValueError("Expected an exactly aligned complete IQ slot")
    offset, symbols = 0, []
    for cp in cp_lengths:
        symbols.append(iq[..., offset + cp : offset + cp + fft_size])
        offset += cp + fft_size
    return torch.stack(symbols, -2)


def demodulate(capture, fft_size):
    """Keep CP-removed samples and shifted FFT as separate debug variables."""
    useful = remove_cp(capture.iq, fft_size, capture.cp_lengths)
    grid = torch.fft.fftshift(torch.fft.fft(useful, norm="ortho"), dim=-1)
    return useful, grid[:, None]  # [B,1,RX,T,FFT], Sionna convention


def apply_fir(tx_iq, taps):
    """Linear MIMO convolution, zero prehistory; no circular shortcut.

    Sum over UE/antenna and delay. The CP hides previous-symbol interference
    when the largest delay is <= the shortest CP. Tail samples are discarded.
    """
    result = torch.zeros(
        tx_iq.shape[0],
        taps.shape[1],
        tx_iq.shape[-1],
        dtype=tx_iq.dtype,
        device=tx_iq.device,
    )
    for delay in range(taps.shape[-1]):
        contribution = torch.einsum(
            "brua,buas->brs", taps[..., delay], tx_iq[..., : tx_iq.shape[-1] - delay]
        )
        result[..., delay:] += contribution
    return result


def synthesize(tx, cfg, snr_db, batch_size=1):
    """Transmit fresh TBs through sampled CDL taps and sample-domain AWGN."""
    from sionna.phy.channel import cir_to_time_channel

    cp = normal_cp(cfg.fft_size, cfg.num_ofdm_symbols, cfg.subcarrier_spacing_khz)
    rate = cfg.fft_size * cfg.subcarrier_spacing_khz * 1000
    x, payload = tx(batch_size)
    x = x * cfg.layer_power_scale
    tx_iq = modulate(x, cp)

    # One CIR time sample freezes the channel over the slot. Truncation is an
    # explicit smoke-model approximation; the resulting finite FIR is truth.
    model = build_cdl_links(cfg, cfg.num_ue)
    gains, delays = model(batch_size, 1, rate)
    taps = cir_to_time_channel(rate, gains, delays, 0, min(cp), normalize=True)
    taps = taps[:, 0, :, :, :, 0, :]
    clean_iq = apply_fir(tx_iq, taps)
    noise_var = 10.0 ** (-snr_db / 10.0)
    iq = clean_iq + torch.randn_like(clean_iq) * noise_var**0.5

    h = torch.fft.fftshift(torch.fft.fft(taps, n=cfg.fft_size), dim=-1)
    h = h[:, None, :, :, :, None, :].expand(
        -1, -1, -1, -1, -1, cfg.num_ofdm_symbols, -1
    )
    reference = (h * x[:, None, None]).sum(dim=(3, 4))
    truth = effective_channel(
        h, cfg.guard_carriers, _precoding_w(tx), cfg.layer_power_scale
    )
    return Capture(
        iq, cp, rate, noise_var, snr_db, truth, payload, x, tx_iq, taps, reference
    )


def verify_numpy_demodulator(capture, fft_size, grid):
    """Existing offline adapter is an independent CP/bin/normalization check."""
    expected = ofdm_demodulate(
        capture.iq[0].cpu().numpy(),
        fft_size=fft_size,
        cp_lengths=capture.cp_lengths,
        sample_rate_hz=capture.sample_rate_hz,
    )
    np.testing.assert_allclose(grid[0, 0].cpu().numpy(), expected, rtol=2e-5, atol=2e-5)
