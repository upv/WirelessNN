"""Differentiable channel estimation and detection, without disk or run management.

Numerical core of the MIMO64 laboratory (64 RX ports, 16 PRB, 2 UEs x 2 layers).
It covers the CE and detection part of the uplink chain for one saved shard:

    h_ls (CDM-despread LS at DMRS) -> prepare_pilots (per-slice RMS normalisation)
      -> network -> restore RMS -> h_hat            estimate / estimate_with_trace
    h_hat, y, N0 -> unbiased LMMSE -> x̂, σ²         equalize
    x̂, σ², transmitted symbols -> bit BCE            loss_from_channel (LOSS="bce")
    h_hat vs h_true -> NMSE                         loss_from_channel (LOSS="nmse")

``losses`` is the training/validation objective, ``inspect_forward`` the same
pass with every intermediate kept for the debugger, ``channel_error_energy``
the per-UE NMSE numerator/denominator used by the held-out evaluation.

Training target: the network sees each LS slice divided by its own RMS, and its
output is multiplied back by the same RMS before any loss, so the loss always
compares against the true effective channel at its physical amplitude (the
network effectively learns h_true / RMS(h_ls) per slice).

Axis names used below:
    B      saved slots of one shard
    1      base station (Sionna num_rx)
    RX     receive ports
    UE     users
    L      layers per UE
    D      DMRS symbols
    M      despread DMRS blocks per symbol (one per 4 subcarriers, M = F/4)
    T      OFDM symbols
    F      used subcarriers
    N      flattened B · RX · UE · L pilot slices
    Ndata  data REs per layer
The current laboratory uses RX=64, UE=L=D=2, M=48, T=14 and F=192.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from mimo64_lab import settings as S


@dataclass
class PilotInput:
    """Network input and reversible layout information for one saved shard."""

    normalized: Tensor  # [N, 2 (real/imag), D, M] float32, unit RMS per slice.
    scale: Tensor  # [N], RMS amplitude of each slice before normalization.
    channel_axes: tuple[int, ...]  # (B, 1, RX, UE, L) to restore the slice axis.


@dataclass
class EstimateTrace:
    """Named estimator intermediates retained only when explicitly requested."""

    pilots: PilotInput
    normalized_channel: Tensor  # [N, T, F] complex, before restoring RMS.
    channel: Tensor  # [B, 1, RX, UE, L, T, F] complex, original amplitude.


@dataclass
class ForwardTrace:
    """Single-shard inspection result. Tensors keep their autograd graph."""

    estimate: EstimateTrace
    symbols: Tensor | None  # [B, UE, L, Ndata] equalized; absent for an NMSE-only pass.
    symbol_variance: Tensor | None  # [B, UE, L, Ndata] post-equalization noise σ².
    loss: Tensor  # Scalar objective selected by settings.LOSS.
    nmse: Tensor  # Linear channel NMSE, not dB.


def prepare_pilots(sample: dict[str, Tensor]) -> PilotInput:
    """Flatten only independent RX/UE/layer slices, preserving pilot coordinates.

    Each (slot, RX, UE, layer) slice of h_ls is an independent [D, M] image.
    It is divided by its RMS, s = √(mean |h_ls|²) over D · M (floored at 1e-12),
    so every slice enters the network at unit power whatever the path loss or
    SNR; s is returned to undo the scaling on the output.

    Args:
        sample: shard dict with "h_ls" [B, 1, RX, UE, L, D, M] complex.

    Returns:
        PilotInput with normalized [N, 2, D, M] float32 and scale [N].
    """
    from experiments.ce_zoo.models import to_input

    pilot_channel = sample["h_ls"]  # [B, 1, RX, UE, L, D, M]
    if pilot_channel.ndim != 7 or pilot_channel.shape[1] != 1:
        raise ValueError("h_ls must have layout [B, 1, RX, UE, layer, DMRS, pilot]")
    if not torch.is_complex(pilot_channel):
        raise ValueError("h_ls must contain complex pilot estimates")

    channel_axes = tuple(pilot_channel.shape[:-2])
    pilot_slices = pilot_channel.reshape(-1, *pilot_channel.shape[-2:])  # [N, D, M]
    normalized, scale = to_input(pilot_slices)
    return PilotInput(normalized, scale, channel_axes)


def estimate_with_trace(
    net: nn.Module,
    sample: dict[str, Tensor],
    *,
    checkpoint_activations: bool = True,
) -> EstimateTrace:
    """Run pilot slices in bounded chunks and restore the physical channel axes.

    Production training checkpoints activations to reduce memory usage. Debugging
    can disable checkpointing so backward does not re-enter model.forward().
    Neither choice changes train/eval mode or performs an optimizer step.

    h_hat[n] = s[n] · (net(h_ls[n] / s[n]) as complex), reshaped to
    [B, 1, RX, UE, L, T, F]; the [T, F] grid is taken from sample["y"].
    """
    if type(S.SLICE_CHUNK) is not int or S.SLICE_CHUNK < 1:
        raise ValueError("SLICE_CHUNK must be a positive integer")
    pilots = prepare_pilots(sample)
    expected_grid = tuple(sample["y"].shape[-2:])  # (T, F)
    complex_chunks = []

    for input_chunk in pilots.normalized.split(S.SLICE_CHUNK):
        # A custom estimator implements [N, 2, D, M] -> [N, 2, T, F].
        if net.training and checkpoint_activations:
            predicted = checkpoint(net, input_chunk, use_reentrant=False)
        else:
            predicted = net(input_chunk)
        expected_shape = (len(input_chunk), 2, *expected_grid)
        if tuple(predicted.shape) != expected_shape:
            raise ValueError(
                f"Estimator output must be {expected_shape}, got {tuple(predicted.shape)}"
            )
        complex_chunks.append(torch.complex(predicted[:, 0], predicted[:, 1]))

    # Undo the per-slice RMS normalisation, then restore the channel axes.
    normalized_channel = torch.cat(complex_chunks)  # [N, T, F]
    restored_channel = normalized_channel * pilots.scale[:, None, None]
    channel = restored_channel.reshape(*pilots.channel_axes, *expected_grid)
    return EstimateTrace(pilots, normalized_channel, channel)


def estimate(net: nn.Module, sample: dict[str, Tensor]) -> Tensor:
    """Normal training/evaluation API; do not retain a debug trace between shards.

    Returns h_hat [B, 1, RX, UE, L, T, F] complex.
    """
    return estimate_with_trace(net, sample).channel


def equalize(h_hat: Tensor, sample: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Unbiased white-noise LMMSE with one 4-by-4 stream solve per resource element.

    No learned CSI uncertainty is included. Only thermal noise enters the solve.
    Returns data symbols and their effective noise variance in [B, UE, L, Ndata].

    Per RE, with H [RX, UE·L] (unit-energy symbols, 1/√L inside H), y [RX]
    and N0 = sample["noise_var"]:
        G      = Hᴴ H + N0 I                       (UE·L x UE·L Gram matrix)
        z      = G⁻¹ Hᴴ y                          (biased LMMSE estimate)
        gain_k = [G⁻¹ Hᴴ H]_kk = 1 - N0 [G⁻¹]_kk   (floored at 1e-6)
        x̂_k    = z_k / gain_k                      (unbiased: x̂_k = x_k + e_k)
        σ²_k   = 1 / gain_k - 1 = 1 / SINR_k        (floored at 1e-8)
    σ² is the per-RE noise variance the BCE demapper assumes.

    Args:
        h_hat: [B, 1, RX, UE, L, T, F] complex channel estimate.
        sample: shard dict with "y" [B, 1, RX, T, F], "noise_var" scalar and
            "data_mask" [UE, L, T, F] (True on data REs).

    Returns:
        (x̂, σ²), each [B, UE, L, Ndata], data REs in t-major T · F order.
    """
    batch, _, rx, users, layers, symbols, tones = h_hat.shape
    streams = users * layers

    # Put RX and stream axes last to form H^H H independently for each (B,T,F).
    # Streams are UE-major (k = ue · L + layer).
    # channel_matrix: [B, T, F, RX, UE·L], received_grid: [B, T, F, RX]
    channel_matrix = h_hat[:, 0].permute(0, 4, 5, 1, 2, 3)
    channel_matrix = channel_matrix.reshape(batch, symbols, tones, rx, streams)
    received_grid = sample["y"][:, 0].permute(0, 2, 3, 1)
    noise_variance = sample["noise_var"]
    identity = torch.eye(streams, device=h_hat.device, dtype=h_hat.dtype)

    # gram, inverse_gram: [B, T, F, UE·L, UE·L]
    gram = channel_matrix.mH @ channel_matrix + noise_variance * identity
    inverse_gram = torch.linalg.solve(gram, identity.expand_as(gram))
    # Remove the diagonal gain bias from the regularized estimate.
    gain = 1 - noise_variance * inverse_gram.diagonal(dim1=-2, dim2=-1).real
    gain = gain.clamp_min(1e-6)
    # detected, effective_variance: [B, T, F, UE·L]
    matched_signal = channel_matrix.mH @ received_grid.unsqueeze(-1)
    detected = torch.linalg.solve(gram, matched_signal).squeeze(-1) / gain
    effective_variance = (1 / gain - 1).clamp_min(1e-8)

    # Flatten the time/frequency plane in the same order as the saved data mask:
    # [B, T, F, UE·L] -> [B, UE, L, T · F], then keep the data REs of each
    # stream (DMRS symbols carry no data) -> [B, UE, L, Ndata].
    grid_shape = (batch, users, layers, symbols * tones)
    detected = detected.permute(0, 3, 1, 2).reshape(grid_shape)
    effective_variance = effective_variance.permute(0, 3, 1, 2).reshape(grid_shape)
    data_mask = sample["data_mask"].reshape(users, layers, symbols * tones)
    indices = torch.stack(
        [
            torch.stack(
                [torch.where(data_mask[user, layer])[0] for layer in range(layers)]
            )
            for user in range(users)
        ]
    )  # [UE, L, Ndata]
    indices = indices[None].expand(batch, -1, -1, -1)
    return detected.gather(-1, indices), effective_variance.gather(-1, indices)


def loss_from_channel(h_hat: Tensor, sample: dict[str, Tensor], modulation: str):
    """Compute the objective, keeping detection outputs available to the debugger.

    NMSE (always computed, the objective when LOSS = "nmse"):
        NMSE = mean |h_hat - h_true|² / mean |h_true|²
    over all B, RX, UE, L, T, F (pilot REs included).

    BCE (LOSS = "bce"): the estimate is pushed through ``equalize`` and the
    exact (log-sum-exp, not max-log) bit LLRs of x̂ given σ² are used as logits,
        LLR_i = log Σ_{s: b_i=1} exp(-|x̂ - s|²/σ²) - log Σ_{s: b_i=0} exp(-|x̂ - s|²/σ²),
        loss  = mean over all data bits of BCE(LLR_i, b_i) = -mean log P(b_i | x̂),
    with b_i the Gray bits of the transmitted layer symbols sample["x_data"]
    [B, UE, L, Ndata]. Gradients flow through the LMMSE into the estimator.

    Returns:
        (loss, nmse, x̂ or None, σ² or None).
    """
    from nr_ul_sim.losses import complex_bce

    reference = sample["h_true"]  # One frozen channel broadcasts across saved slots.
    squared_error = (h_hat - reference).abs().square().mean()
    reference_energy = reference.abs().square().mean().clamp_min(1e-8)
    nmse = squared_error / reference_energy
    if S.LOSS == "nmse":
        return nmse, nmse, None, None
    if S.LOSS != "bce":
        raise ValueError("LOSS must be bce or nmse")

    data_symbols, symbol_variance = equalize(h_hat, sample)
    loss = complex_bce(
        data_symbols,
        sample["x_data"],
        modulation=modulation,
        noise_var=symbol_variance,
    )
    return loss, nmse, data_symbols, symbol_variance


def losses(net: nn.Module, sample: dict[str, Tensor], modulation: str):
    """Production objective: the existing (loss, linear_nmse) return contract."""
    channel = estimate(net, sample)
    loss, nmse, _, _ = loss_from_channel(channel, sample, modulation)
    return loss, nmse


def inspect_forward(
    net: nn.Module,
    sample: dict[str, Tensor],
    modulation: str,
    *,
    checkpoint_activations: bool = False,
) -> ForwardTrace:
    """Inspectable forward pass; no disk writes, backward or optimizer step."""
    estimation = estimate_with_trace(
        net,
        sample,
        checkpoint_activations=checkpoint_activations,
    )
    loss, nmse, symbols, variance = loss_from_channel(
        estimation.channel, sample, modulation
    )
    return ForwardTrace(estimation, symbols, variance, loss, nmse)


def channel_error_energy(h_hat: Tensor, h_true: Tensor, batch_size: int):
    """Per-UE energy sums; keep UE and reduce B, base station, RX, L, T and F.

    error_u  = Σ |h_hat - h_true|²,  energy_u = Σ |h_true|²  (float64)
    over every slot, RX port, layer and occupied RE (pilots included); the
    frozen h_true [1, 1, RX, UE, L, T, F] is repeated over the B slots so a
    batch-1 estimate (perfect CSI) and a per-slot estimate are counted alike.

    Returns:
        (error, energy), each [UE] float64.
    """
    reference = h_true.expand(batch_size, *h_true.shape[1:])
    prediction = h_hat.expand_as(reference)
    reduction_axes = (0, 1, 2, 4, 5, 6)
    error = (prediction - reference).abs().square().double().sum(dim=reduction_axes)
    energy = reference.abs().square().double().sum(dim=reduction_axes)
    return error, energy
