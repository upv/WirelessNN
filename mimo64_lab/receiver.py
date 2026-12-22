"""Differentiable channel estimation and detection, without disk or run management.

Axis names used below:
    B: saved slots, R: receive ports, U: UEs, L: layers per UE,
    D: DMRS symbols, P: despread pilot tones, T: OFDM symbols, F: subcarriers.
The current laboratory uses R=64, U=L=D=2, P=48, T=14 and F=192.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from mimo64_lab import settings as S


@dataclass
class PilotInput:
    """Network input and reversible layout information for one saved shard."""

    normalized: Tensor  # [B*R*U*L, real/imag, D, P], real float32.
    scale: Tensor  # [B*R*U*L], RMS amplitude before normalization.
    channel_axes: tuple[int, ...]  # [B, base station (=1), R, U, L].


@dataclass
class EstimateTrace:
    """Named estimator intermediates retained only when explicitly requested."""

    pilots: PilotInput
    normalized_channel: Tensor  # [B*R*U*L, T, F], complex, before restoring RMS.
    channel: Tensor  # [B, 1, R, U, L, T, F], complex, original amplitude.


@dataclass
class ForwardTrace:
    """Single-shard inspection result. Tensors keep their autograd graph."""

    estimate: EstimateTrace
    symbols: Tensor | None  # [B, U, L, data REs]; absent for an NMSE-only pass.
    symbol_variance: Tensor | None
    loss: Tensor  # Scalar objective selected by settings.LOSS.
    nmse: Tensor  # Linear channel NMSE, not dB.


def prepare_pilots(sample: dict[str, Tensor]) -> PilotInput:
    """Flatten only independent RX/UE/layer slices, preserving pilot coordinates."""
    from experiments.ce_zoo.models import to_input

    pilot_channel = sample["h_ls"]  # [B, 1, R, U, L, D, P].
    if pilot_channel.ndim != 7 or pilot_channel.shape[1] != 1:
        raise ValueError("h_ls must have layout [B, 1, RX, UE, layer, DMRS, pilot]")
    if not torch.is_complex(pilot_channel):
        raise ValueError("h_ls must contain complex pilot estimates")

    channel_axes = tuple(pilot_channel.shape[:-2])
    pilot_slices = pilot_channel.reshape(-1, *pilot_channel.shape[-2:])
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
    """
    if type(S.SLICE_CHUNK) is not int or S.SLICE_CHUNK < 1:
        raise ValueError("SLICE_CHUNK must be a positive integer")
    pilots = prepare_pilots(sample)
    expected_grid = tuple(sample["y"].shape[-2:])
    complex_chunks = []

    for input_chunk in pilots.normalized.split(S.SLICE_CHUNK):
        # A custom estimator implements [N, 2, D, P] -> [N, 2, T, F].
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

    normalized_channel = torch.cat(complex_chunks)
    restored_channel = normalized_channel * pilots.scale[:, None, None]
    channel = restored_channel.reshape(*pilots.channel_axes, *expected_grid)
    return EstimateTrace(pilots, normalized_channel, channel)


def estimate(net: nn.Module, sample: dict[str, Tensor]) -> Tensor:
    """Normal training/evaluation API; do not retain a debug trace between shards."""
    return estimate_with_trace(net, sample).channel


def equalize(h_hat: Tensor, sample: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Unbiased white-noise LMMSE with one 4-by-4 stream solve per resource element.

    No learned CSI uncertainty is included. Only thermal noise enters the solve.
    Returns data symbols and their effective noise variance in [B, U, L, data REs].
    """
    batch, _, rx, users, layers, symbols, tones = h_hat.shape
    streams = users * layers

    # Put RX and stream axes last to form H^H H independently for each (B,T,F).
    channel_matrix = h_hat[:, 0].permute(0, 4, 5, 1, 2, 3)
    channel_matrix = channel_matrix.reshape(batch, symbols, tones, rx, streams)
    received_grid = sample["y"][:, 0].permute(0, 2, 3, 1)  # [B,T,F,R].
    noise_variance = sample["noise_var"]
    identity = torch.eye(streams, device=h_hat.device, dtype=h_hat.dtype)

    gram = channel_matrix.mH @ channel_matrix + noise_variance * identity
    inverse_gram = torch.linalg.solve(gram, identity.expand_as(gram))
    # Remove the diagonal gain bias from the regularized estimate.
    gain = 1 - noise_variance * inverse_gram.diagonal(dim1=-2, dim2=-1).real
    gain = gain.clamp_min(1e-6)
    matched_signal = channel_matrix.mH @ received_grid.unsqueeze(-1)
    detected = torch.linalg.solve(gram, matched_signal).squeeze(-1) / gain
    effective_variance = (1 / gain - 1).clamp_min(1e-8)

    # Flatten the time/frequency plane in the same order as the saved data mask.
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
    )
    indices = indices[None].expand(batch, -1, -1, -1)
    return detected.gather(-1, indices), effective_variance.gather(-1, indices)


def loss_from_channel(h_hat: Tensor, sample: dict[str, Tensor], modulation: str):
    """Compute the objective, keeping detection outputs available to the debugger."""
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
    """Per-UE energy sums; keep U and reduce B, base station, RX, L, T and F."""
    reference = h_true.expand(batch_size, *h_true.shape[1:])
    prediction = h_hat.expand_as(reference)
    reduction_axes = (0, 1, 2, 4, 5, 6)
    error = (prediction - reference).abs().square().double().sum(dim=reduction_axes)
    energy = reference.abs().square().double().sum(dim=reduction_axes)
    return error, energy
