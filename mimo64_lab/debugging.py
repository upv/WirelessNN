"""Read one existing shard and expose named, graph-connected debug intermediates.

Backs run_debug.py: one ``receiver.inspect_forward`` pass (RMS-normalised LS
slices -> model -> h_hat -> LMMSE -> loss) on a saved shard, an optional
backward with retained gradients of h_hat, x̂ and σ², and per-parameter
gradient norms. Nothing is written to disk and no optimizer step is taken.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from mimo64_lab import settings as S
from mimo64_lab.configuration import specification
from mimo64_lab.dataset import load_sample, manifest
from mimo64_lab.model import build_model
from mimo64_lab.receiver import ForwardTrace, inspect_forward
from denoiserx_lab.workflow import configure
from wp_study.core import read_json


@dataclass
class DebugResult:
    """IDE variable tree; model parameters retain their .grad after backward."""

    record: dict
    sample: dict[str, Tensor]
    model: nn.Module
    forward: ForwardTrace
    gradient_norms: dict[str, float | None]
    checkpoint: Path | None


def debug_sample(
    sample_index=0,
    checkpoint_path=None,
    *,
    backward=True,
    model_training=True,
    checkpoint_activations=False,
):
    """Inspect without generating data, acquiring a writer lock or saving weights.

    Checkpoint loading uses weights_only=True and checks the saved dataset spec
    and DMRS geometry. It never silently falls back to random weights.

    Args:
        sample_index: index into manifest["records"] (any split).
        checkpoint_path: None (seeded fresh model), "latest", or a path
            (relative paths resolve against settings.RUN).
        backward: run loss.backward() and keep intermediate gradients.
        model_training: model.train(True/False); autograd stays enabled.
        checkpoint_activations: use activation checkpointing in training mode.

    Returns:
        DebugResult; forward.estimate.pilots.normalized is the [N, 2, D, M]
        network input and forward.estimate.channel the [B, 1, RX, UE, L, T, F]
        estimate.
    """
    configure(S.DEVICE)
    root = Path(S.RUN)
    data = manifest(root)
    if type(sample_index) is not int or not 0 <= sample_index < len(data["records"]):
        raise ValueError(f"SAMPLE_INDEX must be in [0, {len(data['records'])})")

    # 1. Inspect record.row / record.snr_db before loading the numerical arrays.
    record = data["records"][sample_index]
    sample = load_sample(root, record)
    dmrs = sample["dmrs_symbols"].tolist()

    # 2. Choose explicit weights; a fresh model is reproducible across debug runs.
    selected_checkpoint = None
    if checkpoint_path is None:
        torch.manual_seed(S.SEED)
        model = build_model(S.MODEL_WIDTH, dmrs).to(S.DEVICE)
    else:
        if str(checkpoint_path) == "latest":
            pointer = read_json(root / "latest_training.json")
            selected_checkpoint = root / pointer["directory"] / "best.pt"
        else:
            selected_checkpoint = Path(checkpoint_path).expanduser()
            if not selected_checkpoint.is_absolute():
                selected_checkpoint = root / selected_checkpoint
        saved = torch.load(
            selected_checkpoint, map_location=S.DEVICE, weights_only=True
        )
        if saved["spec"] != specification() or list(saved["dmrs"]) != dmrs:
            raise ValueError(
                "Checkpoint dataset specification or DMRS geometry mismatch"
            )
        model = build_model(saved["width"], saved["dmrs"]).to(S.DEVICE)
        model.load_state_dict(saved["state_dict"])
    model.train(model_training)

    # 3. Step into this call for pilot normalization, model, LMMSE and loss.
    forward = inspect_forward(
        model,
        sample,
        record["row"]["modulation"],
        checkpoint_activations=checkpoint_activations,
    )

    # 4. Retain intermediate gradients only in this opt-in debug path.
    # After backward, e.g. forward.estimate.channel.grad is dLoss/dh_hat
    # [B, 1, RX, UE, L, T, F]; symbols/variance are None for LOSS = "nmse".
    if backward:
        for value in (
            forward.estimate.normalized_channel,
            forward.estimate.channel,
            forward.symbols,
            forward.symbol_variance,
        ):
            if value is not None and value.requires_grad:
                value.retain_grad()
        forward.loss.backward()
    gradient_norms = {
        name: None if parameter.grad is None else float(parameter.grad.norm())
        for name, parameter in model.named_parameters()
    }

    print(
        {
            "weights": (
                "seeded initialization"
                if selected_checkpoint is None
                else str(selected_checkpoint)
            ),
            "loss": float(forward.loss.detach()),
            "nmse_linear": float(forward.nmse.detach()),
            "network_input": list(forward.estimate.pilots.normalized.shape),
            "channel_output": list(forward.estimate.channel.shape),
            "backward": backward,
        }
    )
    return DebugResult(
        record, sample, model, forward, gradient_norms, selected_checkpoint
    )
