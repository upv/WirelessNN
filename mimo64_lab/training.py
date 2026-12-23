"""Train on channel-grouped shards and select the best validation checkpoint.

Training stage of the MIMO64 laboratory. Each saved shard is one optimizer
step on ``receiver.losses`` (settings.LOSS: channel NMSE, or the bit BCE after
CE -> LMMSE -> LLRs). The checkpoint with the lowest mean validation loss is
kept as RUN/training/<id>/best.pt and RUN/latest_training.json points to it.
"""

import random
import uuid

import torch

from mimo64_lab import settings as S
from mimo64_lab.configuration import initialize
from mimo64_lab.dataset import load_sample, manifest
from mimo64_lab.model import build_model
from mimo64_lab.receiver import losses
from wp_study.core import checksum, write_json
from wp_study.locking import lock
from wp_study.physics import environment


def train_epoch(net, optimizer, root, records, epoch):
    """One deterministic shuffle, one optimizer update per saved shard.

    The shard order is a Python ``random.Random(SEED + epoch)`` shuffle;
    gradients are clipped to a global L2 norm of 1 before every Adam step.

    Returns:
        Mean training loss over the shards of this epoch.
    """
    net.train()
    ordered_records = list(records)
    random.Random(S.SEED + epoch).shuffle(ordered_records)
    total_loss = 0.0

    for record in ordered_records:
        sample = load_sample(root, record)
        modulation = record["row"]["modulation"]
        optimizer.zero_grad(set_to_none=True)

        # Break here to inspect a training shard before forward/backward.
        loss, nmse = losses(net, sample, modulation)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(),
            1.0,
            error_if_nonfinite=True,
        )
        optimizer.step()
        total_loss += float(loss.detach())

    return total_loss / len(ordered_records)


@torch.no_grad()
def validate_epoch(net, root, records):
    """Average the selected objective across held-out validation shards."""
    net.eval()
    total_loss = 0.0
    for record in records:
        sample = load_sample(root, record)
        loss, nmse = losses(net, sample, record["row"]["modulation"])
        total_loss += float(loss)
    return total_loss / len(records)


def train():
    """Start a fresh training run; existing sample/checkpoint files are preserved.

    Restarting this entry does not restore optimizer state. The writer lock covers
    training and the final pointer update, but no interactive plot presentation.
    """
    if S.EPOCHS < 1 or S.SLICE_CHUNK < 1 or S.LEARNING_RATE <= 0:
        raise ValueError("Positive epochs, chunk size and learning rate required")
    root = initialize()
    with lock(root, recover_dead_local=S.RECOVER_DEAD_LOCAL_LOCK):
        data = manifest(root)
        train_records = [row for row in data["records"] if row["split"] == "train"]
        validation_records = [row for row in data["records"] if row["split"] == "val"]
        if not train_records or not validation_records:
            raise ValueError("Training requires nonempty train and validation splits")

        # Initialize from the same seed and pilot geometry on every invocation.
        torch.manual_seed(S.SEED)
        first_sample = load_sample(root, train_records[0])
        dmrs = first_sample["dmrs_symbols"].tolist()
        net = build_model(S.MODEL_WIDTH, dmrs).to(S.DEVICE)
        optimizer = torch.optim.Adam(net.parameters(), lr=S.LEARNING_RATE)
        output = root / "training" / uuid.uuid4().hex[:12]
        output.mkdir(parents=True)
        training_config = dict(
            epochs=S.EPOCHS,
            learning_rate=S.LEARNING_RATE,
            loss=S.LOSS,
            model_width=S.MODEL_WIDTH,
            slice_chunk=S.SLICE_CHUNK,
            dataset_manifest_sha256=checksum(root / "manifest.json"),
            environment=environment(),
        )
        write_json(output / "training_config.json", training_config)

        history = []
        best_validation_loss = float("inf")
        for epoch in range(S.EPOCHS):
            train_loss = train_epoch(net, optimizer, root, train_records, epoch)
            validation_loss = validate_epoch(net, root, validation_records)
            metrics = dict(
                epoch=epoch + 1, train_loss=train_loss, val_loss=validation_loss
            )
            history.append(metrics)
            write_json(output / "history.json", history)
            print(metrics, flush=True)

            # Keep the strictly best validation epoch; write-then-rename so a
            # crash never leaves a partial best.pt.
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                checkpoint_data = dict(
                    state_dict=net.state_dict(),
                    width=S.MODEL_WIDTH,
                    dmrs=dmrs,
                    loss=S.LOSS,
                    spec=data["spec"],
                    epoch=epoch + 1,
                )
                temporary = output / "best.tmp"
                torch.save(checkpoint_data, temporary)
                temporary.replace(output / "best.pt")

        # Publish the pointer only after all epochs and the best checkpoint exist.
        write_json(
            root / "latest_training.json", dict(directory=str(output.relative_to(root)))
        )
    return output
