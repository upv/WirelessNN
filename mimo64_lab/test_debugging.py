"""Acceptance checks for the inspectable path on real saved smoke shards."""

import pytest
import torch

from mimo64_lab import debugging, receiver, settings as S
from mimo64_lab.dataset import generate, load_sample, manifest
from mimo64_lab.training import train
from wp_study.core import checksum


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    root = tmp_path_factory.mktemp("debug-bank")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(S, "DEVICE", "cpu")
        patch.setattr(S, "RUN", root)
        patch.setattr(S, "PROFILE", "smoke")
        patch.setattr(S, "MODEL_WIDTH", 8)
        patch.setattr(S, "EPOCHS", 1)
        patch.setattr(S, "LOSS", "bce")
        patch.setattr(S, "SHOW_PLOTS", False)
        generate()
        train()
    return root


@pytest.fixture
def configured(bank, monkeypatch):
    monkeypatch.setattr(S, "DEVICE", "cpu")
    monkeypatch.setattr(S, "RUN", bank)
    monkeypatch.setattr(S, "PROFILE", "smoke")
    monkeypatch.setattr(S, "MODEL_WIDTH", 8)
    monkeypatch.setattr(S, "LOSS", "bce")
    return bank


def test_trace_matches_production_and_preserves_bank(configured):
    before = {p: checksum(p) for p in configured.rglob("*") if p.is_file()}
    result = debugging.debug_sample(checkpoint_path="latest")
    expected_loss, expected_nmse = receiver.losses(
        result.model,
        result.sample,
        result.record["row"]["modulation"],
    )
    torch.testing.assert_close(result.forward.loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(result.forward.nmse, expected_nmse, rtol=0, atol=0)
    assert result.forward.estimate.pilots.normalized.shape == (256, 2, 2, 48)
    assert result.forward.estimate.channel.shape == (1, 1, 64, 2, 2, 14, 192)
    assert result.forward.estimate.channel.grad is not None
    assert result.forward.symbols.grad is not None
    assert any(
        value is not None and value > 0 for value in result.gradient_norms.values()
    )
    assert before == {p: checksum(p) for p in configured.rglob("*") if p.is_file()}
    assert not (configured / ".writer.lock").exists()


def test_debug_and_checkpointed_training_have_matching_gradients(configured):
    plain = debugging.debug_sample(
        checkpoint_path="latest", checkpoint_activations=False
    )
    checkpointed = debugging.debug_sample(
        checkpoint_path="latest", checkpoint_activations=True
    )
    for first, second in zip(plain.model.parameters(), checkpointed.model.parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)


def test_nmse_forward_only_and_explicit_checkpoint(configured, monkeypatch):
    monkeypatch.setattr(S, "LOSS", "nmse")
    checkpoint = next((configured / "training").glob("*/best.pt"))
    result = debugging.debug_sample(
        checkpoint_path=checkpoint.relative_to(configured),
        backward=False,
        model_training=False,
    )
    assert result.forward.symbols is None
    assert result.forward.symbol_variance is None
    assert not result.model.training
    assert all(value is None for value in result.gradient_norms.values())
    assert result.forward.loss is result.forward.nmse


def test_bad_selection_or_missing_checkpoint_never_falls_back(configured):
    with pytest.raises(ValueError, match="SAMPLE_INDEX"):
        debugging.debug_sample(sample_index=-1)
    with pytest.raises(FileNotFoundError):
        debugging.debug_sample(checkpoint_path="missing.pt")


def test_custom_model_wrong_grid_is_rejected(configured):
    record = manifest(configured)["records"][0]
    sample = load_sample(configured, record)
    with pytest.raises(ValueError, match="Estimator output"):
        receiver.estimate(torch.nn.Identity(), sample)


def test_debug_entry_and_smoke_import_are_side_effect_free(configured, monkeypatch):
    from mimo64_lab import run_debug, run_smoke

    import importlib

    before = S.RUN
    importlib.reload(run_smoke)
    assert S.RUN == before
    monkeypatch.setattr(run_debug, "CHECKPOINT", "latest")
    monkeypatch.setattr(run_debug, "BACKWARD", False)
    result = run_debug.run()
    assert result.checkpoint is not None
    assert all(value is None for value in result.gradient_norms.values())
