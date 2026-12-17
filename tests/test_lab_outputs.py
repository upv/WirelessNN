"""Reversible cleanup must not move active inputs or uncertain ownership evidence."""
import json
from pathlib import Path
import pytest
from denoiserx_lab.outputs import MARKER, PENDING, disjoint, output_directory
from wp_study.locking import lock


def test_archive_preserves_old_data_and_lock(tmp_path):
    out = tmp_path / "dataset"
    with output_directory(out, "dataset"):
        (out / "sample.npz").write_bytes(b"old")
    with output_directory(out, "dataset", "archive"):
        assert (out / ".writer.lock").exists()
        assert not (out / "sample.npz").exists()
        archive, = tmp_path.glob("dataset.archive-*")
        assert (archive / "sample.npz").read_bytes() == b"old"
        assert not (archive / ".writer.lock").exists()
        (out / "sample.npz").write_bytes(b"new")
    assert (out / "sample.npz").read_bytes() == b"new"
    assert not (out / ".writer.lock").exists()


@pytest.mark.parametrize("marker", [".writer.lock", "workers.lock", ".workers.lock", ".writer.recovery", PENDING])
def test_unknown_marker_is_preserved(tmp_path, marker):
    out = tmp_path / "dataset"
    out.mkdir()
    (out / MARKER).write_text(json.dumps(dict(schema=1, kind="dataset")))
    (out / marker).write_text("12345")
    with pytest.raises(RuntimeError):
        with output_directory(out, "dataset", "archive"):
            pytest.fail("must refuse")
    assert (out / marker).read_text() == "12345"
    assert not list(tmp_path.glob("dataset.archive-*"))


def test_active_owner_and_nested_marker_are_preserved(tmp_path):
    out = tmp_path / "dataset"
    with output_directory(out, "dataset"):
        saved = (out / ".writer.lock").read_bytes()
        with pytest.raises(RuntimeError):
            with output_directory(out, "dataset", "archive"):
                pass
        assert (out / ".writer.lock").read_bytes() == saved
    (out / "nested").mkdir()
    (out / "nested/.writer.lock").write_text("123")
    with pytest.raises(RuntimeError, match="Nested"):
        with output_directory(out, "dataset", "archive"):
            pass


def test_unknown_directory_and_wrong_kind_are_not_archived(tmp_path):
    out = tmp_path / "other"
    out.mkdir()
    (out / "important.txt").write_text("keep")
    with pytest.raises(ValueError, match="unrecognized"):
        with output_directory(out, "dataset", "archive"):
            pass
    assert (out / "important.txt").read_text() == "keep"
    with output_directory(tmp_path / "bank", "channels"):
        pass
    with pytest.raises(ValueError, match="unrecognized"):
        with output_directory(tmp_path / "bank", "dataset", "archive"):
            pass


def test_interrupted_archive_is_not_silently_retried(tmp_path, monkeypatch):
    out = tmp_path / "dataset"
    with output_directory(out, "dataset"):
        (out / "sample.npz").write_bytes(b"keep")
    original = Path.rename
    def fail(source, target):
        if source.name == "sample.npz":
            raise KeyboardInterrupt
        return original(source, target)
    with monkeypatch.context() as m:
        m.setattr(Path, "rename", fail)
        with pytest.raises(KeyboardInterrupt):
            with output_directory(out, "dataset", "archive"):
                pass
    assert (out / PENDING).exists()
    assert (out / "sample.npz").read_bytes() == b"keep"
    assert not (out / ".writer.lock").exists()
    with pytest.raises(RuntimeError, match="Protected"):
        with output_directory(out, "dataset", "archive"):
            pass


def test_input_overlap_and_symlinks_refused(tmp_path):
    source = tmp_path / "bank"
    source.mkdir()
    for out in (tmp_path, source, source / "nested"):
        with pytest.raises(ValueError):
            disjoint(out, source)
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        with output_directory(alias, "channels", "archive"):
            pass


def test_incomplete_legacy_dataset_is_not_archived(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(schema=1, complete=False, records=[], config={})))
    with pytest.raises(ValueError, match="unrecognized"):
        with output_directory(tmp_path, "dataset", "archive"):
            pass


def test_busy_source_prevents_output_cleanup(tmp_path):
    from denoiserx_lab.workflow import generate_dataset
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    bank, out = tmp_path / "bank", tmp_path / "dataset"
    bank.mkdir()
    with output_directory(out, "dataset"):
        (out / "sample.npz").write_bytes(b"preserve")
    with lock(bank):
        with pytest.raises(RuntimeError, match="Writer lock exists"):
            generate_dataset(cfg, bank, out, existing="archive")
    assert (out / "sample.npz").read_bytes() == b"preserve"
    assert not list(tmp_path.glob("dataset.archive-*"))


def test_error_policy_rechecks_contents_after_lock_acquisition(tmp_path, monkeypatch):
    out = tmp_path / "dataset"
    with output_directory(out, "dataset"):
        (out / "sample.npz").write_bytes(b"first writer")
    original = Path.exists
    first_check = True
    def stale_exists(path):
        nonlocal first_check
        if path == out and first_check:
            first_check = False
            return False  # Another writer finishes before this caller acquires the lock.
        return original(path)
    monkeypatch.setattr(Path, "exists", stale_exists)
    with pytest.raises(FileExistsError):
        with output_directory(out, "dataset", "error"):
            pass
    assert (out / "sample.npz").read_bytes() == b"first writer"
