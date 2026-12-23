"""Locked output reuse and reversible cleanup for laboratory artifacts.

Every DenoiseRx laboratory step (channel bank, dataset, statistics) reads
source directories and writes one output directory. This module provides:

* :func:`disjoint`: outputs and inputs must not be equal or nested.
* :func:`source_lock`: hold the writer lock of a source while reading it, so
  it cannot change mid-read.
* :func:`output_directory`: hold the writer lock of the output and apply the
  ``existing`` policy: ``error`` (refuse a non-empty directory), ``reuse``
  (channel banks only; saved channels are verified and kept) or ``archive``
  (move the previous contents to a sibling ``<name>.archive-<UTC stamp>-<id>``
  directory; nothing is deleted).

Ownership evidence is never moved or removed: the root ``.writer.lock`` stays,
and other tools' markers (workers.lock, .workers.lock, .writer.recovery) or an
interrupted archive (``.archive-in-progress.json``) stop the operation for
manual inspection. An output directory is tagged with
``.denoiserx-output.json`` = {"schema": 1, "kind": kind}; only recognised
directories of the same kind are reused or archived.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

from wp_study.core import write_json
from wp_study.locking import lock

MARKER = ".denoiserx-output.json"
PENDING = ".archive-in-progress.json"


def disjoint(output, *sources):
    """Never archive an input or place outputs inside an input bank."""
    out = Path(output).resolve()
    for source in sources:
        src = Path(source).resolve()
        if out == src or out in src.parents or (src.is_dir() and src in out.parents):
            raise ValueError("Output and inputs must be separate, non-nested paths")


def _check_markers(root):
    """Refuse to continue while a foreign ownership marker or an unfinished archive is present."""
    for name in ("workers.lock", ".workers.lock", ".writer.recovery", PENDING):
        if (root / name).exists() or (root / name).is_symlink():
            raise RuntimeError(f"Protected marker exists: {root / name}; inspect before proceeding")


def _recognized(root, kind):
    """True if ``root`` holds laboratory output of ``kind`` (tagged, or in the original untagged layout)."""
    marker = root / MARKER
    if marker.is_file() and not marker.is_symlink():
        return json.loads(marker.read_text()) == dict(schema=1, kind=kind)
    # Recognize the original published laboratory format without upgrading locks.
    try:
        if kind == "channels":
            cfg = json.loads((root / "config.json").read_text())
            return cfg.get("schema") == 1 and (root / "channels").is_dir()
        if kind == "dataset":
            meta = json.loads((root / "manifest.json").read_text())
            return meta.get("schema") == 1 and meta.get("complete") is True and "records" in meta and "config" in meta
        return (root / "README.md").is_file() and isinstance(json.loads((root / "statistics.json").read_text()), list)
    except (OSError, ValueError, AttributeError):
        return False


@contextmanager
def source_lock(path):
    """Hold the writer lock of an existing, real (non-symlink) source directory while it is read."""
    root = Path(path)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected a real source directory: {root}")
    with lock(root):
        _check_markers(root)
        yield root


@contextmanager
def output_directory(path, kind, existing="error"):
    """Archive contents under the same writer lock; never delete ownership evidence.

    Args:
        path: output directory (created if missing; must not be a symlink).
        kind: "channels", "dataset" or "statistics".
        existing: "error", "archive", or "reuse" (channels only).

    Yields:
        the locked output directory, tagged with :data:`MARKER`.
    """
    if existing not in ("error", "reuse", "archive") or (existing == "reuse" and kind != "channels"):
        raise ValueError("Use error/archive, or reuse for a channel bank")
    root = Path(path)
    if root.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    existed = root.exists()
    root.mkdir(parents=True, exist_ok=True)
    with lock(root):
        _check_markers(root)
        children = [p for p in root.iterdir() if p.name != ".writer.lock"]
        if existing == "error" and (existed or children):
            raise FileExistsError(f"Output exists: {root}; choose existing='archive' explicitly")
        if children and not _recognized(root, kind):
            raise ValueError("Refusing to reuse/archive an unrecognized output directory")
        if children and existing == "archive":
            # Refuse nested markers too: another tool may own part of the tree.
            if any(p.name in (".writer.lock", "workers.lock", ".workers.lock", ".writer.recovery")
                   for p in root.rglob("*") if p.parent != root):
                raise RuntimeError("Nested ownership marker exists; no archive performed")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            archive = root.with_name(f"{root.name}.archive-{stamp}-{uuid.uuid4().hex[:8]}")
            archive.mkdir(exist_ok=False)
            # If interrupted mid-move, preserve both sides and require inspection.
            # The PENDING record lists the archive path and the files to move; it
            # is removed only after every rename succeeded, and while it exists
            # _check_markers blocks every later run on this directory.
            write_json(root / PENDING, dict(archive=str(archive.resolve()), files=[p.name for p in children]))
            for child in children:
                child.rename(archive / child.name)
            (root / PENDING).unlink()
            print(f"Previous {kind} output archived to {archive}", flush=True)
        write_json(root / MARKER, dict(schema=1, kind=kind))
        yield root
