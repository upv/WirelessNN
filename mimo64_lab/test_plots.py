"""Saved report readability and display behavior across headless/IDE modes."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from html.parser import HTMLParser
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from mimo64_lab.plots import show_results
from mimo64_lab import run_show_results as viewer


@pytest.fixture
def images(tmp_path):
    for metric in ("bler", "nmse"):
        plt.imsave(tmp_path / f"{metric}_cdl-c_qpsk.png", np.ones((12, 16, 3)))
    return tmp_path


def test_headless_gallery_references_readable_images(images, capsys):
    class Images(HTMLParser):
        def __init__(self):
            super().__init__()
            self.sources = []

        def handle_starttag(self, tag, attrs):
            if tag == "img":
                self.sources.append(dict(attrs)["src"])

    gallery = show_results(images)
    parser = Images()
    parser.feed(gallery.read_text())
    assert len(parser.sources) == 2
    for source in parser.sources:
        assert plt.imread(images / source).shape[:2] == (12, 16)
    assert "cannot open plot windows" in capsys.readouterr().out
    assert not plt.get_fignums()


def test_show_disabled_never_calls_gui(images, monkeypatch):
    def fail(**kwargs):
        pytest.fail("GUI must not be used")

    monkeypatch.setattr(plt, "show", fail)
    assert show_results(images, show=False).exists()


def test_ide_nonblocking_show_keeps_figures(images, monkeypatch):
    # Only the backend label/show are simulated; PNG reading and figures are real.
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "module://ide_test")
    calls = []
    monkeypatch.setattr(plt, "show", lambda **kwargs: calls.append(kwargs))
    try:
        show_results(images)
        assert calls == [{"block": True}]
        numbers = plt.get_fignums()
        assert len(numbers) == 1
        assert sum(len(ax.images) for ax in plt.figure(numbers[0]).axes) == 2
    finally:
        plt.close("all")


def test_gui_failure_preserves_gallery_and_closes_own_figures(
    images, monkeypatch, capsys
):
    unrelated = plt.figure()
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "module://ide_test")

    def unavailable(**kwargs):
        raise RuntimeError("No display available")

    monkeypatch.setattr(plt, "show", unavailable)
    try:
        assert show_results(images).exists()
        assert plt.get_fignums() == [unrelated.number]
        assert "Saved PNGs and gallery remain available" in capsys.readouterr().out
    finally:
        plt.close(unrelated)


def test_empty_directory_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="run evaluation first"):
        show_results(tmp_path)


def test_viewer_latest_completed_and_relative_directory(images, monkeypatch):
    root = images / "run"
    old = root / "evaluation" / "old"
    new = root / "evaluation" / "new"
    unfinished = root / "evaluation" / "unfinished"
    for folder in (old, new, unfinished):
        folder.mkdir(parents=True)
    for folder in (old, new):
        (folder / "REPORT.md").write_text("Complete")
    import os

    os.utime(old / "REPORT.md", ns=(1, 1))
    monkeypatch.setattr(viewer.S, "RUN", root)
    monkeypatch.setattr(viewer.S, "ROOT", images)
    monkeypatch.setattr(viewer, "RESULT_DIRECTORY", None)
    monkeypatch.setattr(viewer, "show_results", lambda directory, show: directory)
    assert viewer.run() == new
    monkeypatch.setattr(viewer, "RESULT_DIRECTORY", "run/evaluation/old")
    monkeypatch.chdir("/tmp")
    assert viewer.run() == old
