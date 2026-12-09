"""The VS Code debug configurations point at files that exist and estimators that load."""

import json
import re
from pathlib import Path

from nr_ul_sim.parameters import available_estimators, load_estimator_plugin

ROOT = Path(__file__).resolve().parents[1]


def _launch():
    text = (ROOT / ".vscode" / "launch.json").read_text()
    text = re.sub(r"^\s*//.*$", "", text, flags=re.M)  # JSON with // comment lines
    return json.loads(text)


def test_programs_and_plugins_exist():
    for cfg in _launch()["configurations"]:
        prog = cfg.get("program", "")
        if prog.startswith("${workspaceFolder}/"):
            assert (ROOT / prog.removeprefix("${workspaceFolder}/")).is_file(), prog
        args = cfg.get("args", [])
        for i, a in enumerate(args):
            if a == "--ce-plugin":
                assert (ROOT / args[i + 1]).is_file(), args[i + 1]


def test_estimator_choices_are_registered():
    load_estimator_plugin(ROOT / "experiments" / "ce_zoo" / "plugin.py")
    load_estimator_plugin(ROOT / "experiments" / "channelformer" / "plugin.py")
    names = set(available_estimators())
    inputs = {i["id"]: i for i in _launch()["inputs"]}
    for name in inputs["estimator"]["options"]:
        assert name in names, name
