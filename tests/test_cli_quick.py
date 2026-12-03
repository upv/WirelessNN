"""--quick picks a PRB count the plugin estimators can run on, and keeps an explicit one."""

from pathlib import Path

from nr_ul_sim.cli import build_parser, config_from_args

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = str(ROOT / "examples" / "my_estimator_plugin.py")


def cfg(*argv):
    return config_from_args(build_parser().parse_args(list(argv)))


def test_quick_default_8_prb():
    assert cfg("--quick").num_prb == 8


def test_quick_with_plugin_12_prb():
    assert cfg("--quick", "--ce-plugin", PLUGIN, "--estimators", "ls_lin,my_smooth_ls").num_prb == 12


def test_quick_keeps_explicit_prb():
    assert cfg("--quick", "--num-prb", "16").num_prb == 16


def test_default_68_prb():
    assert cfg().num_prb == 68


def test_slot_layout_options():
    c = cfg("--mapping-type", "B", "--num-ofdm-symbols", "13", "--dmrs-additional-position", "2")
    assert (c.mapping_type, c.num_ofdm_symbols, c.dmrs_additional_position) == ("B", 13, 2)
    d = cfg()
    assert (d.mapping_type, d.num_ofdm_symbols, d.dmrs_additional_position) == ("A", 14, 1)
