"""Physics and end-to-end checks for the single-port DMRS teaching lab."""
import json

import numpy as np
import pytest
import torch

from nr_ul_sim.dmrs_lab import (
    METHODS, PilotEstimator, build_parser, interpolation_weights, main,
    make_config, region_masks, validate_args, wilson_interval,
)
from nr_ul_sim.simulator import NRUplinkSimulator


@pytest.mark.parametrize("method", METHODS)
def test_constant_channel_and_single_pilot(method):
    w = interpolation_weights([2, 5, 11], 14, method)
    np.testing.assert_allclose(w @ np.full(3, 2+3j), 2+3j)
    np.testing.assert_array_equal(interpolation_weights([2], 14, method), np.ones((14, 1)))


def test_affine_extrapolation_and_hold_edges():
    p = np.array([2, 5, 11])
    h = (1+2j)*p + 3j
    extrap = interpolation_weights(p, 14, "linear_extrapolate") @ h
    np.testing.assert_allclose(extrap, (1+2j)*np.arange(14)+3j, atol=1e-14)
    hold = interpolation_weights(p, 14, "linear_hold") @ h
    np.testing.assert_allclose(hold[2:12], extrap[2:12])
    assert hold[0] == h[0] and hold[-1] == h[-1]
    w = interpolation_weights(p, 14, "linear_extrapolate")
    assert (w[0] < 0).any() and np.sum(w[0]**2) > 1  # edge noise amplification


@pytest.mark.parametrize("positions", [[], [3, 2], [2, 2], [-1], [14], [np.nan]])
def test_invalid_coordinates(positions):
    with pytest.raises(ValueError):
        interpolation_weights(positions, 14, "nearest")


@pytest.mark.parametrize("argv", [
    ["--length", "2", "--positions", "3"], ["--slots", "0"],
    ["--snr", "nan"], ["--speeds", "-1"], ["--delays", "inf"],
    ["--positions", "0", "0"], ["--seed", "-1"], ["--threads", "0"],
])
def test_invalid_options(argv):
    with pytest.raises(ValueError):
        validate_args(build_parser().parse_args(argv))


def simulator(*argv):
    args = validate_args(build_parser().parse_args(["--quick", "--rx-ant", "1", *argv]))
    return NRUplinkSimulator(make_config(args, args.positions[0], args.speeds[0], args.delays[0]))


@pytest.mark.parametrize("mapping,length,position,cdm", [
    ("A", 1, 0, 1), ("A", 1, 1, 2), ("A", 1, 2, 1), ("A", 1, 3, 2),
    ("B", 1, 3, 1), ("A", 2, 0, 1), ("A", 2, 1, 2), ("B", 2, 1, 1),
])
def test_layout_ls_recovers_affine_complex_channel(mapping, length, position, cdm):
    sim = simulator("--mapping", mapping, "--length", str(length),
                    "--positions", str(position), "--cdm-groups", str(cdm))
    est = PilotEstimator(sim, "linear_extrapolate", "linear_extrapolate")
    ns, nf = sim.rx.pilot_grid.shape[-2:]
    t = torch.arange(ns, device=sim.device)[:, None]
    f = torch.arange(nf, device=sim.device)[None, :]
    # One DMRS symbol cannot identify a time slope.
    truth = 1+.01j*f + (.02+.01j)*t*(len(est.symbols) > 1)
    used = truth * sim.rx.pilot_grid[0, 0].to(sim.device)
    y = torch.nn.functional.pad(used, sim.cfg.guard_carriers)[None, None, None]
    h, variance = est(y, 0.)
    torch.testing.assert_close(h[0, 0, 0, 0, 0], truth, atol=2e-6, rtol=2e-6)
    assert variance.count_nonzero() == 0
    regions = region_masks(sim)
    assert not (regions["interior"] & regions["edges"]).any()
    np.testing.assert_array_equal(regions["data"], regions["interior"] | regions["edges"])


def test_noise_variance_matches_monte_carlo():
    sim = simulator("--positions", "1")
    est = PilotEstimator(sim, "linear_extrapolate", "linear_extrapolate")
    torch.manual_seed(912)
    shape = (3000, 1, 1, 14, sim.cfg.fft_size)
    noise = torch.randn(shape, dtype=torch.complex64, device=sim.device) * .5
    h, variance = est(noise, .25)
    empirical = h.abs().square().mean(dim=0)
    torch.testing.assert_close(empirical, variance[0].expand_as(empirical), rtol=.09, atol=.01)


def test_zero_errors_has_nonzero_upper_confidence_bound():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0 and .27 < hi < .28
    lo, hi = wilson_interval(10, 10)
    assert .72 < lo < .73 and hi == pytest.approx(1)


def test_complete_report_exact_slot_budget_and_repeatability(tmp_path):
    args = ["--quick", "--positions", "1", "--snr", "8", "--slots", "3",
            "--batch-size", "2", "--rx-ant", "1", "--time", "linear_hold", "linear_extrapolate"]
    out = tmp_path / "first"
    main([*args, "--out", str(out)])
    result = json.loads((out / "results.json").read_text())
    assert result["status"] == "complete"
    assert all(r["num_blocks"] == 3 for r in result["rows"])
    assert all(r["num_bits"] == r["tb_bits"] * 3 for r in result["rows"])
    assert result["rows"][-1]["nmse_data"] == 0
    assert all(0 <= r["goodput_bits_per_slot"] <= r["tb_bits"] for r in result["rows"])
    assert (out / "summary.png").stat().st_size > 1000
    html = (out / "index.html").read_text()
    payload = json.loads(html.split('type="application/json">')[1].split('</script>')[0])
    assert payload["rows"] == result["rows"]
    with np.load(out / payload["views"][0]["trace"]) as trace:
        assert trace["truth"].shape == (1, 14, 96)
        np.testing.assert_allclose(trace["estimate_2"], trace["truth"])
        assert trace["time_weights_0"].shape == (14, 2)
    second = tmp_path / "second"
    main([*args, "--out", str(second)])
    assert json.loads((second / "results.json").read_text())["rows"] == result["rows"]
    with pytest.raises(SystemExit):
        main([*args, "--out", str(out)])
    assert json.loads((out / "results.json").read_text()) == result
