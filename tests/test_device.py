"""SimConfig.device: explicit CPU / CUDA selection without silent fallback."""

import pytest
import torch

import nr_ul_sim.simulator as simulator
from nr_ul_sim import NRUplinkSimulator, SimConfig
from nr_ul_sim.cli import build_parser, config_from_args


def test_device_is_validated():
    assert SimConfig().device == "auto"
    assert SimConfig(device="CPU").device == "cpu"
    with pytest.raises(ValueError, match="device"):
        SimConfig(device="tpu")


def test_cpu_is_honoured_even_with_cuda():
    assert simulator._select_device("cpu") == torch.device("cpu")
    sim = NRUplinkSimulator(SimConfig(num_prb=8, fft_size=128, device="cpu"))
    assert sim.device.type == "cpu"


def test_unusable_cuda(monkeypatch):
    monkeypatch.setattr(simulator, "_cuda_error", lambda: "no driver")
    assert simulator._select_device("auto") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="no driver"):
        simulator._select_device("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_when_available():
    assert simulator._select_device("cuda") == torch.device("cuda")
    assert simulator._select_device("auto") == torch.device("cuda")


def test_cli_device_option():
    parser = build_parser()
    assert config_from_args(parser.parse_args(["--quick"])).device == "auto"
    assert config_from_args(parser.parse_args(["--quick", "--device", "cpu"])).device == "cpu"
    with pytest.raises(SystemExit):
        parser.parse_args(["--device", "tpu"])
