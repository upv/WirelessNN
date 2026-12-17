"""Full-slot alignment, BCE differentiation and portable channel artifacts."""
import json
import numpy as np
import pytest
import torch
from denoiserx_lab.workflow import generate_channels, generate_dataset, debug_sample, channel_statistics


@pytest.mark.parametrize("scenario,modulation", [("1UE1L", "qpsk"), ("1UE2L", "qam16"), ("2UE4L", "qam64")])
def test_full_slot_bce(tmp_path, scenario, modulation):
    cfg = dict(channels=["cdl-c"], scenarios=[scenario], modulations=[modulation],
               drops_per_cell=1, num_prb=4, fft_size=64, estimators=["ls_lin"])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    generate_channels(path, tmp_path / "bank")
    generate_dataset(path, tmp_path / "bank", tmp_path / "dataset", [-5.], 2)
    state = debug_sample(tmp_path / "dataset")
    assert state["metrics"]["gradient_norm"] > 0
    assert state["x_hat"].shape == state["sample"]["x_data"].shape
    from sionna.phy.mapping import Mapper
    from sionna.phy.nr import LayerMapper, LayerDemapper
    sample = state["sample"]
    bits = sample["data_bits"].shape[-1]
    mapper = Mapper("qam", bits, device="cpu")
    layers = sample["x_data"].shape[2]
    layer_mapper = LayerMapper(layers, device="cpu")
    expected = layer_mapper(mapper(sample["coded_bits"]))
    torch.testing.assert_close(expected, sample["x_data"])
    restored = LayerDemapper(layer_mapper, num_bits_per_symbol=bits, device="cpu")(
        sample["data_bits"].flatten(-2))
    torch.testing.assert_close(restored, sample["coded_bits"])
    reports = channel_statistics(tmp_path / "bank", tmp_path / "stats")
    assert reports[0]["frequency_correlation"][0] == pytest.approx(1.)
    assert reports[0]["symbol_correlation"][0] == pytest.approx(1.)
    assert reports[0]["mean_power"] == pytest.approx(1., abs=1e-5)
    with pytest.raises(FileExistsError):
        generate_dataset(path, tmp_path / "bank", tmp_path / "dataset", [-5.], 2)
    sample_file = next((tmp_path / "dataset").glob("sample*.npz"))
    with sample_file.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        debug_sample(tmp_path / "dataset")
