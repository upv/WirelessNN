"""The shipped ce_zoo and Channelformer checkpoints load, match the DMRS symbols of their
slot layout and estimate a simulated 20 dB slot of that layout (CDL-C)."""

import math
import sys
from pathlib import Path

import pytest
import torch

from nr_ul_sim import NRUplinkSimulator, SimConfig
from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.paper_ce import BlockEstimator

ROOT = Path(__file__).resolve().parents[1]
ZOO = ROOT / "experiments" / "ce_zoo"
CF = ROOT / "experiments" / "channelformer"
sys.path.insert(0, str(ZOO))
sys.path.insert(0, str(CF))
import model as cf_model  # noqa: E402
import models as zoo_models  # noqa: E402

LAYOUTS = {   # SimConfig of the training data, small band
    "4x2": dict(num_prb=16, fft_size=512, num_rx_ant=4, num_ue_ant=2, num_layers=2),
    "stand": dict(num_prb=24, fft_size=512, num_rx_ant=2, num_ue_ant=1, num_layers=1,
                  carrier_frequency=3.6e9, mapping_type="B", num_ofdm_symbols=13,
                  dmrs_additional_position=2),
}
CKPTS = [("4x2", p) for p in sorted((ZOO / "weights").glob("*.pt"))] + \
        [("stand", p) for p in sorted((ZOO / "weights_stand").glob("*.pt"))] + \
        [("4x2", CF / "weights" / "channelformer_4x2.pt"), ("stand", CF / "weights" / "channelformer_stand_2x2.pt")]


def slot_slices(layout, snr=20.0):
    cfg = SimConfig(channel="cdl-c", batch_size=2, max_mc_iter=1, receivers=("lmmse",),
                    channel_estimators=("ls_lin",), snr_db=[snr], iot_db=[0.0], seed=5, **LAYOUTS[layout])
    sim = NRUplinkSimulator(cfg)
    est = BlockEstimator(*estimator_args(sim.transmitter))
    with torch.no_grad():
        slot = sim.generate_slot(2, snr, 0.0)
        no = torch.tensor(slot["no"], device=slot["y"].device, dtype=slot["y"].real.dtype)
        h_blk, _ = est.blocks(slot["y"], no)
        h = sim.true_channel(slot["h"])
    return (h_blk.reshape(-1, *h_blk.shape[-2:]).cpu(), h.reshape(-1, *h.shape[-2:]).cpu(),
            tuple(int(s) for s in est.dmrs_syms))


def nmse_db(h_hat, h):
    return 10 * math.log10(float((h_hat - h).abs().square().sum() / h.abs().square().sum()))


@pytest.mark.parametrize("layout,path", CKPTS, ids=[f"{lay}-{p.stem}" for lay, p in CKPTS])
def test_checkpoint_estimates_its_layout(layout, path):
    blk, h, dmrs = slot_slices(layout)
    state = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        if "class" in state:                                   # ce_zoo
            assert tuple(state["config"]["dmrs"]) == dmrs
            h_hat = zoo_models.estimate_slices(zoo_models.from_checkpoint(state), blk)
        else:                                                  # Channelformer
            net = cf_model.Channelformer(**state["config"])
            net.load_state_dict(state["state_dict"])
            assert net.n_heads == len(dmrs)
            if state.get("layout"):
                assert tuple(state["layout"]["dmrs_symbols"]) == dmrs
            h_hat = cf_model.estimate_slices(net.eval(), blk)
    assert h_hat.shape == h.shape
    assert nmse_db(h_hat, h) < -8.0, nmse_db(h_hat, h)
