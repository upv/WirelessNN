"""ce_zoo DelayWindow against nr_ul_sim ls_hard_window / ls_soft_window on one rx antenna.

The hard window is the same computation in both places. The soft window is too,
except for the noise floor: the simulator uses
``s2 = max(err_var / M, median floor)``, while the zoo slice has no noise
variance and uses the outside-window median alone. The two soft estimates
agree only while that median stays above the thermal floor.
"""

import sys
from pathlib import Path

import pytest
import torch

from nr_ul_sim import NRUplinkSimulator, SimConfig
from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.paper_ce import BlockEstimator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "ce_zoo"))
from models import DelayWindow, estimate_slices  # noqa: E402


def _thermal_bound_active(est, h_blk, err_blk) -> bool:
    """True if any stream's median floor sits below the thermal LS variance.

    Same quantities as ``WindowedLSChannelEstimator._tap_statistics`` in soft
    ``outside`` mode: tap power ``P_k``, thermal floor ``err_var / M``, and the
    Wilson-Hilferty-corrected median of the taps outside the window.
    """
    taps = torch.fft.ifft(h_blk, dim=-1)
    m = taps.shape[-1]
    power = taps.abs().square().mean(dim=(1, 2, 5), keepdim=True)
    thermal = err_blk.mean(dim=(1, 2, 5), keepdim=True) / m
    outside = est._window.to(taps.device) == 0
    if int(outside.sum()) < 8:
        return False
    k = taps.shape[1] * taps.shape[2] * taps.shape[5]
    correction = (1.0 - 1.0 / (9.0 * k)) ** 3
    floor = power[..., outside].quantile(0.5, dim=-1, keepdim=True) / correction
    return bool((floor < thermal).any())


@pytest.mark.parametrize("snr", [0.0, 20.0])
def test_delay_window_matches_simulator(snr):
    cfg = SimConfig(num_prb=24, fft_size=512, batch_size=2, max_mc_iter=1, num_target_bit_errors=1,
                    receivers=("lmmse",), channel_estimators=("ls_hard_window", "ls_soft_window"),
                    snr_db=[snr], iot_db=[0.0], seed=3, num_rx_ant=1)
    sim = NRUplinkSimulator(cfg)
    slot = sim.generate_slot(2, snr, 0.0)
    sim.estimate_csi(slot)
    est = BlockEstimator(*estimator_args(sim.transmitter))
    h_blk, _ = est.blocks(slot["y"], slot["no"])
    y_p = est._extract_pilots(slot["y"])
    h_p, err_p = est.estimate_at_pilot_locations(y_p, slot["no"])
    err_blk = est._block_estimates(torch.broadcast_to(err_p, h_p.shape).to(h_p.dtype)).real
    bound_active = _thermal_bound_active(est, h_blk, err_blk)
    shape = h_blk.shape
    blk = h_blk.reshape(-1, shape[-2], shape[-1])
    for mode in ("hard", "soft"):
        net = DelayWindow(mode=mode, dmrs=tuple(est.dmrs_syms), nd=shape[-2], n_sym=est.num_sym)
        net = net.to(blk.device)
        out = estimate_slices(net, blk)
        ref = slot["csi"][f"ls_{mode}_window"][0].reshape(out.shape).to(out.dtype)
        rel = (out - ref).abs().pow(2).mean() / ref.abs().pow(2).mean()
        # Soft estimates differ only while the simulator's thermal floor is active.
        if mode == "soft" and bound_active:
            continue
        assert float(rel) < 1e-8, (mode, float(rel), bound_active)
