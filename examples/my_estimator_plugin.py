"""A complete channel-estimator plugin in 30 lines (used by examples/06_custom_estimator.py).

It registers `my_smooth_ls`: the despread DMRS LS values (one per 4 subcarriers) are
averaged with their two neighbours in frequency, then interpolated linearly in frequency
and time like `ls_lin`. Replace `process` with your own model.

Use it from the command line as well:
    python -m nr_ul_sim --quick --ce-plugin examples/my_estimator_plugin.py --estimators ls_lin,my_smooth_ls
"""

import torch

from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.paper_ce import BlockEstimator
from nr_ul_sim.parameters import register_estimator


class SmoothLS(BlockEstimator):
    def process(self, h_blk, var):
        """h_blk: despread LS blocks [B, 1, Rx, Tx, Streams, Nd, M] (complex);
        var: their error variance per slot [B]. Return the channel on the full grid
        [B, 1, Rx, Tx, Streams, symbols, subcarriers] and its error variance (same shape)."""
        padded = torch.cat([h_blk[..., :1], h_blk, h_blk[..., -1:]], dim=-1)
        smooth = (padded[..., :-2] + padded[..., 1:-1] + padded[..., 2:]) / 3
        h_hat = self.interp_grid(smooth)
        err = (var / 3).reshape(-1, *[1] * (h_hat.dim() - 1))
        return h_hat, torch.broadcast_to(err, h_hat.shape).to(h_hat.real.dtype).contiguous()


register_estimator(
    "my_smooth_ls",
    lambda transmitter, cfg: SmoothLS(*estimator_args(transmitter)),
    "LS smoothed over 3 DMRS blocks, then linear interpolation (examples/my_estimator_plugin.py)",
)
