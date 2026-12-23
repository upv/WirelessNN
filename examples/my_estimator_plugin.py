"""A complete channel-estimator plugin in 30 lines (used by examples/06_custom_estimator.py).

It registers `my_smooth_ls`: the despread DMRS LS values (one per 4 subcarriers) are
averaged with their two neighbours in frequency, then interpolated linearly in frequency
and time like `ls_lin`. Replace `process` with your own model.

Use it from the command line as well:
    python -m nr_ul_sim --quick --ce-plugin examples/my_estimator_plugin.py --estimators ls_lin,my_smooth_ls

What the base class does before `process` is called (nr_ul_sim.paper_ce.BlockEstimator):
Sionna's PUSCH LS estimator computes h_ls = y · conj(p) / |p|² on every DMRS resource
element, the two pilots of each 4-subcarrier block of a CDM group are combined with
their orthogonal cover code (which removes the other layer of the group), and one
value per block is kept. That value sits at subcarrier 4k + c + 1 (c = comb offset of
the CDM group). Its noise variance is N0 / 4: the DMRS is sent with power |p|² = 2
(two CDM groups without data, TS 38.214 Table 6.2.2-1) and two pilots are averaged.

Shapes: B slots, RX gNB antennas, UE UEs, L layers, D DMRS symbols, M = F / 4 blocks
per DMRS symbol, T OFDM symbols, F used subcarriers.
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
        # 3-tap moving average along frequency, h_s[m] = (h[m-1] + h[m] + h[m+1]) / 3,
        # with the edge block repeated so the output keeps M blocks. It trades noise
        # (variance / 3 for independent blocks) for bias on frequency-selective channels.
        padded = torch.cat([h_blk[..., :1], h_blk, h_blk[..., -1:]], dim=-1)   # [.., D, M + 2]
        smooth = (padded[..., :-2] + padded[..., 1:-1] + padded[..., 2:]) / 3  # [.., D, M]
        # Linear interpolation from the block centres to all F subcarriers, then
        # between the DMRS symbols to all T symbols: [B, 1, RX, UE, L, T, F].
        h_hat = self.interp_grid(smooth)
        # Reported error variance: the noise part only, var / 3, per slot, broadcast to
        # every RE (real, same shape as h_hat), which is what the detector expects.
        err = (var / 3).reshape(-1, *[1] * (h_hat.dim() - 1))
        return h_hat, torch.broadcast_to(err, h_hat.shape).to(h_hat.real.dtype).contiguous()


# The factory receives the PUSCH transmitter (for the resource grid and DMRS layout)
# and the SimConfig; the description is shown by `python -m nr_ul_sim --list`.
register_estimator(
    "my_smooth_ls",
    lambda transmitter, cfg: SmoothLS(*estimator_args(transmitter)),
    "LS smoothed over 3 DMRS blocks, then linear interpolation (examples/my_estimator_plugin.py)",
)
