"""Safe checkpoint adapters reusing the existing zoo network and LS front end.

Lets the IQ debugger compare saved neural channel estimators (CE stage of the
uplink chain) with the classical ones on the same y. ``register_checkpoints``
adds the names ``zoo_denoiserx`` (EqDeepRx DenoiseNN, arXiv 2602.11834) and
``zoo_chea_xl`` (CHEA-XL, arXiv 2607.16462) to the estimator registry; each
builds a ``SavedZooEstimator``:

    y -> BlockEstimator.blocks (CDM-despread LS per 4-subcarrier block)
      -> per-slice RMS normalisation -> network -> rescale -> h_hat [.., T, F]
      -> scalar CE error variance from a validation MSE-vs-SNR table

Axis names: B slots, 1 base station, RX receive antennas, UE users, L layers,
D DMRS symbols, M despread blocks per DMRS symbol (M = F/4), T OFDM symbols,
F used subcarriers, N flattened B · RX · UE · L slices.
"""

from pathlib import Path

import torch

from experiments.ce_zoo.models import estimate_slices, from_checkpoint
from nr_ul_sim.channel_estimation import estimator_args
from nr_ul_sim.paper_ce import BlockEstimator, ErrVarTable
from nr_ul_sim.parameters import register_estimator


class SavedZooEstimator(BlockEstimator):
    """Existing zoo inference, with explicit geometry and checkpoint validation."""

    def __init__(self, *args, checkpoint, name):
        super().__init__(*args)
        # The checkpoint must match the requested architecture and the slot's
        # DMRS symbol positions / symbol count; there is no fallback.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        expected = {"zoo_denoiserx": "DenoiseRx", "zoo_chea_xl": "CHEA"}[name]
        if state["class"] != expected:
            raise ValueError(f"{name} requires checkpoint class {expected}")
        if name == "zoo_chea_xl" and state["config"].get("d") != 64:
            raise ValueError("CHEA-XL requires d=64")
        if (
            tuple(state["config"]["dmrs"]) != tuple(self.dmrs_syms)
            or state["config"].get("n_sym", 14) != self.rg.num_ofdm_symbols
        ):
            raise ValueError("Checkpoint DMRS/symbol geometry mismatch")
        self.net = from_checkpoint(state)
        self.err_table = ErrVarTable(state["errvar_snr_db"], state["errvar_mse"])

    @torch.no_grad()
    def process(self, blocks, variance):
        """Denoise despread LS pilots and restore the slot grid.

        Args:
            blocks:   [B, 1, RX, UE, L, D, M] complex CDM-despread LS, one value
                      per 4-subcarrier DMRS block.
            variance: [B] mean LS error variance per slot (≈ N0/4 for the
                      despread type-1 DMRS, see ``BlockEstimator``).

        Returns:
            channel: [B, 1, RX, UE, L, T, F] complex estimate.
            err_var: [B, 1, RX, UE, L, T, F] real, one scalar per slot broadcast.
        """
        shape = blocks.shape

        # One network pass per (batch, RX, UE, layer) slice. estimate_slices
        # divides every slice by its RMS, runs the network on [N, 2, D, M] real
        # input and multiplies the [N, T, F] complex output by the same RMS.
        slices = blocks.reshape(-1, shape[-2], shape[-1])  # [N, D, M]
        output = estimate_slices(
            self.net.to(blocks.device),
            slices,
            max_batch=32,
        )  # [N, T, F]
        channel = output.reshape(*shape[:-2], output.shape[-2], output.shape[-1])
        if channel.shape[-2:] != (self.rg.num_ofdm_symbols, self.num_sc):
            raise ValueError("Checkpoint output grid does not match the allocation")

        # Map the pilot residual to an SNR, SNR_dB = -10·log10(4·variance), then
        # interpolate the validation MSE table (in log10) at that SNR: one scalar
        # CE error variance per slot, used by the detector covariance.
        err = self.err_table(self.snr_db_from_block_var(variance)).reshape(
            -1, 1, 1, 1, 1, 1, 1
        )
        return channel, err.expand_as(channel.real).contiguous()


def register_checkpoints(checkpoints):
    """Opt-in registration; missing/incompatible weights fail without fallback.

    Args:
        checkpoints: {estimator name: checkpoint path}; names must be
            ``zoo_denoiserx`` or ``zoo_chea_xl``.
    """
    for name, path in checkpoints.items():
        if name not in ("zoo_denoiserx", "zoo_chea_xl"):
            raise ValueError("Checkpoint keys: zoo_denoiserx or zoo_chea_xl")
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)

        def factory(tx, cfg, path=path, name=name):
            return SavedZooEstimator(*estimator_args(tx), checkpoint=path, name=name)

        register_estimator(name, factory, "Explicit compatible saved zoo model")
