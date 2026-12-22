"""Safe checkpoint adapters reusing the existing zoo network and LS front end."""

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

        blocks:   [B, 1, RX, UE, L, D, P] CDM-despread LS at pilot positions
        variance: LS noise variance, same leading axes
        returns:  channel [B, 1, RX, UE, L, T, F], err_var broadcast to that grid
        """
        shape = blocks.shape

        # One network pass per (batch, RX, UE, layer) slice.
        slices = blocks.reshape(-1, shape[-2], shape[-1])  # [N, D, P]
        output = estimate_slices(
            self.net.to(blocks.device),
            slices,
            max_batch=32,
        )  # [N, T, F]
        channel = output.reshape(*shape[:-2], output.shape[-2], output.shape[-1])

        if channel.shape[-2:] != (self.rg.num_ofdm_symbols, self.num_sc):
            raise ValueError("Checkpoint output grid does not match the allocation")

        # Map the pilot residual to an SNR, then look up a scalar error variance.
        err = self.err_table(self.snr_db_from_block_var(variance)).reshape(
            -1, 1, 1, 1, 1, 1, 1
        )
        return channel, err.expand_as(channel.real).contiguous()


def register_checkpoints(checkpoints):
    """Opt-in registration; missing/incompatible weights fail without fallback."""
    for name, path in checkpoints.items():
        if name not in ("zoo_denoiserx", "zoo_chea_xl"):
            raise ValueError("Checkpoint keys: zoo_denoiserx or zoo_chea_xl")

        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)

        def factory(tx, cfg, path=path, name=name):
            return SavedZooEstimator(*estimator_args(tx), checkpoint=path, name=name)

        register_estimator(name, factory, "Explicit compatible saved zoo model")
