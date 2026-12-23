"""The single customization point for a differentiable channel estimator."""

from experiments.ce_zoo.models import DenoiseRx


def build_model(width, dmrs):
    """Construct an estimator; device placement and checkpoint loading are external.

    Input:  [N, 2, D, M] real float32, RMS-normalized complex LS pilot slices.
    Output: [N, 2, 14, 192] real/imag channel on the occupied slot grid.
    N combines slot, RX port, UE and layer; D is len(dmrs); M is the number of
    CDM-despread DMRS blocks per symbol (one per 4 subcarriers), 48 here.

    Keep the output differentiable for BCE/NMSE training. Do not normalize its
    amplitude again: receiver.estimate() restores the saved RMS scale.

    The default is EqDeepRx DenoiseRx (arXiv 2602.11834): a residual CNN that
    denoises the [D, M] pilot image, followed by fixed linear interpolation to
    the [T, F] = [14, 192] grid.
    """
    return DenoiseRx(c=width, nd=len(dmrs), dmrs=tuple(dmrs))
