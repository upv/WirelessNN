"""Replace build_model to prototype your own differentiable estimator."""
from experiments.ce_zoo.models import DenoiseRx


def build_model(width, dmrs):
    """Input [RX*UE*layers, 2, DMRS, pilot tones]; output [N, 2, 14, 192]."""
    return DenoiseRx(c=width, nd=len(dmrs), dmrs=tuple(dmrs))
