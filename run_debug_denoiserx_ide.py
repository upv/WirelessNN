"""Set a breakpoint after debug_sample to inspect tensors and BCE gradients."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"
DATASET = BASE / "runs/denoiserx_dataset"
SAMPLE_INDEX = 0
CHECKPOINT = None  # Optional trusted DenoiseRx checkpoint; None uses initialized weights.

RECOVER_DEAD_LOCAL_LOCK = False


def run():
    from wp_study.locking import recovery_policy
    with recovery_policy(RECOVER_DEAD_LOCAL_LOCK):
        return _run()


def _run():
    from denoiserx_lab.workflow import debug_sample
    debug = debug_sample(DATASET, SAMPLE_INDEX, DEVICE, CHECKPOINT)
    # IDE: inspect debug['sample'], debug['h_hat'], debug['x_hat'], debug['gradients'].
    print("Debug tensors are available in the 'debug' variable. No optimizer step was taken.")

    return debug


if __name__ == "__main__":
    debug = run()
