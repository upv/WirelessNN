"""Set a breakpoint after debug_sample to inspect tensors and BCE gradients.

Loads one record of a dataset written by run_generate_denoiserx_dataset_ide.py
and runs DenoiseRx -> LMMSE -> bit-wise BCE -> backward once, without an
optimizer step (denoiserx_lab.workflow.debug_sample).
"""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"  # cuda or cpu
DATASET = BASE / "runs/denoiserx_dataset"
SAMPLE_INDEX = 0  # Record index in the dataset manifest.
CHECKPOINT = None  # Optional trusted DenoiseRx checkpoint; None uses initialized weights.

RECOVER_DEAD_LOCAL_LOCK = False  # Opt in only for verified dead local v2 owners.


def run():
    """Apply the explicit IDE recovery setting only for this invocation."""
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
