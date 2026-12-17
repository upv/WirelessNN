"""Set a breakpoint after debug_sample to inspect tensors and BCE gradients."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"
DATASET = BASE / "runs/denoiserx_dataset"
SAMPLE_INDEX = 0
CHECKPOINT = None  # Optional trusted DenoiseRx checkpoint; None uses initialized weights.

if __name__ == "__main__":
    from denoiserx_lab.workflow import debug_sample
    debug = debug_sample(DATASET, SAMPLE_INDEX, DEVICE, CHECKPOINT)
    # IDE: inspect debug['sample'], debug['h_hat'], debug['x_hat'], debug['gradients'].
    print("Debug tensors are available in the 'debug' variable. No optimizer step was taken.")
