"""Edit settings and run this file in an IDE; channel artifacts are reusable."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"  # Set "cpu" before running on a machine without CUDA.
CONFIG = BASE / "configs/denoiserx_lab.json"
OUTPUT = BASE / "runs/channel_bank"

EXISTING_OUTPUT = "reuse"  # error, archive; channel banks also support reuse.

def run():
    """Run with the settings above; reusable from an IDE console."""
    from denoiserx_lab.workflow import generate_channels
    result = generate_channels(CONFIG, OUTPUT, DEVICE, EXISTING_OUTPUT)
    print(result)
    return result


if __name__ == "__main__":
    result = run()
