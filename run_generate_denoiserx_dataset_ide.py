"""Generate full-slot samples including QAM targets and coded bits for BCE."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"
CONFIG = BASE / "configs/denoiserx_lab.json"
CHANNELS = BASE / "runs/channel_bank"
OUTPUT = BASE / "runs/denoiserx_dataset"
SNRS_DB = [-5., 0., 5., 10., 20.]
BATCH_SIZE = 2

EXISTING_OUTPUT = "archive"  # error, archive; channel banks also support reuse.

def run():
    """Run with the settings above; reusable from an IDE console."""
    from denoiserx_lab.workflow import generate_dataset
    result = generate_dataset(CONFIG, CHANNELS, OUTPUT, SNRS_DB, BATCH_SIZE, DEVICE, EXISTING_OUTPUT)
    print(result)
    return result


if __name__ == "__main__":
    result = run()
