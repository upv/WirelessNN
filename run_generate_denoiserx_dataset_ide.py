"""Generate full-slot samples including QAM targets and coded bits for BCE."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"
CONFIG = BASE / "configs/denoiserx_lab.json"
CHANNELS = BASE / "runs/channel_bank"
OUTPUT = BASE / "runs/denoiserx_dataset"
SNRS_DB = [-5., 0., 5., 10., 20.]
BATCH_SIZE = 2

if __name__ == "__main__":
    from denoiserx_lab.workflow import generate_dataset
    result = generate_dataset(CONFIG, CHANNELS, OUTPUT, SNRS_DB, BATCH_SIZE, DEVICE)
    print(result)
