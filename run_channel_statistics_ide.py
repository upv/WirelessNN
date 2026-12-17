"""Compute saved-channel statistics and correlation plots without a GPU."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
CHANNELS = BASE / "runs/channel_bank"
OUTPUT = BASE / "runs/channel_statistics"

if __name__ == "__main__":
    from denoiserx_lab.workflow import channel_statistics
    statistics = channel_statistics(CHANNELS, OUTPUT)
    print(f"Analyzed {len(statistics)} channels: {OUTPUT}")
