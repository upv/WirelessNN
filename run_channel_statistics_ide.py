"""Compute saved-channel statistics and correlation plots without a GPU."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
CHANNELS = BASE / "runs/channel_bank"
OUTPUT = BASE / "runs/channel_statistics"

EXISTING_OUTPUT = "archive"  # error, archive; channel banks also support reuse.

def run():
    """Run with the settings above; reusable from an IDE console."""
    from denoiserx_lab.workflow import channel_statistics
    statistics = channel_statistics(CHANNELS, OUTPUT, EXISTING_OUTPUT)
    print(f"Analyzed {len(statistics)} channels: {OUTPUT}")
    return statistics


if __name__ == "__main__":
    statistics = run()
