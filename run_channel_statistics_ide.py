"""Compute saved-channel statistics and correlation plots without a GPU.

Reads a channel bank written by run_generate_channels_ide.py and writes, per
channel, power statistics, frequency/time correlation curves and RX
second-moment eigenvalues (denoiserx_lab.workflow.channel_statistics).
Edit the settings below and run this file.
"""
from pathlib import Path
BASE = Path(__file__).resolve().parent
# Input channel bank and output directory (must not be nested in each other).
CHANNELS = BASE / "runs/channel_bank"
OUTPUT = BASE / "runs/channel_statistics"

EXISTING_OUTPUT = "archive"  # error, archive; channel banks also support reuse.

RECOVER_DEAD_LOCAL_LOCK = False  # Opt in only for verified dead local v2 owners.


def _run():
    """Run with the settings above; reusable from an IDE console."""
    from denoiserx_lab.workflow import channel_statistics
    statistics = channel_statistics(CHANNELS, OUTPUT, EXISTING_OUTPUT)
    print(f"Analyzed {len(statistics)} channels: {OUTPUT}")
    return statistics


def run():
    """Apply the explicit IDE recovery setting only for this invocation."""
    from wp_study.locking import recovery_policy
    with recovery_policy(RECOVER_DEAD_LOCAL_LOCK):
        return _run()


if __name__ == "__main__":
    statistics = run()
