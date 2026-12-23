"""Edit settings and run this file in an IDE; channel artifacts are reusable.

Builds a channel bank: one frozen OFDM channel per channel group of the
wp_study plan in CONFIG (denoiserx_lab.workflow.generate_channels). The bank
is the input of the dataset and statistics launchers.
"""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"  # Set "cpu" before running on a machine without CUDA.
CONFIG = BASE / "configs/denoiserx_lab.json"  # wp_study configuration (channels, scenarios, grid).
OUTPUT = BASE / "runs/channel_bank"

EXISTING_OUTPUT = "reuse"  # error, archive; channel banks also support reuse.

RECOVER_DEAD_LOCAL_LOCK = False  # Opt in only for verified dead local v2 owners.


def _run():
    """Run with the settings above; reusable from an IDE console."""
    from denoiserx_lab.workflow import generate_channels
    result = generate_channels(CONFIG, OUTPUT, DEVICE, EXISTING_OUTPUT)
    print(result)
    return result


def run():
    """Apply the explicit IDE recovery setting only for this invocation."""
    from wp_study.locking import recovery_policy
    with recovery_policy(RECOVER_DEAD_LOCAL_LOCK):
        return _run()


if __name__ == "__main__":
    result = run()
