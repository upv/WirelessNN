"""Generate full-slot samples including QAM targets and coded bits for BCE.

Replays every (channel, modulation) of the channel bank at each SNR and
stores BATCH_SIZE slots per record: received grid, transmitted symbols and
bits, true effective channel and LS pilot blocks
(denoiserx_lab.workflow.generate_dataset).
"""
from pathlib import Path
BASE = Path(__file__).resolve().parent
DEVICE = "cuda"  # cuda or cpu
CONFIG = BASE / "configs/denoiserx_lab.json"  # Same configuration as the channel bank.
CHANNELS = BASE / "runs/channel_bank"
OUTPUT = BASE / "runs/denoiserx_dataset"
SNRS_DB = [-5., 0., 5., 10., 20.]  # One record per SNR; N0 = 10^(-SNR/10) per RX antenna and RE.
BATCH_SIZE = 2  # Slots per record.

EXISTING_OUTPUT = "archive"  # error, archive; channel banks also support reuse.

RECOVER_DEAD_LOCAL_LOCK = False  # Opt in only for verified dead local v2 owners.


def _run():
    """Run with the settings above; reusable from an IDE console."""
    from denoiserx_lab.workflow import generate_dataset
    result = generate_dataset(CONFIG, CHANNELS, OUTPUT, SNRS_DB, BATCH_SIZE, DEVICE, EXISTING_OUTPUT)
    print(result)
    return result


def run():
    """Apply the explicit IDE recovery setting only for this invocation."""
    from wp_study.locking import recovery_policy
    with recovery_policy(RECOVER_DEAD_LOCAL_LOCK):
        return _run()


if __name__ == "__main__":
    result = run()
