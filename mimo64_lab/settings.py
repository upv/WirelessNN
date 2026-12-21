"""Edit these settings, then run an entry file from your IDE."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEVICE = "cuda"
# Start with smoke; switch to large after inspecting the smoke report.
PROFILE = "smoke"
RUN = ROOT / "runs" / PROFILE
CHANNELS = ["cdl-b", "cdl-c", "cdl-d", "uma", "umi"]
SNR_DB = [-10., -5., 0., 5., 10., 15.]
MODULATIONS = ["qpsk", "qam16", "qam64"]
DROPS_PER_FAMILY = 1000
SLOTS_PER_SHARD = 2
SEED = 2026
EPOCHS = 3
LEARNING_RATE = 1e-4
LOSS = "bce"  # bce or nmse
MODEL_WIDTH = 32
SLICE_CHUNK = 32
# None uses every held-out shard; cap for rapid iteration only.
EVAL_MAX_SHARDS = 12

# Recover only proven-dead local v2 owners after an IDE Stop/SIGKILL.
RECOVER_DEAD_LOCAL_LOCK = False

# Show saved BLER/NMSE figures at the end when the plotting backend supports it.
SHOW_PLOTS = True
