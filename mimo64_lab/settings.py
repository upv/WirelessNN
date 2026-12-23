"""Editable experiment settings shared by every MIMO64 IDE entry.

Data settings are frozen in RUN/spec.json. Select a new RUN when changing them.
Training/evaluation controls can change while reusing the same saved bank.

Fixed geometry (not editable here): 64 RX ports, 16 PRB, 2 UEs x 2 layers.
"""

from pathlib import Path

# ----- Device and run location ----------------------------------------------
ROOT = Path(__file__).resolve().parent
DEVICE = "cuda"  # Use "cpu" for a device-independent, slower check.
PROFILE = "smoke"  # smoke: fixed tiny bank; large: the data sweep below.
RUN = ROOT / "runs" / PROFILE
SEED = 2026  # Channel drops, model initialization and shard shuffling.

# ----- Data sweep (only used by PROFILE = "large") ---------------------------
# Smoke uses CDL-C, QPSK, 0 dB, three channel drops and one slot per shard.
CHANNELS = ["cdl-b", "cdl-c", "cdl-d", "uma", "umi"]
SNR_DB = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0]  # Per RX port, N0 = 10^(-SNR/10).
MODULATIONS = ["qpsk", "qam16", "qam64"]
DROPS_PER_FAMILY = 1000  # Channel drops per family; 10 % val, 10 % test.
SLOTS_PER_SHARD = 2  # Slots (payload + noise trials) per channel and SNR.

# ----- Model and training ----------------------------------------------------
EPOCHS = 3
LEARNING_RATE = 1e-4
LOSS = "bce"  # "nmse": channel-only objective; "bce": CE -> LMMSE -> bit loss.
MODEL_WIDTH = 32
SLICE_CHUNK = 32  # Number of independent RX/UE/layer slices per model call.

# ----- Evaluation and presentation ------------------------------------------
EVAL_MAX_SHARDS = 12  # None evaluates every held-out shard; 12 is a debug cap.
SHOW_PLOTS = True  # Headless backends still save PNGs and an HTML gallery.

# ----- Interrupted-run ownership --------------------------------------------
# Strict by default. Opt in only to recovery of proven-dead local v2 owners.
RECOVER_DEAD_LOCAL_LOCK = False
