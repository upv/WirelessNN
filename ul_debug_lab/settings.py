"""Edit here, then Run/F5. All CE/RX combinations reuse the same saved IQ."""

from pathlib import Path

# ----- What to run ------------------------------------------------------------
PROFILE = "smoke"  # smoke: 1 UE, 1 layer; wider: 2 UE, 2 layers each
DEVICE = "cpu"  # cpu or cuda; explicit CUDA requests never silently fall back
MODE = "generate"  # generate, replay, measured, or ota_snapshot
SOURCE = None  # capture directory, measured manifest, or public OTA directory
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "results" / "ul_debug"
SEED = 41  # generated slot i uses SEED + i

# ----- Receivers to compare (every estimator x every receiver) ---------------
ESTIMATORS = ("ls_lin", "lmmse_exp")  # any registered CE name, "perfect", or a checkpoint key
RECEIVERS = ("zf", "lmmse", "irc_real")  # subset of zf, lmmse, mr, irc_real
# Optional existing zoo checkpoint paths. No implicit training or random fallback.
# Only the entries also listed in ESTIMATORS are loaded.
# CHECKPOINTS = {"zoo_denoiserx": Path(...), "zoo_chea_xl": Path(...)}
CHECKPOINTS = {
    "zoo_denoiserx": Path(__file__).resolve().parents[1]
    / "experiments/ce_zoo/weights/denoiserx.pt",
    "zoo_chea_xl": Path(__file__).resolve().parents[1]
    / "experiments/ce_zoo/weights/chea_xl.pt",
}

# ----- Figures ----------------------------------------------------------------
SHOW_GALLERY = True  # opens index.html; PNG/NPZ/JSON are always saved
SHOW_FIGURES = False  # nonblocking matplotlib windows on desktop backends
PLOT_UE = 0  # plotted UE, layer, receive antenna and OFDM symbol (batch 0)
PLOT_LAYER = 0
PLOT_RX = 0
PLOT_SYMBOL = 7
