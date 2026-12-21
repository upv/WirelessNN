"""Run generation, training and decoded BLER at the full 64-RX geometry."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mimo64_lab import settings
settings.PROFILE = "smoke"
settings.RUN = settings.ROOT / "runs" / "smoke"
from mimo64_lab.lab import generate, train, evaluate

if __name__ == "__main__":
    generate()
    train()
    evaluate()
