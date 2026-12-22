"""Run generation, training and decoded BLER at the full 64-RX geometry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mimo64_lab import settings
from mimo64_lab.dataset import generate
from mimo64_lab.training import train
from mimo64_lab.evaluation import evaluate


def run():
    """Run the small end-to-end example; importing this file changes no settings."""
    settings.PROFILE = "smoke"
    settings.RUN = settings.ROOT / "runs" / "smoke"
    generate()
    train()
    evaluate()


if __name__ == "__main__":
    run()
