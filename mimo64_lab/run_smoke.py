"""Run generation, training and decoded BLER at the full 64-RX geometry."""
import settings
settings.PROFILE = "smoke"
settings.RUN = settings.ROOT / "runs" / "smoke"
from lab import generate, train, evaluate

if __name__ == "__main__":
    generate()
    train()
    evaluate()
