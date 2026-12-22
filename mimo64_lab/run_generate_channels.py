"""IDE entry point. Edit settings.py and press Run."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mimo64_lab.dataset import generate

if __name__ == "__main__":
    generate(dataset=False)
