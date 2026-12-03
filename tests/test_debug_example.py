"""examples/07_debug_estimator.py runs end to end on a shipped zoo checkpoint."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_debug_estimator_example():
    out = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "07_debug_estimator.py"), "zoo_swift", "--slots", "2"],
        capture_output=True, text=True, timeout=300, check=True,
    ).stdout
    assert "network: SwiftChannel" in out
    assert "net_in" in out and "h_blk" in out
    assert "zoo_swift NMSE per layer" in out
