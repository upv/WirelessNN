"""Open saved BLER/NMSE plots from the IDE without recomputing the experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mimo64_lab import settings as S
from mimo64_lab.plots import show_results

# None selects the latest completed evaluation under settings.RUN.
RESULT_DIRECTORY = None


def run():
    if RESULT_DIRECTORY is None:
        completed = list((S.RUN / "evaluation").glob("*/REPORT.md"))
        if not completed:
            raise FileNotFoundError(
                "No completed evaluation found; run run_evaluate_bler.py first"
            )
        directory = max(completed, key=lambda p: p.stat().st_mtime_ns).parent
    else:
        directory = Path(RESULT_DIRECTORY).expanduser()
        if not directory.is_absolute():
            directory = S.ROOT / directory
    return show_results(directory, show=True)


if __name__ == "__main__":
    gallery = run()
