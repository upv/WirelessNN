"""IDE entry: inspect one saved shard, optionally load weights, and inspect gradients.

Set a breakpoint on inspect_forward() and use Step Into. `debug` remains available
in the module namespace after running this file in an interactive IDE console.
No optimizer step or dataset generation occurs here.
"""

from pathlib import Path
import sys

# Direct-file execution must resolve the surrounding WirelessNN package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mimo64_lab.debugging import debug_sample

# ----- Input selection -------------------------------------------------------
SAMPLE_INDEX = 0
CHECKPOINT = None  # None: seeded fresh model; "latest": best saved training model.
# An explicit checkpoint path is relative to settings.RUN (absolute paths work).

# ----- Execution controls ----------------------------------------------------
BACKWARD = True
MODEL_TRAINING = True  # False uses eval mode; it does not disable autograd.
CHECKPOINT_ACTIVATIONS = False  # False makes stepping through forward predictable.


def run():
    """Return the model, sample, forward intermediates and gradient summaries."""
    return debug_sample(
        sample_index=SAMPLE_INDEX,
        checkpoint_path=CHECKPOINT,
        backward=BACKWARD,
        model_training=MODEL_TRAINING,
        checkpoint_activations=CHECKPOINT_ACTIVATIONS,
    )


if __name__ == "__main__":
    debug = run()
