# MIMO64: edit, inspect, compare

## First debug session

1. Open the **repository root** in Cursor/VS Code, select the project's Python
   interpreter and install the Python debugger extension if needed.
2. In `settings.py`, choose the device and keep `PROFILE = "smoke"`. For CPU,
   set `DEVICE = "cpu"`. Smoke still uses 64 RX / 16 PRB / two UEs with two layers.
3. Run **MIMO64: Generate saved dataset** once. It creates three CDL-C/QPSK shards
   at 0 dB. Reruns verify and reuse completed shards.
4. Open `run_debug.py`. Leave `CHECKPOINT = None` for a fresh seeded model, or
   select `"latest"` after training. Set `SAMPLE_INDEX` to a saved record index.
5. Set a breakpoint on `forward = inspect_forward(...)` in `debugging.py`.
   Select **MIMO64: Debug one saved shard**, press F5, then Step Into (F11).
6. Inspect `forward.estimate`, `forward.symbols`, `forward.loss` and
   `forward.nmse`. Step over `forward.loss.backward()` to inspect gradients.

The returned `debug` object remains in `run_debug.py`'s module namespace when
executed in an interactive IDE. During a normal debugger session, stop before
`run()` returns to inspect its locals. No optimizer step, dataset generation,
checkpoint write or writer-lock recovery occurs in this debug entry.

## What to inspect

| Object / breakpoint | Meaning |
| --- | --- |
| `record` in `debugging.py` | Channel family, modulation, split, SNR, seed and hashes |
| `sample` after `load_sample()` | Received grid, LS/true channels, symbols, bits and masks |
| `prepare_pilots()` in `receiver.py` | Flatten RX/UE/layer slices and apply RMS normalization |
| `forward.estimate.pilots.normalized` | Real network input `[B*256, 2, 2, 48]` |
| `forward.estimate.pilots.scale` | Per-slice RMS to restore after inference |
| Model `forward()` | Your estimator's internal layers |
| `forward.estimate.normalized_channel` | Complex output before restoring RMS |
| `forward.estimate.channel` | Full channel `[B,1,64,2,2,14,192]` |
| `equalize()` | Per-RE stream-space LMMSE and extraction of data REs |
| `forward.symbols` | Detected data symbols `[B,UE,layer,data REs]` |
| `forward.symbol_variance` | Effective noise variance for the bit loss |
| `forward.loss`, `forward.nmse` | Scalar objective and **linear** NMSE |
| `debug.gradient_norms` | Per-parameter gradient norms; null if no gradient |

Channel axes are **slot, base station, RX, UE, layer, symbol, subcarrier**.
The base-station axis is size one. Saved `h_true` has one slot and broadcasts
across payload/noise trials of the same frozen channel. The two real network
channels represent real and imaginary parts, not users or layers.

## Debug controls

| Setting in `run_debug.py` | Behavior |
| --- | --- |
| `SAMPLE_INDEX = 0` | Select a manifest record; negative/out-of-range values fail |
| `CHECKPOINT = None` | Seeded initialization; does not load trained weights |
| `CHECKPOINT = "latest"` | Load the latest training run's best checkpoint |
| `CHECKPOINT = "training/.../best.pt"` | Path relative to `settings.RUN`; absolute paths also work |
| `BACKWARD = False` | Forward only; parameter gradients remain absent |
| `MODEL_TRAINING = False` | Eval mode, while autograd remains available |
| `CHECKPOINT_ACTIVATIONS = False` | Avoid backward re-entering forward during stepping |

Missing/incompatible checkpoints fail explicitly. Debugging keeps intermediates
and their autograd graph, so it can use more memory than normal training.
Reduce `SLICE_CHUNK` to bound each model invocation; activation checkpointing
remains enabled in ordinary training. With `LOSS = "nmse"`, the detector is
skipped and `symbols`/`symbol_variance` are null.

## Fast idea loop

```text
Edit model.py -> Debug one saved shard -> Train model
              -> Evaluate BLER and NMSE -> Show saved results
```

Keep the same bank to compare ideas on identical data. Every training invocation
starts fresh, selects by validation loss, and updates `latest_training.json`.
For historical weights, use an explicit checkpoint in the debug entry.
Changing data settings requires a new `RUN`. Smoke overrides the sweep lists;
use a small `large` profile to vary SNR/modulation/channel before scaling up.

BLER evaluation uses perfect CSI, linear LS and the trained model on identical
held-out slots. Its default cap is a debugging shortcut; set
`EVAL_MAX_SHARDS = None` for full coverage. The offline debug loss is not BLER.

## Source map

| Module | Responsibility |
| --- | --- |
| `settings.py` | Grouped, editable data/training/runtime settings |
| `configuration.py` | Dataset contract, split assignment, directory admission |
| `dataset.py` | Channel/sample generation, resumable shards and validated loading |
| `model.py` | Custom estimator factory |
| `receiver.py` | Pilot normalization, inference, LMMSE, loss and debug traces |
| `debugging.py` | One-shard inspection, explicit weights and backward |
| `training.py` | Separate train/validation epochs and checkpoint selection |
| `evaluation.py` | Shared-slot decoding and per-UE count/energy accumulation |
| `reporting.py` | CSV, plots and report files |
| `plots.py` | Saved-result gallery and optional GUI display |
| `lab.py` | Compatibility imports for existing callers |

Public function names imported from `lab.py` still work. Instrumentation or test
hooks that replaced `lab.losses` / `lab.write_json` must now target the owning
stage (`training.losses` / `dataset.write_json`). The restart regression tests
use these new locations and still exercise real generation/training/decoding.

## Interrupted runs and figures

`RECOVER_DEAD_LOCAL_LOCK` remains opt-in. The same verified local-owner checks
apply; foreign, active, legacy and uncertain ownership are refused. Training
restart does not resume optimizer state. Plot display happens after unlocking.

`SHOW_PLOTS` requests a GUI where supported. On a headless server, open saved
PNG files or `plots.html` from the client IDE/browser. The **Show saved results**
entry does not rerun training or decoding.
