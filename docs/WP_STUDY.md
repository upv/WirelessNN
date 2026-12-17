# Uplink working-point study

Portable channel generation, conditional BLER working-point measurement, and grouped model selection.

## Run from an IDE

Open `run_wp_study_ide.py`, select the Python interpreter where this project's
requirements are installed, and press **Run**. No command-line arguments or IDE
working-directory configuration are required. Relative paths, including custom
RT scene paths, are anchored to the script directory.

Edit `CONFIG_OVERRIDES` at the top to select channel families, scenarios, CSI
methods and the training threshold. `CONFIG_FILE` supplies the remaining
settings. `OUTPUT_DIRECTORY` selects the output location. The initial
`MAX_NEW_SEARCHES = 2` runs one perfect/LS pair; set it to `None` for the whole
campaign and automatic training after enough qualified labels accumulate.
Repeated runs resume and process the next unfinished searches. Change
`OUTPUT_DIRECTORY` when changing simulation settings; existing studies remain
immutable. Set `STAGE = "report"` to rebuild only the report, or `"train"` to
run model selection. `DEVICE`, `GPU_ID`, shard settings and merge sources are also
editable at the top. Run in a fresh process when changing device settings.

The IDE launcher defaults to `DEVICE = "cuda"` and `GPU_ID = 0`. CUDA is checked
before starting simulations, and the simulator's actual device is verified.
An unavailable GPU produces an error; it never silently falls back to CPU.
Use `DEVICE = "cpu"` explicitly for CPU or `"auto"` for automatic selection.
Select an IDE interpreter with a CUDA-enabled PyTorch build compatible with the
machine's NVIDIA driver. `GPU_ID` selects a physical GPU before PyTorch is
imported; the selected GPU appears as `cuda:0` inside the process. Restart the
Python process when changing device settings. PUSCH/channel computations use
CUDA; NumPy feature extraction, scikit-learn fitting and report rendering remain
on CPU. CUDA configuration does not imply GPU acceleration of those stages.

## Quick start

Use Python 3.12 and install in a separate environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[study]"
python run_wp_study.py all --config configs/wp_study/smoke.json --out runs/smoke
python run_wp_study.py all --config configs/wp_study/study.json --out runs/study
```

Sionna PHY uses a working CUDA device when available, otherwise CPU. To force
CPU, prefix a command with `CUDA_VISIBLE_DEVICES=''`. On machines with many CPU
cores, `OMP_NUM_THREADS=2` can substantially reduce overhead for small grids.
RT generation additionally needs the LLVM or CUDA backend used by Mitsuba/Dr.Jit.
An RT failure is recorded explicitly; another channel is never substituted.

`configs/wp_study/study.json` starts with **100 CDL-C drops, 1UE1L, QPSK**, 8 receive
ports, 12 PRBs, 30 kHz SCS, a 256-point FFT, and both perfect CSI and practical
DMRS LS with linear interpolation. Delay spread is log-uniform from 30 to
1000 ns; speed is uniform from 0 to 60 km/h. Each drop has one saved channel and
two working-point searches. The MCS table/index resolved by the simulator is
recorded in each result's `simulation_config`.

`configs/wp_study/all_channels.json` enables CDL-B/C/D, UMa, UMi and RT, and all three
scenarios. `configs/wp_study/smoke.json` is intentionally too small for reliable WP
labels: an `uncertain` result is expected and is not a failed execution.

## Stages and resuming

```bash
python run_wp_study.py generate --config configs/wp_study/study.json --out runs/study
python run_wp_study.py measure --out runs/study
python run_wp_study.py train --out runs/study --force-train
python run_wp_study.py report --out runs/study
```

`all` generates missing channels, measures missing results, trains when eligible,
and refreshes the report. Repeat the same command to resume. Each completed SNR
point is saved atomically, so interrupted searches reuse their counts. An
interrupted batch within one SNR point is recalculated. Use `--limit 2` to stop
after two new searches (one perfect/LS pair with the default plan). In `generate`,
the limit counts new channel generations. `measure` never generates missing
channels. Exceptions are recorded under `failures/` and return a nonzero exit
code after other jobs have been attempted. A normal censored/uncertain WP is a
scientific result, not a software exception.

The expanded configuration is immutable for an output directory. Changing the
Monte Carlo budget, grid, channel distribution or receiver requires a new
output directory. There is one writer lock per directory. SIGINT and handled
SIGTERM release the writer marker. After abrupt termination,
existing markers remain protected; use [writer inspection and recovery](WRITER_LOCKS.md).
Legacy PID-only markers require offline fencing of all potential writers.
Do not edit channel files or the study manifest in place.

## Channels and scenarios

| Name | Scheduled UEs | Layers per UE | Total layers |
|---|---:|---:|---:|
| `1UE1L` | 1 | 1 | 1 |
| `1UE2L` | 1 | 2 | 2 |
| `2UE4L` | 2 | 2 | 4 |

CDL and urban models use the project's Sionna adapters and antenna layouts.
UMa/UMi use one sampled sector topology and physical channel realization per
drop; their actual RMS delay spreads are derived from the generated CIR, not
from the CDL delay-spread setting. Each UE's total transmit power is one,
split across its layers. Other-cell interference, path loss, and shadow fading
are disabled in this first experiment. Channels are normalized to unit mean
power per UE, matching the simulator's SNR convention.

RT uses a new Sionna RT adapter. The default `rt.scene = "empty"` is an explicit
**free-space LOS sanity case**, not an urban ray-traced environment. Set the
scene to a Sionna built-in name, or a scene XML path, and configure the BS
position, UE x/y ranges and height for that scene. `max_depth` and
`samples_per_src` control tracing. Copy custom scene XML, meshes and materials
with the experiment bundle if another machine must regenerate channels. Saved
channels can be replayed without loading the scene. The XML path is interpreted
relative to the process working directory; use the same bundle layout on each
machine. Geometry and generation versions are recorded. RT tracing is not
promised to be bitwise deterministic across engines/versions; the saved array
and its SHA-256 are the source of truth.

Each channel file contains full complex OFDM response `h`, complex CIR `a`, and
path delays `tau`, with numeric dtypes only (`allow_pickle=False`). The `h` axes
are `[batch=1, BS=1, RX port, UE, TX port, OFDM symbol, FFT subcarrier]`.
No bin averaging or lossy channel compression is used. Channel metadata includes
CIR-derived delay spread, frequency/time correlation, spatial condition, minimum
singular-value gain, and power variation. All MCS and CSI variants of a drop
share the same file and channel ID.

## Definition of the working point

The working point is the SNR at **10% transport-block BLER** (configurable).
Decoded payload bits are compared with the transmitted bits; a transport block
is erroneous if any bit differs. Every SNR trial sends `blocks_per_ue` independent
blocks per UE through the **same frozen slot channel**, using new data and noise.
For multiple UEs, the objective is their mean BLER, not worst-UE BLER. Per-UE
error counts are retained for alternative analyses.

This is a **conditional WP for a saved channel realization**, not a WP averaged
over independently fading slots. Time variation inside the saved slot is
preserved. The OFDM channel model assumes diagonal subcarrier channels; it does
not simulate time-domain ICI or ISI at very high Doppler/delay spreads. Practical
LS uses the project's DMRS placement and interpolation. At shared SNRs both CSI
variants use the same data/noise seed. Hardware differences may still change
floating-point decoding decisions.

The bounded search uses fixed Monte Carlo budgets per tested SNR, bisection and
a monotone isotonic fit. It linearly interpolates the fitted BLER crossing;
zero observed errors are not replaced with an artificial log probability.
Approximate Wilson intervals are computed separately per UE and combined with
a Bonferroni allowance for the maximum number of probes and two UEs. Their
inversion gives an approximate simultaneous WP bracket, conditional on monotone
population BLER. `max_wp_interval_db` controls the largest bracket accepted as
a training label. This is separate from the SNR search resolution.

- `measured`: a crossing with a supported bracket narrow enough for training.
- `below_range` / `above_range`: a statistically supported censored WP.
- `uncertain`: insufficient evidence, a wide bracket, or an unresolved crossing.
- `nonmonotone`: contradictory supported bounds; investigate before using.

The default is 1024 blocks per UE per SNR, a 0.5 dB search resolution, a 3 dB
maximum uncertainty bracket and a range from -20 to 40 dB. Increase the sample
budget or range in a new run when too many rows are unresolved. Do not treat
`uncertain` estimates as validated labels.

## Running on multiple machines

Copy this directory (source/configuration) to each machine and install its own
environment; do not copy a virtual environment. Assign **different shard
indices and output directories**:

```bash
# Machine A
python run_wp_study.py all --config configs/wp_study/study.json --out runs/worker0 --shard-count 2 --shard-index 0
# Machine B
python run_wp_study.py all --config configs/wp_study/study.json --out runs/worker1 --shard-count 2 --shard-index 1
# After copying both finished directories to one machine:
python run_wp_study.py merge --config configs/wp_study/study.json --out runs/combined --sources runs/worker0 runs/worker1
```

Sharding is by channel ID, so MCS/CSI variants remain together. Alternatively,
run `generate` once, then copy `study.json`, `plan.json`, and `channels/` into a
fresh worker directory before running `measure`. Sharing generated files gives
exactly the same physical channels even across hardware. Resume uses persisted
channels, not seed-based regeneration. Same-ID results or channels with
conflicting contents cause merge to fail; no silent overwrite occurs. Merge
copies finished results and channels, not incomplete probe caches. It trains on
the combined dataset and rebuilds the report. The output lock is local, so do
not launch two workers against the same directory on a shared filesystem.

## Automatic model search

After `train_min_samples` **qualified rows per CSI method** (default 30), the
pipeline starts searching separately for perfect and practical CSI. It retries
after additional data if too few independent channel groups are available.
Models are reconsidered every `train_every` new labels (default 10).

Candidate models are a mean baseline, Ridge regression with two regularization
strengths, and Extra Trees with two depth limits. Selection minimizes grouped
cross-validation MAE. Categorical encoding and numeric standardization are
fitted inside each training fold. All MCS variants of a channel stay in the same
group. A fixed approximately 20% channel holdout is excluded from fitting and
selection, then used for reported MAE/RMSE/R². At least four training and two
holdout groups are required. No training occurs on censored or uncertain labels.

Inputs are channel family, scenario, modulation, speed and measured channel
features. Configuration constants such as carrier and grid are fixed within a
study; the resulting model is **not validated for other configurations**.
Repeated holdout evaluation as the dataset grows is exploratory, not a final
untouched benchmark. Small datasets and missing channel/scenario coverage limit
generalization. Model coefficients or tree impurity importances are exported
for inspection; they are associations, not causal effects.

Artifacts include a fitted `model.joblib`, `metrics.json` with train/test IDs and
candidate scores, and `holdout_predictions.csv`. Load only models you produced
or otherwise trust: joblib is Python serialization. Numeric channel files do not
use it. To predict, load the pipeline and pass `wp_study.models.matrix(rows)`
with the same row/feature schema. Model status clearly states when data is still
insufficient; the pipeline never invents a trained model.

## Outputs and validation

- `report.html`: standalone English report with embedded plots.
- `working_points.csv`: all WP statuses, estimates and uncertainty brackets.
- `csi_penalty.csv`: paired LS-minus-perfect WP differences for qualified pairs.
- `channels/<id>/channel.npz` and `channel.json`: portable physical input.
- `results/<id>.json`: full scenario, receiver, counts, SNR curve and environment.
- `probes/<id>.json`: checkpoints during a search.
- `models/<estimator>/`: model and validation artifacts.

```bash
python -m pip install pytest
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -m pytest -q tests/test_wp_study.py
```

Tests exercise known BLER crossings, censoring, low-count uncertainty, grouped
model selection, merge/configuration conflicts, channel checksums, generation
and replay of all six channel families, and both CSI methods for all scenarios.
The tested environment is recorded in `WP_VALIDATION.md`. Full campaigns can be
expensive: start with a bounded `--limit` run and inspect the report first.
