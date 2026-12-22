# MIMO64 laboratory

An IDE-first laboratory for **64 receive ports, 16 PRB (192 occupied
subcarriers), two UEs with two layers each**, 14 OFDM symbols and FFT size 256.
All entry files, settings and generated artifacts live under this folder.
The implementation imports the surrounding WirelessNN project; this folder is
not a standalone Python package. Use the project's PyTorch/Sionna environment.
The writer-lock implementation currently requires Linux/POSIX.

## Debugging guide

See [DEBUGGING.md](DEBUGGING.md) for named IDE launch presets, breakpoint locations,
intermediate tensor layouts and checkpoint selection. The stage modules are
listed there; `lab.py` remains a compatibility import surface.

## Start in an IDE

1. Select the project's Python interpreter with CUDA-enabled PyTorch and Sionna.
2. Open `settings.py`. Keep `PROFILE = "smoke"` for the first run.
3. Run `run_smoke.py`. It generates three independent CDL-C channels at the full
   64-port geometry, captures one QPSK slot per channel, trains for three epochs,
   and compares decoded BLER on a held-out channel.
4. Open `runs/smoke/training/<run>/history.json` and
   `runs/smoke/evaluation/<run>/REPORT.md`, `bler.csv`, `bler.json`, and BLER PNGs.
5. Edit `model.py` to prototype a model. Run `run_debug.py` with breakpoints to
   inspect arrays and gradients. Run `run_train.py`, then `run_evaluate_bler.py`
   to compare the new model on the same saved test slots.

The working directory does not matter. Entry files resolve project and output
paths relative to themselves. `run_debug.py` returns `debug`, containing `record`, `sample`, `model`,
`forward` and `gradient_norms`. Select `CHECKPOINT = "latest"` to inspect trained
weights, or leave it `None` for seeded initialization. Debugging computes gradients but does not update
weights; training uses Adam and saves the best validation checkpoint.

## Generate a large bank

Set `PROFILE = "large"` in `settings.py`, then run these entry files:

| File | Action |
| --- | --- |
| `run_generate_channels.py` | Save raw OFDM channels, CIR and channel metadata |
| `run_generate_dataset.py` | Reuse/generate channels and capture received slots and labels |
| `run_train.py` | Train a fresh model, stream shards and select best validation epoch |
| `run_evaluate_bler.py` | Decode held-out slots with perfect CSI, linear LS and trained model |

Default large profile: 1,000 drops per family, CDL-B/C/D, UMa and UMi, three
modulations (QPSK/16-QAM/64-QAM), six SNR values and two slots per shard. This is
**5,000 channels, 90,000 sample shards, 180,000 slots and 360,000 transport blocks**.
A UE transmits one transport block per slot over its two layers. Each channel
is frozen over its captured slots; these are independent payload/noise trials,
not a continuous time trajectory. Channel coefficients vary across the OFDM
symbols according to the generated channel.

The smoke bank used about 40 MiB for three channels and three single-slot
shards. The five-family pilot projects approximately **306 GiB** for the large defaults; reserve extra space. The exact size depends
on channel family, CIR paths and compression. Lower `DROPS_PER_FAMILY` to run a
pilot before allocating a large bank. Generation is sequential and compressed;
it prioritizes portable saved data over maximum generation throughput.

The channel configuration uses 3.5 GHz, 30 kHz spacing, two DMRS positions,
random delay spread in 30–1,000 ns and speed in 0–60 km/h. See saved `spec.json`
for the exact simulation settings. Channels are normalized per UE; this is not
an absolute link-budget/path-loss dataset. RT is available through the existing
adapter by adding `rt` to `CHANNELS`, but needs the project's optional RT
installation and is not included in this laboratory's tested default suite.
The existing RT default is an empty scene; configure a meaningful scene in the
channel configuration before using RT for research.

## Data layout and reproducibility

- `channels/<id>/channel.npz`: raw `h`, CIR amplitudes `a`, delays `tau`.
- `channels/<id>/effective.npz`: true effective, precoded channel, stored once.
- `samples/<id>.npz`: received `y`, pilot LS `h_ls`, variance, transmitted data
  symbols, coded bits, data bits, payload bits, noise variance and resource masks.
- `manifest.json`: exact specification, split, source channel, seeds, checksums
  and relative artifact paths for every shard.

For batch size B, `y` is `[B,1,64,14,192]`; `h_ls` is
`[B,1,64,2,2,2,48]`; effective `h_true` is `[1,1,64,2,2,14,192]` and broadcasts
across the B slots sharing that channel. The middle two dimensions are UE and
layer. The model receives normalized real/imaginary pilot slices
`[B*256,2,2,48]` and returns `[B*256,2,14,192]`; the lab restores amplitude and
channel axes. Labels support both channel NMSE and differentiable coded-bit BCE.

Channel groups are split before training: drop indices modulo ten equal to zero
are validation, one are test, all others are training. Every modulation and SNR
of a channel stays in the same split. The smoke profile has one group per split.

Generation resumes at completed shards, verifies their SHA-256 checksums and
refuses configuration changes in the same RUN. Interrupted incomplete shards
are regenerated using deterministic per-shard seeds. Completed arrays are not
overwritten. Copy the completed run folder to another machine and change RUN
if needed; paths in artifacts are relative. Replay needs no new channel draw.
Cross-device newly generated floating-point arrays are not promised bit-identical.

A writer lock prevents simultaneous generation/training/evaluation on one run.
Legacy worker markers and unknown locks are not removed automatically. Follow
the project's `docs/WRITER_LOCKS.md` for interrupted-process recovery. Old runs
are preserved; choose a different RUN for changed data settings. Each training
invocation creates a fresh run; optimizer-state resume is not implemented.

## Fast iteration and interpretation

Training streams one shard at a time, chunks antenna/layer model evaluation,
and checkpoints activations to bound GPU memory. BCE uses a differentiable
4-by-4 stream-space LMMSE solve rather than a 64-by-64 receive-space solve.
`test_lab.py` verifies this equalizer against Sionna and checks gradient flow and
group isolation. No mixed precision is used for the complex matrix solve.

Use `LOSS = "nmse"` for faster channel-only experiments or `"bce"` for end-to-end
coded-bit loss. BCE is a differentiable training surrogate; **BLER is measured
by actual transport-block decoding**, not inferred from BCE. The BLER path uses
the project's standard LMMSE receiver and decoder. All three estimators receive
the same held-out data/noise. LS uses the receiver's LS error variance; the model
currently uses zero CSI error variance, so comparisons include this receiver
assumption. Learned uncertainty calibration is not implemented.

`EVAL_MAX_SHARDS = 12` limits evaluation to the first twelve test shards for
rapid debugging; it is not a representative sample of all cases. Set it to
`None` for every channel family, modulation and SNR. The report lists both
available and evaluated shard counts. Per-UE Wilson intervals are included;
zero observed errors does not establish zero BLER. Multiple slots in one
frozen channel do not provide independent channel-population trials. Do not
claim a 10% working point from a one-SNR smoke run.

CPU execution is available with DEVICE="cpu" but is slow at this geometry.
CUDA was checked locally; no V100-specific compatibility claim is made.

## NMSE plots

`run_evaluate_bler.py` also writes `nmse_<family>_<modulation>.png`, `nmse.csv`
and `nmse.json` for perfect CSI, linear LS and the trained model, separately for
each UE. NMSE is the sum of squared channel errors divided by the sum of true
channel energy across all evaluated slots, RX ports, layers and occupied
resource elements (including pilots). The plot shows `10*log10(NMSE)` versus
SNR. Perfect CSI has zero error: its dB value is negative infinity, stored as
JSON null / a blank CSV field. Plots use a -120 dB display floor without changing
the stored linear NMSE. Smoke has only one SNR point; use multiple SNR values
in the large profile for curves.

## Restart after a forceful IDE Stop

Set `RECOVER_DEAD_LOCAL_LOCK = True` in `settings.py` to opt in to bounded local
recovery on the next Run/F5. The default is `False`. Only a complete v2 marker
whose previous local owner is proven dead may be recovered; the owner is
rechecked atomically and normal acquisition is retried once. Live, unknown,
foreign, legacy and shared-filesystem owners are never automatically removed.
See `../docs/WRITER_LOCKS.md` for diagnostics, refusal cases and regression tests.
This changes lock acquisition only: dataset generation resumes saved shards;
training still starts a new training run. Keep the same data settings and RUN
when resuming generation.

## Where the pictures appear

Evaluation always writes BLER/NMSE PNGs and a `plots.html` gallery in its result
folder, and prints their full paths. `SHOW_PLOTS = True` opens saved figures at
the end when Matplotlib has a graphical/inline backend. The writer lock is
released before displaying windows. Set it to `False` for unattended runs.

On a headless server or with `MPLBACKEND=Agg`, no plot window can open: use the
printed PNG paths in the IDE, or copy the evaluation folder and open `plots.html`
in a browser. The gallery references the PNGs next to it, so keep them together.
`run_show_results.py` reopens the latest completed evaluation under `settings.RUN`
without generating data, training, or decoding again. Set `RESULT_DIRECTORY` in
that file to view another result folder. Channel/dataset generation alone does
not compute BLER/NMSE; run `run_evaluate_bler.py` after training for those figures.

MIMO64 uses package-qualified imports so another experiment's `model.py` or
`settings.py` cannot replace its model/settings in a shared IDE interpreter.
For desktop backends the viewer requests blocking display and does not immediately
close figures when an IDE's plot pane returns early. If window creation fails,
the saved PNGs and HTML gallery remain available with a diagnostic message.
