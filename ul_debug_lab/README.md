# UL processing debugger

Run a complete offline PUSCH receiver from complex time samples to decoded
transport blocks. Each run keeps its input, intermediate arrays, figures, and
counts. All estimator/receiver combinations consume the **same IQ**.

## Quick start in Cursor / VS Code

1. Open the repository root and select its existing Python environment with
   PyTorch, Sionna, NumPy, and Matplotlib installed.
2. Open `ul_debug_lab/settings.py`. Start with `PROFILE = "smoke"` and
   `DEVICE = "cpu"`. No CLI arguments are needed.
3. Select **UL pipeline: IQ to LDPC/CRC (edit settings.py)** and press **F5**.
   The same file also works with the IDE's Run Python File action.
4. Open the printed `index.html` path. `SHOW_GALLERY = True` requests that the
   default browser open it automatically. All figures are saved even when no
   display/browser is available. `SHOW_FIGURES = True` additionally requests
   nonblocking Matplotlib windows; choose a desktop backend for this option.
5. Set a breakpoint on the final `print` in `run_debug.py`. Inspect
   `debug.capture`, `debug.trace`, `debug.rows`, and `debug.gallery`.

Equivalent headless command:

```bash
python ul_debug_lab/run_debug.py --device cpu --no-open
```

Outputs use new timestamp/UUID directories under `results/ul_debug/`. Existing
outputs and source recordings are read-only. This workflow does not acquire,
remove, or recover writer locks belonging to other pipelines.

## Processing stages and breakpoints

```mermaid
flowchart LR
    TB[Independent reference TBs] --> TX[Existing PUSCH LDPC / QAM / DMRS mapper]
    TX --> OFDM[IFFT + variable CP]
    OFDM --> FIR[Finite CDL-derived FIR + sample-domain noise]
    FIR --> IQ[Saved time IQ]
    IQ --> FFT[CP removal + FFT + bin mapping]
    FFT --> LS[Actual DMRS extraction + CDM LS]
    LS --> CE[Channel interpolation / model]
    CE --> W[Covariance + per-RE receiver weights]
    W --> EQ[Equalized symbols]
    EQ --> LLR[QAM max-log LLRs + layer demapper]
    LLR --> DEC[Existing LDPC + CRC]
```

| File / function | Useful breakpoint variables |
| --- | --- |
| `waveform.py: synthesize` | `x`, `payload`, `tx_iq`, `taps`, `clean_iq`, `iq` |
| `waveform.py: demodulate` | `useful`, `grid`: separate CP removal and FFT |
| `receiver.py: process` | `observations`, `ls_pilots`, `ls_grid`, `h`, `err` |
| `receiver.py: run_receiver` | `y_mimo`, `h_mimo`, `covariance`, `weights` |
| `receiver.py: run_receiver` | `symbols`, `variance`, `llr_grid`, `llr_layers`, `llr_tb` |
| `receiver.py: run_receiver` | step into `rx.tb_decoder` for LDPC iterations and CRC |
| `run_debug.py: run` | `capture`, `trace`, `slot_root`, pooled counts |

The IDE presets use `justMyCode: false`, so stepping into Sionna and custom
models works. Figures are generated after each slot. At the final breakpoint,
open the gallery alongside the Variables pane. Close optional plot windows
when finished; they are not required to read the saved artifacts.

### Axes and units

`B`: independent attempts in a batch; `BS=1`: one base station;
`R`: RX antenna; `U`: UE; `L`: layer per UE; `T`: OFDM symbol;
`F`: allocated subcarrier; `K=U*L`: streams in UE-major order.

| Variable | Shape | Meaning / units |
| --- | --- | --- |
| `capture.iq` | `[B,R,sample]` | normalized complex voltage, CP included |
| `trace.useful_iq` | `[B,R,T,Nfft]` | samples after explicit CP removal |
| `trace.fft_grid` | `[B,1,R,T,Nfft]` | unitary FFT, fftshift order; DC=`Nfft//2` |
| `trace.pilot_grid` | `[U,L,T,F]` | actual complex DMRS, zeros elsewhere |
| `trace.reserved_mask` | `[U,L,T,F]` | includes reserved zero REs, not just active pilots |
| `trace.pilot_indices` | `[U,L,Nreserved]` | flattened `symbol*F+subcarrier` indices |
| `trace.pilot_observations`, `ls_pilots` | `[B,1,R,U,L,Nreserved]` | observations / CDM-despread LS |
| `trace.ls_grid`, `result.channel` | `[B,1,R,U,L,T,F]` | effective channel including transmit layer scaling |
| `result.detector_h` | `[B,1,T,F,R,K]` | same channel rearranged for MIMO detection |
| `result.covariance` | `[B,1,T,F,R,R]` | noise + CE error + applicable residual interference |
| `result.weights` | `[B,1,T,F,K,R]` | normalized combiner, `symbols = W @ y` |
| `result.symbols` | `[B,1,T,F,K]` | gain-normalized complex symbols; full grid |
| `result.symbol_variance` | `[B,1,T,F,K]` | residual complex-symbol variance |
| `result.llr_grid` | `[B,1,T,F,K,Qm]` | max-log `log(P(bit=1)/P(bit=0))` |
| `result.llr_layers` | `[B,U,L,Ndata*Qm]` | data REs only, exact transmitter order |
| `result.llr_tb` | `[B,U,Ncoded]` | layer-demapped decoder input |
| `result.decoded`, `capture.payload` | `[B,U,TBbits]` | decoded / independent reference bits |
| `result.crc_ok` | `[B,U]` | CRC verdict, separate from reference bit comparison |

Magnitude is dimensionless normalized amplitude; phase is in radians. Channel
plots share one magnitude scale and `[-pi, pi]` phase scale across all CE panels.
Absent sparse LS samples are blank. Figure selection (`PLOT_UE`, `PLOT_LAYER`,
`PLOT_RX`, `PLOT_SYMBOL`) is editable. Full arrays for all indices are in
`slot_*/trace.npz`; `shapes.json` records actual shapes and dtypes.

## Swap CE or RX, then compare without regenerating

Edit these tuples in `settings.py`:

```python
ESTIMATORS = ("ls_lin", "lmmse_exp", "zoo_denoiserx", "zoo_chea_xl")
RECEIVERS = ("zf", "lmmse", "irc_real")
MODE = "replay"
SOURCE = Path("results/ul_debug/<previous-run>")
```

Every combination is shown side by side. The replay directory can also be one
`slot_*/capture` directory. Checksums protect saved input; changing a model or
receiver writes a new output directory. Generated noise, TBs, and DMRS remain
identical. Fresh generation also resets a recorded per-batch seed before each
input, so constructing a different CE network cannot change later noise/TBs.
You can compare figures between the original and new galleries.

Supported debug RX names are `zf`, `lmmse`, `mr`, and `irc_real` (the existing
DMRS-residual OAS covariance path). The smoke has no external-cell interferer;
IRC here is a functional check, not an interference-rejection benchmark.

**There is no receiver-weight interpolation in these receivers.** Channel
interpolation happens first; weights are computed at every RE. `weights.png`
shows their magnitude/phase across time/frequency. `matrices.png` shows the
actual detector H and covariance. The trace's diagnostic weight reconstruction
is checked against the actual equalizer output; detection always uses the
existing equalizer implementation.

The shipped DenoiseRx and CHEA-XL checkpoints are configured explicitly in
`CHECKPOINTS`. They are loaded only if selected. Geometry/class mismatches and
missing weights are errors, never implicit training or random-weight fallback.
The adapter reuses `BlockEstimator`, `from_checkpoint`, `estimate_slices`, and
`ErrVarTable`. Existing built-in CE names, including `denoise_nn`, also work
through `PuschRx`; their normal model-directory and layout requirements apply.
To add your own CE, use the existing `register_estimator(name, factory)` API
before calling `run()`. Implement `(y, noise_var) -> (h_hat, error_variance)`;
see `examples/my_estimator_plugin.py`. To add a receiver, extend the isolated
adapter in `receiver.py` and its equivalence test before adding its config name.

## Fast and wider profiles

| Profile | RX / UE / layers per UE | PRBs / FFT | SNRs | Independent attempts |
| --- | --- | --- | --- | --- |
| `smoke` | 4 / 1 / 1 | 4 / 256 | 10 dB | 1 slot, 1 TB per combination |
| `wider` | 8 / 2 / 2 | 16 / 256 | 0, 10, 20 dB | 4 slots per SNR, 8 TB per combination/SNR |

`profile()` is the small scenario definition to edit for other antenna counts,
modulation, MCS, DMRS, or CDL models. Synthetic profiles use a slot-static,
causal truncated sinc sampling of existing CDL paths. They perform **linear
time-domain convolution**, not an inverse FFT of a precomputed received grid.
The maximum FIR delay fits the shortest CP. The reference H is the FFT of the
actual finite taps, so the frequency-domain equivalence check has a precise
reference. This is not a continuous-time, mobility/ICI, or RF impairment model.

Normal CP lengths support 15/30 kHz with integral samples and start at the first
slot of a subframe; arbitrary measured windows must supply their actual CP list.
At 30 kHz and Nfft=256 the first CP is 22 samples, followed by thirteen 18-sample
CPs. Sample rate is `Nfft*SCS`. Unitary IFFT/FFT preserves complex AWGN variance.
The existing centered full-slot grant and DMRS mapping are used without guessing
DC exclusions or allocation offsets.

CPU is the default. `DEVICE = "cuda"` explicitly selects CUDA and fails if it is
unavailable. The implementation uses complex64/float32 and ordinary PyTorch /
Sionna operations, without mixed precision, compilation, or driver changes.
Spark/V100 execution depends on the installed environment supporting its GPU;
CPU tests are not evidence of successful execution on either GPU.

## Measured IQ replay

`MODE = "measured"` accepts one aligned time-domain slot through the existing
`load_iq` formats: complex NPY/NPZ, sample-major interleaved little-endian CF32 or
CI16. It does not perform synchronization, resampling, automatic grant discovery,
or CFO estimation. Supply the actual start sample, per-symbol CP lengths, CFO,
noise variance, numerology and allocation. The adapter verifies the recorded
pilot sequence, reserved mask and FFT bins against the configured PUSCH.
Unsupported grants fail explicitly.

The JSON manifest has these fields (paths are relative to the manifest):

```python
manifest = {
    "schema": "ul-debug-measured-v1",
    "config": dataclasses.asdict(cfg),  # complete nr_ul_sim.parameters.SimConfig
    "iq_file": "aligned_iq.npy",
    "format": "npy",
    "scale": 1.0,
    "grant_file": "grant.npz",
    "start_sample": 0,                 # actual first CP sample
    "cp_lengths": actual_cp_lengths,
    "sample_rate_hz": actual_sample_rate,
    "cfo_hz": measured_cfo,
    "noise_var": measured_noise_variance,
    "snr_db": None,                    # unknown is allowed
    "unselected_attempts": True,       # declare selection provenance honestly
}
```

`grant.npz` must contain the **recorded grant's** `pilot_grid [U,L,T,F]`,
`reserved_mask [U,L,T,F]`, and `fft_bins [F]` in shifted FFT indexing. The current
adapter supports the configuration expressible by the existing PUSCH builder;
this validation must not be bypassed by substituting guessed pilots. Measured
replay reports new CRC verdicts but no BLER/NMSE because independent TB/channel
references are not provided by this schema. A synthetic fixture tests ingestion,
CFO correction and rejection; it is not evidence of processing measured RF IQ.

### Available public OTA sample

```bash
python ul_debug_lab/run_debug.py --mode ota_snapshot \
  --source examples/ota_8rx_two_ue --no-open
```

This mode uses the existing verified OTA loader and plots **measured frequency
snapshots**, recorded LS/OAI estimates, and original selection/CRC metadata.
These are not time IQ; no FFT, new decode, true-channel NMSE, or BLER is invented.
The sample contains selected successful pairs, which cannot estimate BLER.

## Counts, limitations, and tests

`metrics.png` displays BLER and NMSE for every selected CE/RX combination.
`metrics.json` and `REPORT.md` contain denominators and CRC failures separately.
`runtime.json` records software versions, base commit, debug-source hash and
selected checkpoint hashes for reproducibility. Synthetic BLER
counts any differing bit in each independent reference TB; no attempts are
filtered by CRC. NMSE pools squared errors divided by reference energy before
converting to dB. Missing references are `null`, not zero. One smoke TB (or eight
TBs/SNR in the wider profile) is a debugging check, **not a statistical BLER
benchmark**, working-point estimate, or confidence statement.

```bash
MPLBACKEND=Agg python -m pytest -q ul_debug_lab/test_pipeline.py
```

Tests cover CP/bin/FFT normalization, linear-FIR vs frequency-path equivalence,
CDM/ports for four layers, exact production LLR/decode equivalence, receiver
weights, CE switching, learned checkpoints, BLER/NMSE denominator semantics,
measured-adapter validation, immutable replay and actual entry-point galleries.
The adapter isolates private Sionna stage APIs: rerun these tests when upgrading
Sionna. Native F5 clicks, GUI window behavior and real OTA processing require
separate interactive/hardware validation.
