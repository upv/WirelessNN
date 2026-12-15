# Validation record

Validated locally on 2026-12-15. All reports and source documentation are English.
The inherited simulator source is WirelessNN revision `633af49`.

## Environment

- Python 3.12.3, Linux aarch64
- Sionna PHY / RT 2.2.0
- PyTorch 2.14.1 (CUDA 13.0 build; validation forced to CPU)
- NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1
- `OMP_NUM_THREADS=2`, `MPLBACKEND=Agg`

## Automated checks

`python -m pytest -q tests/test_wp_study.py`: **32 passed**.

Coverage includes all 18 channel/scenario generation and exact-replay
combinations (six families × three scenarios), an additional RT scene with
reflecting surfaces (`floor_wall`), and end-to-end high-SNR PUSCH decoding for
both CSI estimators in all three scenarios. Integrity checks reject altered
channel bytes and incompatible studies. Statistical tests cover a known
logistic BLER crossing, censored ranges and uncertain low-count observations.
Model-selection tests use explicitly synthetic labels to verify grouped splits,
exclusion of censored results, and persistence; these are software tests, not
claims of measured wireless prediction accuracy.

The CLI smoke campaign completed both CSI methods. With 32 blocks per SNR its
WP labels remained uncertain as expected. Re-running `all` preserved completed
results. CLI merging copied channels/results, reproduced the report, and
retained configuration checks. A local wheel build using
`pip wheel --no-build-isolation --no-deps .` succeeded.

## Physical pilot campaign

`runs/first_channel` uses `configs/wp_study/study.json`, limited to the first perfect/LS
pair. It is a real PUSCH simulation with 1024 blocks per UE per tested SNR,
CDL-C, 1UE1L, eight RX ports, 12 PRBs, 30 kHz SCS and QPSK. The original run artifacts are retained locally and are not distributed.
Only this initial pair was run as a bounded validation example; the other
planned drops are left for explicit runs. Model training correctly remains
pending until enough qualified WP rows accumulate. No fitted model with measured
prediction accuracy is claimed from a single channel.

## Limits

Validation does not establish accuracy against a standard conformance suite or
hardware captures. Channels are frozen per search, with diagonal OFDM responses;
ISI/ICI, interference, path loss, adaptive MCS and ensemble fading-average WP
are outside this experiment. Other operating systems were not validated here. CUDA smoke validation is
documented below; it does not establish cross-device bitwise reproducibility. Custom RT environments require valid geometry and sufficient
ray-tracing samples. The included default RT geometry is free-space LOS.

### Measured first-channel results

| CSI | WP estimate [dB] | Approximate WP bracket [dB] | Tested SNR points |
|---|---:|---|---:|
| perfect | -9.2338 | [-9.6875, -8.75] | 9 |
| ls_lin | -6.0058 | [-6.40625, -5.9375] | 9 |

The observed LS penalty is 3.2280 dB for this one channel. It is not a population average. Both searches are qualified; no measured-data regression has yet been fitted.

## IDE entry point

`run_wp_study_ide.py` was executed with the smoke configuration from an unrelated
working directory. Both CSI searches and standalone report generation completed;
the caller working directory was restored. No CLI arguments were supplied.

## CUDA IDE execution

The IDE launcher defaults to required CUDA, GPU 0. Six short real PUSCH searches
completed on NVIDIA GB10 with PyTorch 2.14.1+cu130 / CUDA 13.0: all three scenarios
and both perfect/LS CSI methods. Every result recorded the CUDA device. Execution
from an unrelated working directory also succeeded. The run artifacts are retained locally. Their 32-block budgets are smoke tests, not
qualified WP labels. An unavailable-CUDA check confirmed that execution stops
before simulation instead of silently falling back to CPU. Channel/PUSCH work
runs on GPU; feature extraction, regression and reports use CPU.

## Consolidated repository validation

The combined OTA, WP, and compatibility branch passed the complete CPU suite:
291 tests, including execution of all three notebooks (104.33 seconds). After
strengthening the comparison guard, all nine compatibility comparison tests
passed separately. The package wheel built without fetching dependencies.

The integrated CUDA diagnostic passed on GB10, with identical integer error
counters and maximum NMSE difference 3.38e-9 dB against its CPU reference.
The default V100 guard correctly rejected that non-V100 GPU. The IDE launcher
completed a bounded perfect/LS smoke campaign from an unrelated working
directory and restored that directory. Its 32-block WP labels were uncertain
as expected. None of these checks establish V100 hardware compatibility.
