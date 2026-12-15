# UL DMRS laboratory

The laboratory shows how DMRS placement and channel reconstruction affect
PUSCH decoding. It runs on top of the existing simulator; its standard channel
estimators and CLI remain unchanged.

## Getting started

The primary interactive interface is **Jupyter and the Python API**:

```bash
python -m pip install -e ".[lab]"
python -m jupyter lab notebooks/01_dmrs_simulation.ipynb
```

The notebook lets you change the configuration, capture all slots and antennas,
inspect raw LS and weights, modify channel estimates, and decode the same capture
again. It saves source bits, TX, noise-free RX, noise, RX, true channel, estimates,
variance, LLRs, decoded bits, and CRC results. Widgets select slots, antennas, and
slices; all variables are also directly accessible in Python.

`notebooks/02_dmrs_iq_recording.ipynb` covers real IQ recordings. By default, it
runs an explicitly labeled synthetic round trip with known CFO. An actual
recording requires its acquisition parameters and exact DMRS sequence.

### Python without Jupyter

```python
from nr_ul_sim import SimConfig, NRUplinkSimulator
from nr_ul_sim.dmrs_capture import Capture, capture_simulation, estimate_grid, evaluate_simulation

cfg = SimConfig(num_prb=8, fft_size=128, num_ue=1, num_layers=1,
                num_ue_ant=1, num_rx_ant=2, num_interferers=0,
                receivers=("lmmse",), channel_estimators=("perfect",))
sim = NRUplinkSimulator(cfg)
capture = capture_simulation(sim, snr_db=10., slots=8)
est = estimate_grid(capture.arrays["received"], capture.arrays["pilots"],
                    time="linear_extrapolate",
                    noise_variance=capture.metadata["noise_variance"])
result = evaluate_simulation(sim, capture, {"my_estimator": est})
capture.save("results/my_capture.npz")
restored = Capture.load("results/my_capture.npz")
```

For replay, create `SimConfig(**restored.metadata["config"])`. Decoding checks
that the configuration matches the capture and does not generate new data.
The public channel/RX layout is `[slot, rx, symbol, allocated_subcarrier]`.
`Estimate` contains `h`, `variance`, `ls`, `time_weights`, `frequency_weights`,
`symbols`, and `carriers`. The notebook includes a custom estimator example.

### Real IQ recordings

`nr_ul_sim.iq_recording.load_iq` reads complex NPY/NPZ arrays `[RX,sample]` and
little-endian raw IQ (`cf32_le`, `ci16_le`): sample → channel → I,Q.
Channel order, RX count, and scaling are explicit. Object/pickle NPZ archives
are unsupported; legacy specialized archives require a trusted export to
numeric arrays. A frequency grid already exported by a receiver can be passed
directly to `estimate_grid(grid[None], reference)` without another FFT.

`ofdm_demodulate` requires the sample rate, FFT size, CP start index, and CP
length for each symbol. It compensates the specified CFO and applies a unitary
FFT with fftshift ordering. Allocated-band indices must be contiguous FFT bins
in fftshift order. There is no automatic PUSCH search, synchronization, SDR
acquisition, or scheduling inference.

Estimation for one isolated TX port requires a complex reference DMRS array
`[symbol, allocated_subcarrier]` that matches the recording, with zeros outside
pilots. Obtain it from PHY/scheduling metadata or the transmitter. Multiple
ports require separate CDM separation, which the educational estimator omits.

Channel NMSE cannot be computed without true H; BER/BLER cannot be computed
without the transmitted payload. Diagnostics hold out an entire DMRS symbol
and check the prediction `Hhat * pilot` against its received samples. This is
a noisy prediction residual, not channel NMSE. Temporal holdout is unavailable
with only one DMRS symbol. LDPC/CRC for real recordings requires complete,
consistent decoder metadata.

### Batch runs and HTML

In the installed project environment:

```bash
python -m nr_ul_sim.dmrs_lab --quick --out results/dmrs_first
```

Open `results/dmrs_first/index.html` in a browser. No server, internet connection,
Jupyter, or additional dependencies are needed. Select a scenario/SNR and a
frequency/time method pair, then move the sliders or click the channel map.
Plots show the first slot and RX antenna 0; metrics cover all slots. NPZ files
retain every RX antenna for the first slot at each point.

By default, `--quick` uses only two slots per point, 8 PRB, a speed of 120 km/h,
SNR values of 0/15 dB, and additionalPosition 0/3 (0/1 for length=2).
This is a smoke test and interface introduction, not a BLER measurement.
Explicit parameters override `--quick` defaults.
Torch uses four CPU threads by default (`--threads 4`): a large thread pool can
substantially slow decoding on small grids. Every run requires a new directory;
existing results are never overwritten.

## Suggested experiments

1. **Time density.** Compare additionalPosition 0, 1, 2, and 3 on slow and fast
   channels. Inspect actual DMRS symbol indices, errors at slot edges, and useful
   bits per slot in addition to BLER.

   ```bash
   python -m nr_ul_sim.dmrs_lab --positions 0 1 2 3 --speeds 3 120 \
     --snr -5 0 5 10 15 20 --slots 500 --out results/dmrs_density
   ```

2. **Interpolation and extrapolation.** Fix the grid and compare `linear_hold`
   with `linear_extrapolate`. Estimates match inside the pilot interval and
   differ beyond it. Also compare `nearest` and `average`. With one DMRS symbol,
   the temporal slope is unknown: all methods hold the single estimate constant.
   For double-symbol DMRS, also examine the short interval between adjacent
   pilots: extending its slope can amplify noise.

   ```bash
   python -m nr_ul_sim.dmrs_lab --positions 1 --speeds 120 300 \
     --time nearest linear_hold linear_extrapolate average \
     --snr 0 10 20 --slots 500 --out results/dmrs_time
   ```

3. **Frequency selectivity.** Increase delay spread and compare nearest-pilot
   estimation with linear interpolation using edge hold or extrapolation.
   `--frequency` and `--time` form a Cartesian product of methods.

   ```bash
   python -m nr_ul_sim.dmrs_lab --positions 1 --speeds 3 --delays 30 300 1000 \
     --frequency nearest linear_hold linear_extrapolate --time linear_hold \
     --snr 0 10 20 --slots 500 --out results/dmrs_frequency
   ```

4. **Grids and overhead.** Repeat with `--mapping B`, `--length 2 --positions 0 1`,
   and `--cdm-groups 2`. Keep SNR, MCS, channel, and slot count unchanged when
   comparing with the first run. Exported CSV files can be compared across runs;
   each HTML report contains only its own run.

A budget of 500 slots is a starting sample, not a guarantee of sufficient
precision. Increase `--slots`, refine SNR near the BLER transition, and repeat
with different `--seed` values. List all options with
`python -m nr_ul_sim.dmrs_lab --help`.

## Model scope

- One UE, one layer, one TX port; 1/2/4/8/16/32/64 RX antennas; an LMMSE receiver;
  QPSK/16-QAM/64-QAM with the project's MCS presets and actual LDPC decoding.
- DMRS Type 1, mapping A/B, a full 14-symbol allocation, and standard type-A
  position=2; length 1/2 and 1/2 CDM groups without data. Type 2, arbitrary
  nonstandard masks, and multiuser MIMO are outside the scope.
- CDL-B/C/D, configurable speed and RMS delay spread, normalized channel energy.
  SNR is per RE/RX antenna, **not Eb/N0**. There is no intercell interference.
- Pilot counts and positions come from the actual Sionna grid, not a hand-drawn
  pattern. Configurations are validated before execution. For length=2, only
  additionalPosition 0/1 is allowed.

See [Sionna PUSCHDMRSConfig](https://nvlabs.github.io/sionna/v2.2.0/phy/api/nr/sionna.phy.nr.PUSCHDMRSConfig.html),
which implements DMRS from 3GPP TS 38.211 §6.4.1.1. additionalPosition specifies
the maximum number of additional positions; always inspect the actual grid.

The educational estimator computes `H_LS = Y_p / P`, followed by
`H_hat = W_time H_LS W_freq^T`. It uses independent nonzero pilots from one port
without CDM despreading. One TX port does not require stream separation. This
is deliberately different from Sionna's built-in PUSCH LS, which averages
neighboring estimates during despreading. The educational mode isolates the
effect of interpolation weights.

| Method | Between pilots | Beyond the outermost pilots |
| --- | --- | --- |
| `nearest` | Nearest estimate | Hold the edge estimate |
| `linear_hold` | Linear combination of two neighbors | Hold the edge estimate |
| `linear_extrapolate` | The same linear combination | Extend the outermost secant |
| `average` | Mean of all pilots along the selected axis | The same mean |

The frequency matrix is applied first, followed by the time matrix.
Interpolation operates on complex values, without separate phase interpolation.
All methods are **offline** and may use future pilots within a slot; they do not
implement a causal receiver. Temporal extrapolation does not extend the channel
into the next slot.

Thermal noise variance propagates through squared weights. Negative or large
extrapolation weights amplify noise. Interpolation bias is not included in this
variance, so LMMSE can be overconfident. `perfect` uses the true channel on the
same slots as a reference for estimation losses.

## Metrics and reproducibility

`metrics.csv` contains BER, BLER, actual error/bit/TB counts, a 95% Wilson BLER
interval, NMSE on data REs (the entire grid, inside the DMRS-symbol interval, and
outside it), TB size, the reserved-RE fraction, and goodput.

- NMSE = sum of `|H_hat-H|²` / sum of `|H|²` over all slots and RX antennas.
  Pilots and reserved REs are excluded. An empty region is recorded as `null`.
- Goodput = `TB_bits × (1 − BLER)` useful bits per slot; Mbps is obtained by
  dividing by the allocation duration from the resource grid. HARQ/MAC overhead
  is excluded. Additional pilots change available data REs and TB size, so BLER
  alone is insufficient. The reserved-RE fraction includes zero-valued CDM
  positions.
- With zero errors, BLER remains zero and has a nonzero upper confidence bound.
  The laboratory does not introduce artificial floors or working points.
- All methods at one point receive the same bits, channel, and noise. The same
  seed across different DMRS grids does **not** guarantee identical channels:
  TB size changes random-number consumption. Compare distributions and repeat
  measurements with multiple seeds; do not attribute the difference between
  two individual slots to the grid change alone.
- Slots are independent realizations, not a continuous UE trajectory. Per-point
  seeds, exact slot budgets, configurations, and Sionna/Torch/NumPy versions
  are saved. Keep versions, device, and batch size fixed when reproducing runs.
- The frequency-domain channel model captures changes between OFDM symbols,
  but not ICI, CFO, synchronization errors, power control, or CP violations
  caused by long channels. High speeds and large delay spreads are studied
  only within these model assumptions.

`summary.png` provides a curve overview. `results.json` stores arguments,
configurations, versions, and status (`running` if interrupted, `complete` when
finished). NPZ files contain `truth`, `received`, `pilots`, `grid_type`, `methods`,
`estimate_i`, `frequency_weights_i`, and `time_weights_i`. `perfect` has no weight
matrices. `grid_type`: 0=data, 1=reserved zero, 2=nonzero pilot.

```python
import numpy as np
z = np.load("results/dmrs_first/case001_snr1.npz")
print(z["methods"])
h = z["truth"]                 # [rx_ant, 14, used_subcarriers], complex
h_hat = z["estimate_1"]        # Same layout
w = z["time_weights_1"]        # [14, number_of_DMRS_symbols]
```

## Debugging

VS Code → Run and Debug → **DMRS lab: inspect pilots and interpolation**.
Each run prompts for a new results directory. Useful breakpoints:

- `PilotEstimator.__init__`: nonzero pilots, `symbols`, `carriers`, `wf`, `wt`;
- `PilotEstimator.__call__`: `ls`, reconstructed `h`, variance;
- `run_case`: `slot`, true channel, estimates, and LDPC decoder output.

Implementation: `nr_ul_sim/dmrs_lab.py`; visualization:
`nr_ul_sim/dmrs_lab_report.py`. Checks:
`python -m pytest tests/test_dmrs_lab.py -q`.
