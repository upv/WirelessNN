# DenoiseRx IDE laboratory

Run the four files at the checkout root in this order. Edit the settings at the top;
paths are anchored to the file, independent of the IDE working directory.
Select the project Python environment (PyTorch, Sionna, NumPy, Matplotlib).
The first three entry points default to CUDA and fail if it is unavailable. Set
`DEVICE = "cpu"` for CPU runs. Restart the IDE process before switching device.
Use `CUDA_VISIBLE_DEVICES` before starting Python to select a physical GPU.

1. `run_generate_channels_ide.py`: save reusable CIR coefficients `a`, delays
   `tau`, full OFDM `h`, generation metadata, hashes and channel features.
2. `run_generate_denoiserx_dataset_ide.py`: replay these channels with fresh
   encoded PUSCH payloads and AWGN at each configured SNR, preserving full MIMO
   slots. Each NPZ is a small batch; generation does not accumulate the dataset
   in RAM. The output directory must be new.
3. `run_debug_denoiserx_ide.py`: load a sample, run DenoiseRx, differentiable
   LMMSE and bit BCE, then backpropagate. Inspect the `debug` dictionary in the
   IDE, or set a breakpoint inside `debug_sample`. It contains input tensors,
   channel estimates, equalized symbols, effective noise, loss and gradients.
   No optimizer step is performed. `CHECKPOINT = None` uses an initialized
   residual model, not trained weights. Optional checkpoints must use the
   existing CE-zoo DenoiseRx format and matching DMRS configuration.
4. `run_channel_statistics_ide.py`: write `statistics.json`, explanatory README
   and per-channel frequency/time correlation PNGs to a new directory.

## Channel and scenario settings

Both generation entry points use `configs/denoiserx_lab.json`. The small default
uses CDL-B/C/D, two independent channel drops per family, 1UE1L and QPSK/16QAM/64QAM.
Supported `channels`: `cdl-b`, `cdl-c`, `cdl-d`, `uma`, `umi`, `rt`.
Supported `scenarios`: `1UE1L`, `1UE2L`, `2UE4L` (two UEs, two layers each).
The underlying WP configuration also controls delay spread, speed, PRBs, carrier,
DMRS and RT geometry. RT requires the project's Sionna RT dependencies; its
`empty` scene is LOS geometry, not an imported urban environment. No silent
replacement by another channel model is made.

Channel IDs group all modulations and SNRs from the same drop. Split training
and validation by **channel_id**, not sample or slot, to prevent leakage.
Existing channels are checksum/configuration-checked before reuse. Copy the bank,
dataset and configuration between machines; NPZ loading does not require pickle.
RT replay from saved channels does not rerun the ray tracer. An incomplete
manifest after interruption has `complete: false`; use a new dataset output
folder for a fresh run. The bank uses the WP writer lock and supports reuse.

## Dataset schema 1

`manifest.json` records configuration, completion, modulation, scenario, SNR,
slot count, channel ID, source-channel SHA256 and each sample SHA256.
NPZ arrays use complex64/float32 as produced by the simulator:

| Array | Axes / meaning |
| --- | --- |
| `h_ls` | B, BS=1, RX, UE, layer, DMRS symbol, despread frequency block |
| `h_true` | Channel batch, BS=1, RX, UE, layer, OFDM symbol, used subcarrier; includes precoding and per-UE layer scaling |
| `y` | B, BS=1, RX, OFDM symbol, used subcarrier |
| `x_data` | B, UE, layer, data-symbol index; unit-energy QAM before precoding/power scaling |
| `data_bits` | B, UE, layer, data-symbol index, QAM bit; Gray labels aligned with `x_data` |
| `coded_bits` | B, UE, coded bit; actual encoder output before QAM/layer mapping |
| `payload_bits` | B, UE, transport-block bit; separate from coded BCE targets |
| `data_mask` | UE, layer, OFDM symbol, used subcarrier; true at data REs |
| `noise_var` | Scalar raw complex AWGN variance |
| `ls_variance` | B; average despread LS variance |
| `dmrs_symbols` | DMRS OFDM-symbol indices |

Data-symbol order follows the resource-grid mapper (row-major symbol/subcarrier
order over `data_mask`). A frozen channel may have batch size one and broadcast
across payload slots. All users in a sample share the configured modulation.
There is no external interference in this dataset.

BCE is computed with the project's `complex_bce`, which derives coded bit labels
from the saved QAM targets and differentiates through equalization and the model.
The debug receiver uses thermal-noise LMMSE with zero assumed estimation-error
covariance; its post-equalization noise is an approximation under imperfect CSI.
It is not a BLER or calibrated error-variance evaluation. At high SNR, QPSK BCE
and gradients can saturate near zero; inspect a lower-SNR sample for debugging.
The old CE-zoo Huber/MSE trainer does not directly consume this full-slot format.

Statistics describe individual normalized channel drops, not measured absolute
path loss. Frequency correlations cover the full saved FFT grid; time correlations
span only one slot. RX eigenvalues are from the uncentered spatial second moment.
Delay spread features use the CIR. Pool many independent drops before making
population or long-term coherence claims.

## Validation

The full-slot tests verify QAM symbol reconstruction from actual encoder bits,
reverse layer mapping of `data_bits`, finite nonzero BCE gradients, checksum
rejection, output protection and correlation normalization. Coverage includes
1UE1L/QPSK, 1UE2L/16QAM and 2UE4L/64QAM on CPU. A separate local CUDA smoke run
verified 2UE4L/16QAM forward/backward. Channel generation was exercised for all
six families and all three scenarios, including the empty RT scene. This is
not a V100 hardware validation or a trained-model quality benchmark.
