# Eight-RX OTA example: two UEs with two UL layers each

This compact example comes from **SDR_project Experiment94**, recorded on
December 14, 2026. It contains eight real, simultaneous two-UE PUSCH allocations
from the high-SNR baseline, received through eight RX channels. Each UE used
two UL layers/DMRS ports, giving four simultaneous streams.

These are **allocated frequency-domain grids after the receiver FFT**, not
continuous time-domain ADC IQ. No RF hardware or network connection is needed.

```bash
python -m pip install -e ".[lab]"
python -m jupyter lab notebooks/03_ota_8rx_two_ue.ipynb
```

```python
from nr_ul_sim.ota_sample import load_ota_sample
sample = load_ota_sample("examples/ota_8rx_two_ue")
y = sample.arrays["received"]       # [pair, RX, symbol, subcarrier]
h = sample.arrays["channel_oai"]    # [pair, UE, layer, RX, symbol, subcarrier]
```

The loader checks file size, SHA-256, archive members, numeric dtypes, shapes,
finiteness, and allocation metadata. It always uses `allow_pickle=False`.
The sample is supplied in the repository checkout; it is not downloaded by the
loader and is not included in the Python wheel.

## Files and array conventions

- `sample.npz`: numeric-only arrays; no object arrays or pickle.
- `manifest.json`: acquisition settings, array schema, selection policy,
  limitations, byte count, and SHA-256 of `sample.npz`.

| Array | Shape | Meaning |
| --- | --- | --- |
| `received` | `[8, 8, 13, 192]` | Shared received PUSCH grid for both UEs; not duplicated per UE |
| `channel_ls` | `[8, 2, 2, 8, 13, 192]` | Recorded OAI estimates at DMRS positions, including sparse/zero entries |
| `channel_oai` | `[8, 2, 2, 8, 13, 192]` | Recorded OAI interpolated channel estimates |
| `pair_id` | `[8]` | Public ordinal index; not the original frame/slot identifier |
| `rb_start` | `[8]` | Allocation start PRB within the 51-PRB carrier |
| `symbol_indices` | `[13]` | Allocation symbols 0–12 within the slot |
| `dmrs_symbol_indices` | `[3]` | DMRS symbols 0, 5, 10 |
| `dmrs_ports` | `[2, 2]` | Zero-based DMRS port indices: UE 0 uses 0/1; UE 1 uses 2/3 |
| `original_crc_ok` | `[8, 2]` | Both original transport-block CRCs passed in every selected pair |
| `modulation_order` | `[8, 2]` | QAM bits per symbol for each UE |

UE indices are assigned by DMRS port group, not by subscriber identity.
Subcarriers are ordered within the allocated 16 PRB (192 subcarriers).
Arrays retain original OAI fixed-point trace units represented as complex64.
They are not calibrated volts or absolute channel gain; per-layer/RX scaling
must be considered before receiver comparisons. Zero entries in sparse channel
arrays are not measurements of a physically zero channel.

## Acquisition and selection

- NR band n41, carrier 2593.53 MHz, 30 kHz SCS, 30.72 MSps, 51 PRB carrier.
- Eight RX channels; two UEs with two UL layers each; Type 1 DMRS with two CDM
  groups without data. Joint allocations span 16 PRB and 13 symbols.
- The baseline recording lasted approximately 4.2 seconds with offered UDP load
  of 1 Mbps per UE. Its pre-recording UE SNR indications were 26.9/25.3 dB;
  these are receiver indications for the recording, not calibrated sample SNRs.
- Eight entries were chosen at evenly spaced indices among previously evaluated
  baseline pairs whose **original CRC passed for both UEs**. The exporter
  checked matching geometry/timing and exact equality of the two received-grid
  traces. Array values were copied without rescaling or synthesis.
- This is a selected illustration, not all captures or a statistically
  representative dataset. No HARQ-recovered payload or decoded payload is
  published. The original source and detailed export provenance remain private.

## Interpretation limits

`channel_oai` and `channel_ls` are receiver estimates, **not ground-truth H**.
Use the notebook to inspect spatial structure, pilot positions, receiver
estimates, and differences between antennas/layers. It does not report channel
NMSE, BER/BLER, calibrated SNR, or a decoding improvement.

A complete four-port transmitted DMRS reference is not included. Do not feed
this multiuser capture into the single-port `estimate_grid` DMRS laboratory or
interpret `Y/P` as a separated channel. Further receiver reconstruction requires
complete multiport reference generation, CDM separation, scaling, and scheduling
metadata. The export deliberately excludes identifiers and decoded payloads.

CRC-selected slots and repeated HARQ transmissions are correlated; they cannot
establish BLER or throughput. The source baseline recorded **962 TX-error-counter
increments** during capture. This example is not an error-free RF qualification.
The full campaign also had transport/signal-quality limitations and a separately
qualified partial-band/low-SNR case; that case is not included here.

No IMSI/SUPI, RNTI, IP/MAC addresses, absolute timestamps, machine names, local
paths, credentials, operational logs, or decoded application payloads are
included in the exported schema. Received waveforms remain measured radio data,
not synthetic anonymized signals. See the repository license for this example.
