# Local validation

Validated using the existing project environment: PyTorch 2.14.1+cu130,
Sionna 2.2, and an NVIDIA GB10 CUDA device. V100 was not available.

- Full geometry: 64 RX ports, 16 PRB, two UEs, two layers per UE.
- Smoke: three independent CDL-C channels, three QPSK slots, three BCE training
  epochs, saved/reloaded best checkpoint and actual decoded BLER for perfect CSI,
  linear LS and model. Validation BCE decreased from 0.077288 to 0.076827.
  This is an execution check, not evidence of generalization or BLER improvement.
- Extended run: CDL-B/C/D, UMa and UMi, each with three channel drops and
  QPSK/16-QAM/64-QAM. Two slots per shard at 0 dB: 15 channels, 45 shards, 90 slots.
  One BCE epoch completed across the training split, independent validation
  completed, and 15 test shards were decoded for all three estimators.
- Repeated extended generation preserved the SHA-256 checksum of every NPZ.
- CPU mathematical tests passed: the differentiable four-stream equalizer
  matches Sionna's LMMSE output/noise variance at 64 RX and has finite nonzero
  gradients; every modulation of a channel remains in the same split.
- Final IDE smoke run passed again, including CSV, JSON, Markdown and PNG output.

The extended arrays occupy about 302.8 MiB: 175.2 MiB of channels (including
shared effective H) and 127.6 MiB of sample shards. Scaling these measurements to
the large defaults estimates approximately **306 GiB** of arrays. This is an
estimate from a small 0 dB pilot; reserve extra capacity for compression
variation, checkpoints and reports. The full large dataset was not generated.

Model decoding currently assumes zero CSI error variance, while linear LS uses
its estimator's variance. Small runs and a single tested SNR do not establish
reliable BLER curves or a working point. The final smoke artifacts are under
`runs/smoke`; extended artifacts are under `runs/validation_all_families`.
