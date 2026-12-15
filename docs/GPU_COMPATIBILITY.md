# GPU compatibility and V100 diagnostics

V100 hardware validation is pending. The candidate profile targets Linux x86_64,
Python 3.12, glibc >= 2.28, and an NVIDIA driver supporting both V100 and CUDA 12.6.
It pins PyTorch `2.14.1+cu126` and Sionna `2.2.0`; direct dependencies are pinned,
but this is not a complete transitive lock file. The CPython 3.12 Linux x86_64
wheel and package metadata were checked; installation on V100 remains unverified.

## Install in a separate environment

From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r tools/compatibility/requirements-v100.txt
.venv/bin/python -m pip install -e ".[study,dev]" -c tools/compatibility/requirements-v100.txt
.venv/bin/python -m pip check
.venv/bin/python tools/compatibility/run_v100_check.py
```

In an IDE, select the new environment and run `tools/compatibility/run_v100_check.py`
without arguments. The script resolves paths independently of the working directory.
It does not install packages, change drivers, or upload results. A working host
NVIDIA driver is required; copying another machine's virtual environment is not supported.

PyTorch's [installation page](https://pytorch.org/get-started/previous-versions/)
lists the CUDA 12.6 build. The [Volta support notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
identifies 2.14 as the last release line with these wheels. CUDA 13 builds must not
be substituted for the pinned V100 build.

## What the launcher does

1. On the first run, generate a small numeric CPU fixture and CPU reference metrics
   under `runs/compatibility/`. Subsequent runs reuse them. Partial fixture sets
   are rejected; move a failed partial set aside before regenerating.
2. Require an actual V100, working CUDA, and a PyTorch wheel containing `sm_70`.
   No silent CPU fallback is accepted. `GPU_ID = None` preserves scheduler GPU
   visibility; set an index only on an unrestricted host. Keep `REQUIRE_V100 = True`
   for V100 acceptance. Set it to false explicitly for tests on other architectures.
3. Replay the same bits, channel arrays, and received samples on GPU. Compare
   BER/BLER integer counters and NMSE with the CPU reference. Changed counters
   or NMSE differences greater than 1e-4 dB require review. The fixture hash and
   complete metric row identities must agree.
4. Exercise one DenoiseNN optimizer step in FP32 and FP16 with GradScaler backoff;
   test BF16 only with native hardware support. Check CPU/GPU checkpoint transfer
   and record peak allocated/reserved memory for the small probe.
5. Run the bounded regression subset: 78 cases, with the optional compiled test
   deselected. Each child process has a 300-second timeout.

Results, logs, and JUnit XML are written to a fresh directory under
`runs/compatibility/results/`. Nonzero exit status means a failure, timeout, or
numerical difference requiring review. The launcher stops after a failed stage.
Missing imports appear in the stage log. Share that result directory for diagnosis;
no SSH access or credentials are needed. Do not run two writers against the same
fixture directory concurrently.

The fixture covers 1UE1L, 1UE2L, and 2UE4L (two layers per UE), 8 RX, CDL-C,
LMMSE detection, perfect CSI and LS-linear, and SNR -10/-5/+10 dB. It uses only
eight blocks per UE per point. This is a portability check, not a statistically
qualified WP measurement. For exact cross-host comparison, copy all three files
`fixture.npz`, `fixture.json`, and `reference.json` together; independently
regenerated channels need not be bitwise identical on different machines.

For standalone diagnostics, `compat_probe.py` supports `make`, `run --device
cpu|cuda --output PATH`, and `ddp --output PATH`. Set `CUDA_VISIBLE_DEVICES=''`
for CPU runs. Set `COMPAT_DATA_DIR` to use a separate fixture directory. The
`ddp` stage tests two CPU processes through Gloo using a test-only wrapper;
it does not add distributed support to production training scripts.

## Validation and limits

The original fixed-data probes passed on aarch64 GB10 and x86_64 RTX PRO 4000
Blackwell, using PyTorch 2.14.1/CUDA 13.0 and Sionna 2.2.0. All 18 evaluation rows
had identical integer error counters across CPU/GPU on both architectures;
maximum NMSE difference against the original CPU reference was 3.38e-9 dB.
FP32/FP16/BF16 steps and checkpoint transfers passed. FP16 needed one GradScaler
backoff from 65536 to 32768. Two-process CPU Gloo probes also passed.
These observations describe small archived probes, not V100 results or performance
benchmarks. Private operational logs and machine connection details are not included.

No V100 execution, multi-GPU NCCL, full training, RT rendering, all-channel GPU
campaign, or complete optimizer/RNG resume is established by these checks. Peak
memory does not predict production training capacity. Production training scripts
still need explicit DDP/AMP integration before those features can be claimed.
