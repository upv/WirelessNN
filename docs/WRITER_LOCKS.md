# Writer ownership, interruption, and recovery

Every `wp_study` stage (including report/train/init), the CLI wrappers, and
`run_wp_study_ide.py` use the same writer context. Merge also acquires a marker
on each source while copying it; a check-before-copy is not sufficient. Sources
must therefore be writable and must not be used by another writer concurrently.
Acquisition is nonblocking, so conflicting merges fail rather than deadlock.

## Protocol and migration

The rendezvous remains `.writer.lock`, acquired atomically with
`O_CREAT | O_EXCL`. Existing old PID-only writers and new writers exclude each
other in both directions. Strict acquisition never removes an existing marker;
explicit IDE recovery is described below. This relies
on the filesystem implementing atomic exclusive create across all participating
clients, as the legacy protocol did; validate this for any shared filesystem.
No `flock` is introduced, and no existing flock inode is removed or replaced.
Direct writes bypassing the entry points are outside the protocol.

New records contain a unique owner UUID, PID, hostname, UTC acquisition time,
Linux boot ID, hashed machine ID, PID namespace, and process start ticks. No TTL
is used. A missing local PID alone never establishes remote owner death.
PID start ticks distinguish a reused PID from the original owner. procfs must
represent the current process namespace. Unknown or partial records remain
protected, including a crash immediately after exclusive creation.

Normal exit, Python exceptions, Ctrl+C/SIGINT and handled SIGTERM unwind the
writer context and release its own marker. SIGTERM exits with status 143;
SIGINT raises KeyboardInterrupt. Previous signal handlers are restored. Handlers
are temporarily replaced only while holding/acquiring markers, on the main
Python thread. Signals are deferred around ownership registration and cleanup.
Native calls may delay Python signal handling; an IDE that escalates to SIGKILL
must be treated as an abrupt crash. This is not a guarantee of cleanup after
SIGKILL, interpreter failure, or power loss.

Cleanup checks the original device/inode and completed metadata and refuses to
delete an externally replaced marker. Never manually replace/remove a marker
while clients can be active: no pathname protocol can prevent arbitrary clients
from deleting each other's ownership evidence.

## Inspection and bounded local recovery

Inspection is read-only:

```bash
python -m wp_study.locking inspect --out RUN_DIRECTORY
```

A failed acquisition also reports the known owner and inspection state. Do not
publish these reports without reviewing machine identity and local paths.

For a complete v2 marker on a confirmed local ext4/xfs/btrfs/tmpfs mount, recovery
is available only when hostname, machine identity, boot and PID namespace match
and the original process is provably gone or its PID has been reused:

```bash
python -m wp_study.locking recover-local --out RUN_DIRECTORY --owner EXACT_OWNER_UUID
```

Run this only after inspection. The study is strict by default; the explicit
IDE opt-in below invokes the same recovery function after inspection.
Concurrent reclaimers serialize using a separate exclusive `.writer.recovery`
marker. They revalidate the exact owner and marker before unlinking it. Old
writers cannot acquire the existing writer marker until it is removed; no
reclaimer subsequently removes a successor's marker. A crashed recovery guard
is never stolen automatically. Completed channel/result files are not changed.

A different boot, shared/network/unknown filesystem, foreign hostname or PID
namespace, missing process identity, legacy PID-only marker, partial metadata,
or a stale recovery guard requires operator-led offline recovery. A process
on another host may still be alive even when its PID does not exist locally.
Even a changed boot ID is deliberately insufficient because copied markers and
cloned host identities are possible. Mount type alone does not establish that
all filesystem clients follow the protocol.

## Offline recovery for uncertain ownership

1. Identify the mount and every client (including containers, schedulers,
   older software, and any separate flock users). Preserve the marker and
   diagnostic output. Do not infer safety from age or a locally missing PID.
2. The operator must stop/fence all potential writers and prevent new starts
   on every client. This task does not authorize stopping unrelated processes.
   If that cannot be established, leave the marker in place and use a new output.
3. While writers remain fenced, preserve the original marker and any recovery
   guard by archiving them to unique names outside the active marker paths.
   Do not unlink an inode on which a client could still hold flock. No automatic
   cleanup command for this uncertain case is supplied.
4. Check existing study/channel checksums and immutable configuration. Re-enable
   only one writer initially, run through the normal entry point, then restore
   normal scheduling. Keep the archived evidence. Do not edit results in place.

The originally reported PID-only production lock cannot be safely recovered
from its PID alone; this change intentionally does not delete or upgrade it.

## Server acceptance on the target filesystem

Use an isolated checkout of this change and the existing compatible Python
3.12 environment. No sudo, driver changes, or system package installation is
needed. Inspect `/backup` before running tests:

```bash
findmnt -T /backup -o TARGET,SOURCE,FSTYPE,OPTIONS
```

If it is shared, identify all clients and verify cross-client `O_EXCL` behavior
before treating exclusion as established. The following tests verify processes
on one host only. Run the full suite on supported local temporary storage:
some tests assert local ownership states, and some recovery tests skip on shared
or unsupported filesystems. Neither a skip nor a local run verifies shared
storage. Never point pytest at an existing production run.

From the isolated checkout, with its interpreter activated:

```bash
TEST_ROOT="$(mktemp -d /tmp/wp-lock-acceptance.XXXXXX)"
export TEST_ROOT
findmnt -T "$TEST_ROOT" -J -o TARGET,SOURCE,FSTYPE,OPTIONS > "$TEST_ROOT/mount.json"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MPLBACKEND=Agg \
  python -m pytest tests/test_writer_lock.py tests/test_wp_study.py -q -rA \
  --basetemp "$TEST_ROOT/pytest" --junitxml="$TEST_ROOT/tests.xml" \
  > "$TEST_ROOT/tests.log" 2>&1
```

For a separate same-host exclusion check on the intended shared mount, use
another fresh directory and the filesystem-independent subset:

```bash
SHARED_TEST_ROOT="$(mktemp -d /backup/wp-lock-exclusion.XXXXXX)"
findmnt -T "$SHARED_TEST_ROOT" -J -o TARGET,SOURCE,FSTYPE,OPTIONS > "$SHARED_TEST_ROOT/mount.json"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MPLBACKEND=Agg \
  python -m pytest tests/test_writer_lock.py -q -rA \
  -k 'parallel_and_migration or partial_legacy_unknown or signal_cleanup or simultaneous_first_acquisition or release_preserves_replacement or merge_refuses_busy_source' \
  --basetemp "$SHARED_TEST_ROOT/pytest" > "$SHARED_TEST_ROOT/tests.log" 2>&1
```

This does not replace checking atomic exclusive create from every client.
Leave shared-storage acceptance unverified until cross-client checks are complete.

The tests exercise the real IDE Python entry point with temporary outputs,
SIGINT/SIGTERM/SIGKILL, rejection of stale owners, explicit proven-dead recovery,
and a complete real CPU smoke simulation after restart. Signal injection is an
IDE-stop simulation, not verification of the actual IDE Stop button.

For a bounded actual CUDA run through that same entry point, use a fresh output:

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$TEST_ROOT/gpu.csv"
OMP_NUM_THREADS=2 MPLBACKEND=Agg python - <<'PY'
import os
from pathlib import Path
import run_wp_study_ide as ide
ide.CONFIG_FILE = 'configs/wp_study/smoke.json'
ide.CONFIG_OVERRIDES = {}
ide.OUTPUT_DIRECTORY = str(Path(os.environ['TEST_ROOT']) / 'ide_cuda')
ide.DEVICE = 'cuda'
ide.GPU_ID = 0
ide.MAX_NEW_SEARCHES = 2
assert ide.run() == 0
assert not (Path(ide.OUTPUT_DIRECTORY) / '.writer.lock').exists()
assert (Path(ide.OUTPUT_DIRECTORY) / 'report.html').exists()
PY
```

Acceptance: all applicable tests pass; no overlap of old/new writers; SIGINT and
SIGTERM release only their own marker; SIGKILL restart is blocked until verified
recovery; unknown/foreign/shared owners remain protected; both CSI smoke results
and HTML report exist; the actual selected CUDA device is recorded. Preserve
logs, mount details and driver version. The low-budget WP labels may be uncertain.
For actual IDE verification, use a fresh test output and record whether Stop
sent SIGINT, SIGTERM, or force-killed the interpreter; do not describe the injected
signal tests as a GUI test. This acceptance does not test two-GPU DDP/NCCL.

## Opt-in restart from an IDE

Strict acquisition remains the default. To restart after a forceful Stop without
running the recovery CLI manually, explicitly set:

```python
RECOVER_DEAD_LOCAL_LOCK = True
```

For MIMO64, edit `mimo64_lab/settings.py`. This covers
`run_generate_channels.py`, `run_generate_dataset.py`, `run_train.py`,
`run_evaluate_bler.py`, and `run_smoke.py`, which all acquire the run's writer
lock. `mimo64_lab/run_debug.py` only reads samples and does not acquire a writer
lock; it does not recover markers.

For the top-level IDE launchers, edit the same setting in the file you run:

- `run_wp_study_ide.py`
- `run_generate_channels_ide.py`
- `run_generate_denoiserx_dataset_ide.py`
- `run_channel_statistics_ide.py`
- `run_debug_denoiserx_ide.py`
- `run_denoiserx_demo_ide.py` (also passes its explicit policy to its child launchers)

The top-level launchers scope this policy to their `run()` invocation, including
source locks used by that invocation. Exiting restores the previous policy.
CLI commands and normal library calls remain strict. Library callers may opt in
for one acquisition using `lock(root, recover_dead_local=True)`.

On an acquisition conflict, the launcher inspects the marker. Only
`recoverable is True` with a complete owner identity can proceed. It passes the
exact observed owner UUID to the existing `recover_local` operation, which
serializes recovery and revalidates owner, process death, filesystem, inode and
contents. After successful recovery it attempts ordinary exclusive acquisition
**once**. A competing writer winning that attempt causes refusal, not another
recovery. There is no waiting loop or age-based stale-lock heuristic.

Active, foreign, shared-filesystem, legacy, partial and otherwise unverified
markers are retained. Changed ownership or a recovery guard causes refusal.
Diagnostics in the IDE console/Python logging record the observed state and
owner UUID, attempted recovery, refusal, and successful replacement ownership.
The setting never removes `workers.lock`, `.workers.lock` or an uncertain
`.writer.recovery` marker. Filesystem classification is observed locally; never
force a network filesystem into the local allowlist.

Recovery only handles ownership. It does not change data/output semantics:
MIMO64 generation resumes completed shards, while training still starts a fresh
training run, and evaluation creates a new report directory. DenoiseRx dataset
and statistics launchers still obey `EXISTING_OUTPUT` (including archival);
recovering a lock does not turn them into resumable generators. Check that
setting before restarting. No channel/data artifact is deleted by recovery.

### Regression checks

`tests/test_ide_lock_restart.py` exercises strict defaults, scoped opt-in,
refusals, simultaneous recovery, changed ownership, a writer winning the single
retry, and propagation of exceptions raised inside protected work. It also runs
`mimo64_lab/run_generate_dataset.py` through `runpy` in a subprocess, pauses only
after a real CPU-generated shard is committed, sends SIGKILL, checks strict
refusal, then restarts the same entry with the option enabled. Completed array
checksums must survive and the dataset must finish. All outputs are temporary.
This is an injected-stop Python entry test, not a GUI Stop/F5 test or a V100 test.

Additional stage tests in `tests/test_mimo64_stage_restart.py` inject SIGKILL
while the actual training entry computes a loss and while the evaluation entry
decodes a transport block. Opt-in restart must finish without changing existing
channel/sample/checkpoint checksums. A separate stop at plot presentation verifies
that the writer lock has already been released and strict restart needs no
recovery. Presentation is paused by a test hook; this does not emulate a real GUI.
