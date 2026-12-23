"""IDE entry point: bounded V100 diagnostics with a portable JSON result.

Without arguments it runs, each as a subprocess with TIMEOUT_SECONDS and a log in
runs/compatibility/results/<UTC time>/, stopping at the first failure:

    fixture     compat_probe.py make on the CPU (only if the fixture is missing)
    reference   compat_probe.py run on the CPU -> reference.json (idem)
    gpu_probe   this file with --probe: the same run on CUDA, then compare()
    regression  a subset of the test suite on this host

The GPU result is "passed" when every bit / block error counter equals the CPU
reference and the NMSE differs by at most 1e-4 dB; otherwise "review_required"
(floating-point differences can legitimately flip a few decoded bits), or "failed"
on an exception.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

GPU_ID = None  # Preserve scheduler visibility; set an index only on an unrestricted host.
REQUIRE_V100 = True
TIMEOUT_SECONDS = 300
ROOT = Path(__file__).resolve().parent
PAYLOAD = ROOT.parents[1]
DATA = PAYLOAD / 'runs' / 'compatibility'


def compare(reference, actual):
    """Compare two compat_probe "run" results case by case.

    Raises ValueError when the comparison itself is invalid: different fixture,
    missing / duplicate / extra (case, estimator) rows, NMSE defined on one side
    only, or a non-finite NMSE difference. Returns the rows whose error counters
    differ, the largest |ΔNMSE| [dB] and ``review_required``.
    """
    if reference['fixture_sha256'] != actual['fixture_sha256']:
        raise ValueError('Fixture hash mismatch')
    expected = {(r['case'], r['estimator']): r for r in reference['metrics']}
    received = {(r['case'], r['estimator']): r for r in actual['metrics']}
    if (not expected or len(expected) != len(reference['metrics']) or
            expected.keys() != received.keys() or len(received) != len(actual['metrics'])):
        raise ValueError('Missing, duplicate, or unexpected metric rows')
    differences = []
    max_nmse = 0.0
    for key, row in received.items():
        ref = expected[key]
        fields = ['bit_errors', 'num_bits', 'block_errors', 'num_blocks']
        if any(row[k] != ref[k] for k in fields):
            differences.append({'case': key, 'reference': {k: ref[k] for k in fields},
                                'actual': {k: row[k] for k in fields}})
        if (row['nmse_db'] is None) != (ref['nmse_db'] is None):
            raise ValueError('NMSE validity mismatch')
        if row['nmse_db'] is not None:
            import math
            delta = float(abs(row['nmse_db'] - ref['nmse_db']))
            if not math.isfinite(delta):
                raise ValueError('Non-finite NMSE')
            max_nmse = max(max_nmse, delta)
    return {'counter_differences': differences, 'max_nmse_db_difference': max_nmse,
            'review_required': bool(differences) or max_nmse > 1e-4}


def probe(output):
    """GPU side: check the device is a V100 (sm_70) when REQUIRE_V100, run the
    compat_probe metrics and precision checks on CUDA, compare with reference.json
    and write the report to ``output``. Returns 0 only when the status is "passed"."""
    import torch
    sys.path.insert(0, str(PAYLOAD))
    # compat_probe is found in this file's own directory (sys.path[0] of the script).
    import compat_probe as cp
    report = {'environment': cp.identity(), 'checks': {}}
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; CPU fallback is not accepted')
        props = torch.cuda.get_device_properties(0)
        report['gpu'] = {'name': props.name, 'capability': [props.major, props.minor],
                         'total_memory_bytes': props.total_memory,
                         'compiled_architectures': torch.cuda.get_arch_list()}
        if REQUIRE_V100 and ('V100' not in props.name or (props.major, props.minor) != (7, 0)):
            raise RuntimeError('Expected V100; this run cannot establish V100 compatibility')
        if REQUIRE_V100 and 'sm_70' not in torch.cuda.get_arch_list():
            raise RuntimeError('PyTorch wheel does not contain sm_70 support')
        torch.set_num_threads(2)
        torch.cuda.reset_peak_memory_stats()
        report.update(fixture_sha256=hashlib.sha256((DATA/'fixture.npz').read_bytes()).hexdigest(),
                      metrics=cp.metrics('cuda'), precision=cp.precision_and_checkpoint('cuda'))
        for dtype, result in report['precision'].items():
            if result.get('supported') and not result.get('successful_step'):
                raise RuntimeError('Training step failed: ' + dtype)
        torch.cuda.synchronize()
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        report['comparison'] = compare(json.loads((DATA/'reference.json').read_text()), report)
        report['status'] = 'review_required' if report['comparison']['review_required'] else 'passed'
    except Exception:
        report.update(status='failed', error=traceback.format_exc())
    Path(output).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return 0 if report['status'] == 'passed' else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--probe':
        return probe(sys.argv[2])
    out = DATA/'results'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    env = dict(os.environ, COMPAT_DATA_DIR=str(DATA), OMP_NUM_THREADS='2',
               PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', MPLCONFIGDIR=str(out/'mpl'))
    if GPU_ID is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(GPU_ID)
    tests = ['test_metrics.py', 'test_cli_metrics.py', 'test_losses.py',
             'test_losses_batched.py', 'test_channel_estimation.py', 'test_physics.py']
    jobs = []
    fixture_parts = [DATA/'fixture.npz', DATA/'fixture.json', DATA/'reference.json']
    if any(p.exists() for p in fixture_parts) and not all(p.exists() for p in fixture_parts):
        raise RuntimeError('Incomplete fixture; move it aside or restore all three fixture files')
    if not all(p.exists() for p in fixture_parts):
        jobs += [('fixture', [sys.executable, str(ROOT/'compat_probe.py'), 'make']),
                 ('reference', [sys.executable, str(ROOT/'compat_probe.py'), 'run', '--device', 'cpu', '--output', str(DATA/'reference.json')])]
    jobs += [('gpu_probe', [sys.executable, str(Path(__file__).resolve()), '--probe', str(out/'probe.json')]),
            ('regression', [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                            *['tests/'+t for t in tests], '-k', 'not compiled',
                            '--junitxml='+str(out/'tests.xml')])]
    results = []
    for name, command in jobs:
        with (out/(name+'.log')).open('w') as log:
            try:
                job_env = dict(env)
                # The fixture and the reference must come from the CPU.
                if name in ('fixture', 'reference'):
                    job_env['CUDA_VISIBLE_DEVICES'] = ''
                code = subprocess.run(command, cwd=PAYLOAD, env=job_env, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS).returncode
            except subprocess.TimeoutExpired:
                code = 124
        results.append({'check': name, 'exit_code': code})
        print(name, code, flush=True)
        if code:
            break
    (out/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    print('Results:', out)
    return int(any(r['exit_code'] for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
