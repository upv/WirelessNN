"""Opt-in recovery races and real IDE-entry restart in isolated scratch directories."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
from wp_study import locking
from test_writer_lock import dead_owner, start, stop, ROOT


def require_local(root):
    if locking.filesystem(root)['type'] not in locking.LOCAL_FILESYSTEMS:
        pytest.skip('Recovery requires a confirmed local filesystem')


def test_opt_in_and_policy_reset(tmp_path, caplog):
    require_local(tmp_path)
    original = dead_owner(tmp_path)
    with pytest.raises(RuntimeError, match='No automatic removal'):
        with locking.lock(tmp_path):
            pass
    with locking.recovery_policy(True):
        with locking.lock(tmp_path) as owner:
            assert owner['owner_id'] != original['owner_id']
    assert 'Recovered dead local owner' in caplog.text
    (tmp_path / 'ready').unlink()
    dead_owner(tmp_path)
    with pytest.raises(RuntimeError):
        with locking.lock(tmp_path):
            pass


@pytest.mark.parametrize('kind', ['active', 'legacy', 'partial', 'foreign', 'shared', 'unknown_fs', 'namespace', 'guard'])
def test_unverified_markers_untouched(tmp_path, monkeypatch, kind):
    require_local(tmp_path)
    owner = locking.owner_metadata()
    if kind == 'foreign': owner['hostname'] += '-foreign'
    if kind == 'namespace': owner['pid_namespace'] = 'pid:[1]'
    if kind == 'guard':
        owner = dead_owner(tmp_path)
        (tmp_path / '.writer.recovery').write_text('unknown guard')
    raw = ('12345' if kind == 'legacy' else '{' if kind == 'partial' else json.dumps(owner)).encode()
    path = tmp_path / '.writer.lock'
    path.write_bytes(raw)
    if kind in ('shared', 'unknown_fs'):
        monkeypatch.setattr(locking, 'filesystem', lambda _: {'type': 'nfs' if kind == 'shared' else 'unknown'})
    with pytest.raises(RuntimeError):
        with locking.lock(tmp_path, recover_dead_local=True):
            pytest.fail('must refuse')
    assert path.read_bytes() == raw
    if kind == 'guard': assert (tmp_path / '.writer.recovery').read_text() == 'unknown guard'


def test_owner_changed_between_inspection_and_recovery(tmp_path, monkeypatch):
    require_local(tmp_path)
    dead_owner(tmp_path)
    original = locking.recover_local
    replacement = locking.owner_metadata()
    path = tmp_path / '.writer.lock'
    def replace(root, owner_id):
        path.write_text(json.dumps(replacement))
        return original(root, owner_id)
    monkeypatch.setattr(locking, 'recover_local', replace)
    with pytest.raises(RuntimeError, match='Owner changed'):
        with locking.lock(tmp_path, recover_dead_local=True): pass
    assert json.loads(path.read_text()) == replacement


def test_retry_does_not_recover_a_successor(tmp_path, monkeypatch):
    require_local(tmp_path)
    dead_owner(tmp_path)
    original = locking.recover_local
    successor = locking.owner_metadata()
    calls = []
    def competing_writer(root, owner_id):
        calls.append(owner_id)
        result = original(root, owner_id)
        (tmp_path / '.writer.lock').write_text(json.dumps(successor))
        return result
    monkeypatch.setattr(locking, 'recover_local', competing_writer)
    with pytest.raises(RuntimeError, match='without further recovery'):
        with locking.lock(tmp_path, recover_dead_local=True): pass
    assert len(calls) == 1
    assert json.loads((tmp_path / '.writer.lock').read_text()) == successor


def test_body_error_is_not_an_acquisition_conflict(tmp_path, monkeypatch):
    def unexpected(*args): pytest.fail('Protected-body exceptions must not trigger recovery')
    monkeypatch.setattr(locking, 'inspect_lock', unexpected)
    with pytest.raises(FileExistsError):
        with locking.lock(tmp_path, recover_dead_local=True):
            raise FileExistsError(17, 'body error', str(tmp_path / '.writer.lock'))
    assert not (tmp_path / '.writer.lock').exists()


def test_two_recoverers_observe_same_owner(tmp_path):
    require_local(tmp_path)
    old = dead_owner(tmp_path)
    code = '''
import os,sys,time
from pathlib import Path
from wp_study import locking
root=Path(sys.argv[1]); original=locking.inspect_lock

def inspect(root):
    result=original(root)
    (root/f'observed-{os.getpid()}').write_text('ready')
    deadline=time.monotonic()+15
    while len(list(root.glob('observed-*'))) < 2:
        if time.monotonic()>deadline: raise RuntimeError('barrier timeout')
        time.sleep(.01)
    return result
locking.inspect_lock=inspect
with locking.lock(root,recover_dead_local=True) as owner:
    (root/'winner').write_text(owner['owner_id'])
    time.sleep(60)
'''
    procs = [start(tmp_path, code), start(tmp_path, code)]
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if (tmp_path/'winner').exists() and any(p.poll() is not None for p in procs): break
            time.sleep(.02)
        assert (tmp_path/'winner').exists()
        assert sum(p.poll() is None for p in procs) == 1
        current = json.loads((tmp_path/'.writer.lock').read_text())
        assert current['owner_id'] == (tmp_path/'winner').read_text() != old['owner_id']
        assert not locking.inspect_lock(tmp_path)['recoverable']
    finally:
        for p in procs: stop(p)


def test_mimo_generator_entry_sigkill_and_restart(tmp_path):
    """Run the actual entry with CPU simulation; inject a pause only after a committed shard."""
    require_local(tmp_path)
    prefix = f'''
import sys,runpy,time
from pathlib import Path
sys.path.insert(0,{str(ROOT)!r})
from mimo64_lab import settings as S
S.DEVICE='cpu';S.RUN=Path(sys.argv[1]);S.PROFILE='smoke'
from mimo64_lab import dataset
'''
    entry = f"runpy.run_path({str(ROOT/'mimo64_lab/run_generate_dataset.py')!r},run_name='__main__')\n"
    pause = '''
original=dataset.write_json
def write(path,value):
    original(path,value)
    if path.parent.name=='samples' and path.name.endswith('.meta.json'):
        (S.RUN/'committed').write_text('ready')
        time.sleep(60)
dataset.write_json=write
'''
    proc = start(tmp_path, prefix + pause + entry)
    try:
        deadline = time.monotonic()+90
        while not (tmp_path/'committed').exists():
            assert proc.poll() is None, 'entry exited before capture'
            assert time.monotonic()<deadline, 'capture timeout'
            time.sleep(.05)
    finally: stop(proc)
    from wp_study.core import checksum
    preserved = {p: checksum(p) for p in tmp_path.rglob('*.npz')}
    assert preserved and locking.inspect_lock(tmp_path)['recoverable']
    strict = subprocess.run([sys.executable,'-c',prefix+entry,str(tmp_path)],cwd=ROOT,
                            capture_output=True,text=True,timeout=60)
    assert strict.returncode != 0 and 'No automatic removal' in strict.stderr
    resumed = subprocess.run([sys.executable,'-c',prefix+'S.RECOVER_DEAD_LOCAL_LOCK=True\n'+entry,str(tmp_path)],
                             cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert resumed.returncode == 0, resumed.stderr
    assert 'Recovered dead local owner' in resumed.stderr
    assert all(checksum(p)==sha for p,sha in preserved.items())
    assert len(json.loads((tmp_path/'manifest.json').read_text())['records']) == 3
    assert not (tmp_path/'.writer.lock').exists()


@pytest.mark.parametrize('module', ['run_wp_study_ide', 'run_generate_channels_ide',
    'run_generate_denoiserx_dataset_ide', 'run_channel_statistics_ide',
    'run_debug_denoiserx_ide', 'run_denoiserx_demo_ide'])
def test_launcher_scopes_opt_in(tmp_path, monkeypatch, module):
    import importlib
    require_local(tmp_path)
    dead_owner(tmp_path)
    launcher = importlib.import_module(module)
    monkeypatch.setattr(launcher, 'RECOVER_DEAD_LOCAL_LOCK', True)
    def work():
        with locking.lock(tmp_path):
            return 'acquired'
    monkeypatch.setattr(launcher, '_run', work)
    assert launcher.run() == 'acquired'
    assert locking._RECOVER_DEAD_LOCAL.get() is False


def test_wp_ide_init_recovers(tmp_path):
    require_local(tmp_path)
    dead_owner(tmp_path)
    code = f'''import run_wp_study_ide as ide
ide.STAGE='init';ide.DEVICE='cpu';ide.CONFIG_OVERRIDES={{}}
ide.CONFIG_FILE={str(ROOT/'configs/wp_study/smoke.json')!r}
ide.OUTPUT_DIRECTORY={str(tmp_path)!r}
ide.RECOVER_DEAD_LOCAL_LOCK=True
raise SystemExit(ide.run())'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'Recovered dead local owner' in result.stderr
    assert (tmp_path/'study.json').exists()
    assert not (tmp_path/'.writer.lock').exists()


def test_demo_restores_child_policies_on_error(monkeypatch):
    import run_denoiserx_demo_ide as demo
    import run_generate_channels_ide as channels
    import run_generate_denoiserx_dataset_ide as dataset
    import run_channel_statistics_ide as statistics
    launchers = (channels, dataset, statistics)
    for launcher in launchers:
        monkeypatch.setattr(launcher, 'RECOVER_DEAD_LOCAL_LOCK', False)
    monkeypatch.setattr(demo, 'RECOVER_DEAD_LOCAL_LOCK', True)
    def interrupted():
        assert all(m.RECOVER_DEAD_LOCAL_LOCK for m in launchers)
        raise KeyboardInterrupt()
    monkeypatch.setattr(demo, '_run', interrupted)
    with pytest.raises(KeyboardInterrupt): demo.run()
    assert all(not m.RECOVER_DEAD_LOCAL_LOCK for m in launchers)
    assert locking._RECOVER_DEAD_LOCAL.get() is False
