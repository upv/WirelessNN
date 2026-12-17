"""Process-level exclusion and failure recovery in fresh temporary outputs."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import pytest
from wp_study import locking

ROOT=Path(__file__).resolve().parents[1]
pytestmark=pytest.mark.skipif(sys.platform!='linux',reason='Linux process identity')
WORKER='''
import sys,time
from pathlib import Path
from wp_study.locking import lock
root=Path(sys.argv[1])
with lock(root):
    (root/'ready').write_text('ready')
    time.sleep(60)
'''
LEGACY='''
import os,sys,time
from pathlib import Path
root=Path(sys.argv[1]);p=root/'.writer.lock'
fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
try:
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    (root/'ready').write_text('ready')
    time.sleep(60)
finally:p.unlink()
'''

def start(root,code=WORKER):
    return subprocess.Popen([sys.executable,'-c',code,str(root)],cwd=ROOT,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=dict(os.environ,PYTHONPATH=str(ROOT)))

def ready(proc,root):
    deadline=time.monotonic()+15
    while not (root/'ready').exists():
        if proc.poll() is not None or time.monotonic()>deadline:raise AssertionError('Worker not ready')
        time.sleep(.02)

def stop(proc):
    if proc.poll() is None:proc.kill()
    proc.wait(timeout=10)

@pytest.mark.parametrize('error',[None,RuntimeError,KeyboardInterrupt,SystemExit])
def test_exit_releases_and_restores_handlers(tmp_path,error):
    before={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        with locking.lock(tmp_path) as owner:
            assert owner['pid']==os.getpid() and owner['owner_id']
            assert locking.inspect_lock(tmp_path)['state']=='owner_alive'
            if error:raise error()
    except BaseException as exc:assert error is not None and isinstance(exc,error)
    assert not (tmp_path/'.writer.lock').exists()
    assert all(signal.getsignal(s)==h for s,h in before.items())
    with locking.lock(tmp_path):pass

@pytest.mark.parametrize('holder_code,contender_code',[(WORKER,WORKER),(LEGACY,WORKER),(WORKER,LEGACY)])
def test_parallel_and_migration(tmp_path,holder_code,contender_code):
    holder=start(tmp_path,holder_code)
    try:
        ready(holder,tmp_path);original=(tmp_path/'.writer.lock').read_bytes()
        for _ in range(4):
            contender=start(tmp_path,contender_code)
            assert contender.wait(timeout=10)!=0
            assert (tmp_path/'.writer.lock').read_bytes()==original
    finally:stop(holder)

@pytest.mark.parametrize('sig',[signal.SIGINT,signal.SIGTERM])
@pytest.mark.parametrize('during_write',[False,True])
def test_signal_cleanup(tmp_path,sig,during_write):
    code=WORKER
    if during_write:
        code='''
import os,sys,time
from pathlib import Path
from wp_study.locking import lock
root=Path(sys.argv[1]);original=os.write
def slow(fd,data):
    (root/'ready').write_text('ready')
    time.sleep(60)
    return original(fd,data)
os.write=slow
with lock(root):pass
'''
    proc=start(tmp_path,code)
    try:
        ready(proc,tmp_path);proc.send_signal(sig)
        assert proc.wait(timeout=10)!=0
        assert not (tmp_path/'.writer.lock').exists()
        with locking.lock(tmp_path):pass
    finally:stop(proc)

def dead_owner(root):
    proc=start(root)
    try:ready(proc,root)
    finally:stop(proc)
    return json.loads((root/'.writer.lock').read_text())

def test_sigkill_restart_and_explicit_recovery(tmp_path):
    owner=dead_owner(tmp_path)
    with pytest.raises(RuntimeError,match='Writer lock exists'):
        with locking.lock(tmp_path):pass
    result=locking.inspect_lock(tmp_path)
    if result['filesystem']['type'] not in locking.LOCAL_FILESYSTEMS:pytest.skip('Needs local filesystem')
    assert result['state']=='dead_local_process'
    with pytest.raises(RuntimeError,match='Owner changed'):locking.recover_local(tmp_path,'wrong')
    locking.recover_local(tmp_path,owner['owner_id'])
    with locking.lock(tmp_path):pass

@pytest.mark.parametrize('data',[b'',b'{"pid":',b'12345',b'{}',b'null'])
def test_partial_legacy_unknown(tmp_path,data):
    path=tmp_path/'.writer.lock';path.write_bytes(data)
    assert not locking.inspect_lock(tmp_path)['recoverable']
    with pytest.raises(RuntimeError):
        with locking.lock(tmp_path):pass
    assert path.read_bytes()==data

def test_foreign_shared_boot_namespace_and_pid_reuse(monkeypatch):
    owner=locking.owner_metadata();local={'type':'ext4'}
    assert locking._death_evidence(owner,local)==('owner_alive',False)
    assert not locking._death_evidence(owner,{'type':'nfs4'})[1]
    for key in ('hostname','machine_id_sha256','boot_id','pid_namespace'):
        assert not locking._death_evidence({**owner,key:'foreign'},local)[1]
    monkeypatch.setattr(locking,'_start_ticks',lambda pid:'different-start')
    assert locking._death_evidence(owner,local)==('pid_reused',True)
    monkeypatch.setattr(locking,'_start_ticks',lambda pid:(_ for _ in ()).throw(PermissionError()))
    assert not locking._death_evidence(owner,local)[1]

def test_live_recovery_and_stale_guard_refused(tmp_path):
    with locking.lock(tmp_path) as owner:
        with pytest.raises(RuntimeError,match='owner_alive'):locking.recover_local(tmp_path,owner['owner_id'])
        (tmp_path/'.writer.recovery').write_text('unknown')
        with pytest.raises(FileExistsError):locking.recover_local(tmp_path,owner['owner_id'])
        assert (tmp_path/'.writer.recovery').read_text()=='unknown'

def test_release_preserves_replacement(tmp_path):
    path=tmp_path/'.writer.lock'
    with pytest.warns(RuntimeWarning,match='changed externally'):
        with locking.lock(tmp_path):
            path.rename(tmp_path/'original');path.write_text('replacement')
    assert path.read_text()=='replacement'

def test_symlink_refused(tmp_path):
    target=tmp_path/'target';target.write_text('preserve')
    (tmp_path/'.writer.lock').symlink_to(target)
    assert not locking.inspect_lock(tmp_path)['recoverable']
    with pytest.raises(RuntimeError):
        with locking.lock(tmp_path):pass
    assert target.read_text()=='preserve'

def test_simultaneous_recovery_preserves_new_owner(tmp_path):
    owner=dead_owner(tmp_path)
    if not locking.inspect_lock(tmp_path)['recoverable']:pytest.skip('Needs local filesystem')
    (tmp_path/'ready').unlink()
    code='''
import sys,time
from pathlib import Path
from wp_study.locking import lock,recover_local
root=Path(sys.argv[1]);recover_local(root,OWNER)
with lock(root):
    (root/'ready').write_text('ready')
    time.sleep(60)
'''.replace('OWNER',repr(owner['owner_id']))
    first=start(tmp_path,code);second=start(tmp_path,code)
    try:
        deadline=time.monotonic()+15
        while not (tmp_path/'ready').exists() and time.monotonic()<deadline:time.sleep(.02)
        assert (tmp_path/'ready').exists()
        replacement=json.loads((tmp_path/'.writer.lock').read_text())
        assert replacement['owner_id']!=owner['owner_id']
        with pytest.raises((RuntimeError,FileExistsError)):locking.recover_local(tmp_path,owner['owner_id'])
        assert json.loads((tmp_path/'.writer.lock').read_text())['owner_id']==replacement['owner_id']
    finally:stop(first);stop(second)

@pytest.mark.parametrize('entry',['script','module','ide'])
def test_all_entry_points_init(tmp_path,entry):
    cfg=ROOT/'configs/wp_study/smoke.json';args=['init','--out',str(tmp_path),'--config',str(cfg)]
    if entry=='script':command=[sys.executable,str(ROOT/'run_wp_study.py'),*args]
    elif entry=='module':command=[sys.executable,'-m','wp_study',*args]
    else:
        code=f'''import run_wp_study_ide as ide
ide.STAGE='init';ide.DEVICE='cpu';ide.CONFIG_OVERRIDES={{}}
ide.CONFIG_FILE={str(cfg)!r};ide.OUTPUT_DIRECTORY={str(tmp_path)!r}
raise SystemExit(ide.run())'''
        command=[sys.executable,'-c',code]
    subprocess.run(command,cwd='/tmp',env=dict(os.environ,PYTHONPATH=str(ROOT)),check=True,
                   stdout=subprocess.DEVNULL,timeout=30)
    assert (tmp_path/'study.json').exists() and not (tmp_path/'.writer.lock').exists()

@pytest.mark.parametrize('sig',[signal.SIGINT,signal.SIGTERM,signal.SIGKILL])
def test_ide_entry_stop_and_real_restart(tmp_path,sig):
    """Signal-based IDE-stop simulation, not an actual IDE UI test."""
    code=f'''import sys
import run_wp_study_ide as ide
ide.STAGE='all';ide.DEVICE='cpu';ide.CONFIG_OVERRIDES={{}}
ide.CONFIG_FILE={str(ROOT/'configs/wp_study/smoke.json')!r}
ide.OUTPUT_DIRECTORY=sys.argv[1]
raise SystemExit(ide.run())'''
    proc=start(tmp_path,code)
    try:
        deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            try:
                owner=json.loads((tmp_path/'.writer.lock').read_text())
                probes=list((tmp_path/'probes').glob('*.json'))
                if owner.get('owner_id') and probes:
                    preserved=json.loads(probes[0].read_text())
                    preserved_path=probes[0]
                    break
            except (FileNotFoundError,ValueError):pass
            if proc.poll() is not None:raise AssertionError('IDE run exited before interruption')
            time.sleep(.005)
        else:raise AssertionError('IDE marker not observed')
        proc.send_signal(sig);assert proc.wait(timeout=30)!=0
    finally:stop(proc)
    if sig==signal.SIGKILL:
        assert (tmp_path/'.writer.lock').exists()
        rejected=start(tmp_path,code)
        assert rejected.wait(timeout=30)!=0
        if not locking.inspect_lock(tmp_path)['recoverable']:pytest.skip('Needs local filesystem')
        locking.recover_local(tmp_path,owner['owner_id'])
    else:assert not (tmp_path/'.writer.lock').exists()
    resumed=start(tmp_path,code)
    try:assert resumed.wait(timeout=90)==0
    finally:stop(resumed)
    assert (tmp_path/'report.html').exists()
    assert len(list((tmp_path/'results').glob('*.json')))==2
    resumed_points=json.loads(preserved_path.read_text())['points']
    assert all(resumed_points[k]==v for k,v in preserved['points'].items())
    assert not (tmp_path/'.writer.lock').exists()


def test_kill_before_metadata_is_not_recovered(tmp_path):
    code='''import sys,time
from pathlib import Path
import wp_study.locking as locking
root=Path(sys.argv[1])
def interrupted_metadata():
    (root/'ready').write_text('ready')
    time.sleep(60)
locking.owner_metadata=interrupted_metadata
with locking.lock(root):pass
'''
    proc=start(tmp_path,code)
    try:ready(proc,tmp_path)
    finally:stop(proc)
    assert (tmp_path/'.writer.lock').read_bytes()==b''
    assert not locking.inspect_lock(tmp_path)['recoverable']


def test_metadata_failure_cleanup(tmp_path,monkeypatch):
    def fail():raise OSError('injected metadata failure')
    monkeypatch.setattr(locking,'owner_metadata',fail)
    with pytest.raises(OSError,match='injected'):
        with locking.lock(tmp_path):pass
    assert not (tmp_path/'.writer.lock').exists()


def test_corrupt_start_identity_is_not_pid_reuse():
    owner=locking.owner_metadata()
    assert not locking._death_evidence({**owner,'process_start_ticks':'invalid'},{'type':'ext4'})[1]


def test_merge_holds_source_marker(tmp_path,monkeypatch):
    import wp_study.__main__ as cli
    from wp_study.core import DEFAULT
    source=tmp_path/'source';target=tmp_path/'target'
    source.mkdir();target.mkdir();cli.initialize(source,DEFAULT)
    original=cli.read_json
    def read(path):
        assert (source/'.writer.lock').exists()
        with pytest.raises(FileExistsError):
            os.open(source/'.writer.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        return original(path)
    monkeypatch.setattr(cli,'read_json',read)
    with locking.lock(target):cli.merge(target,[source],DEFAULT)
    assert not (source/'.writer.lock').exists()

@pytest.mark.parametrize('sig,error',[(signal.SIGINT,KeyboardInterrupt),(signal.SIGTERM,SystemExit)])
def test_pending_handler_between_create_and_fd_assignment(tmp_path,monkeypatch,sig,error):
    original=os.open
    def interrupted_open(*args,**kwargs):
        fd=original(*args,**kwargs)
        if args[1] & os.O_CREAT:
            locking._interrupted(sig,None)
        return fd
    monkeypatch.setattr(os,'open',interrupted_open)
    with pytest.raises(error):
        with locking.lock(tmp_path):pass
    assert not (tmp_path/'.writer.lock').exists()

def test_simultaneous_first_acquisition(tmp_path):
    workers=[start(tmp_path) for _ in range(8)]
    try:
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            alive=[p for p in workers if p.poll() is None]
            if (tmp_path/'ready').exists() and len(alive)==1:break
            time.sleep(.02)
        assert len(alive)==1
        assert json.loads((tmp_path/'.writer.lock').read_text())['pid']==alive[0].pid
        assert all(p.returncode!=0 for p in workers if p is not alive[0])
    finally:
        for p in workers:stop(p)

def test_merge_refuses_busy_source_without_changing_owner(tmp_path):
    import wp_study.__main__ as cli
    from wp_study.core import DEFAULT
    source=tmp_path/'source';target=tmp_path/'target'
    source.mkdir();target.mkdir();cli.initialize(source,DEFAULT)
    with locking.lock(source),locking.lock(target):
        saved=(source/'.writer.lock').read_bytes()
        with pytest.raises(RuntimeError,match='Writer lock exists'):
            cli.merge(target,[source],DEFAULT)
        assert (source/'.writer.lock').read_bytes()==saved
