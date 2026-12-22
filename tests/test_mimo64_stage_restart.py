"""Real training/evaluation entry restart after injected SIGKILL, using scratch data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil

import pytest
from wp_study.core import checksum
from wp_study import locking

ROOT = Path(__file__).resolve().parents[1]
PREFIX = f'''
import sys,runpy,time
from pathlib import Path
sys.path.insert(0,{str(ROOT)!r})
from mimo64_lab import settings as S
from mimo64_lab import training
S.DEVICE='cpu';S.RUN=Path(sys.argv[1]);S.PROFILE='smoke'
S.MODEL_WIDTH=8;S.EPOCHS=1;S.SHOW_PLOTS=False
'''


def command(root, body):
    return [sys.executable, '-c', PREFIX+body, str(root)]


def entry(name):
    return f"runpy.run_path({str(ROOT/'mimo64_lab')!r}+'/'+{name!r},run_name='__main__')\n"


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp('mimo-stage-template')
    if locking.filesystem(root)['type'] not in locking.LOCAL_FILESYSTEMS:
        pytest.skip('Requires verified local filesystem')
    result = subprocess.run(command(root, entry('run_generate_dataset.py')+entry('run_train.py')),
                            cwd='/tmp', capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return root


@pytest.mark.parametrize('stage', ['train', 'evaluate_bler', 'plot_display'])
def test_stage_stop_restart_preserves_data_and_checkpoints(tmp_path, prepared, stage):
    root = tmp_path/'run'
    shutil.copytree(prepared, root)
    paths = list(root.rglob('*.npz')) + list(root.rglob('*.pt'))
    preserved = {path: checksum(path) for path in paths}
    if stage == 'train':
        hook = '''
original=training.losses
def pause(*args,**kwargs):
    result=original(*args,**kwargs)
    (S.RUN/'paused').write_text('training loss computed')
    time.sleep(60)
    return result
training.losses=pause
'''
    elif stage == 'evaluate_bler':
        hook = '''
from nr_ul_sim.receivers import PuschRx
original=PuschRx.decode
def pause(*args,**kwargs):
    result=original(*args,**kwargs)
    (S.RUN/'paused').write_text('transport block decoded')
    time.sleep(60)
    return result
PuschRx.decode=pause
'''
    else:
        hook = '''
from mimo64_lab import plots
original=plots.show_results
def pause(*args,**kwargs):
    result=original(*args,**kwargs)
    assert not (S.RUN/'.writer.lock').exists()
    (S.RUN/'paused').write_text('plot presentation reached without writer lock')
    time.sleep(60)
    return result
plots.show_results=pause
'''
    call = entry('run_train.py' if stage == 'train' else 'run_evaluate_bler.py')
    with (tmp_path/'interrupted.log').open('w') as log:
        proc = subprocess.Popen(command(root, hook+call), cwd='/tmp', stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+90
            while not (root/'paused').exists():
                assert proc.poll() is None, (tmp_path/'interrupted.log').read_text()
                assert time.monotonic()<deadline, 'Stage did not reach stop point'
                time.sleep(.02)
        finally:
            if proc.poll() is None: proc.kill()
            proc.wait(timeout=10)
    if stage != 'plot_display':
        assert locking.inspect_lock(root)['recoverable']
    else:
        assert not (root/'.writer.lock').exists()
    strict = subprocess.run(command(root,call),cwd='/tmp',capture_output=True,text=True,timeout=60)
    if stage == 'plot_display':
        assert strict.returncode == 0, strict.stderr
    else:
        assert strict.returncode != 0 and 'No automatic removal' in strict.stderr
        resumed = subprocess.run(command(root, 'S.RECOVER_DEAD_LOCAL_LOCK=True\n'+call),
                                 cwd='/tmp',capture_output=True,text=True,timeout=120)
        assert resumed.returncode == 0, resumed.stderr
        assert 'Recovered dead local owner' in resumed.stderr
    assert not (root/'.writer.lock').exists()
    assert all(checksum(path)==sha for path,sha in preserved.items())
    if stage != 'train':
        output = next((root/'evaluation').glob('*/REPORT.md')).parent
        assert (output/'plots.html').exists()
        assert len(list(output.glob('*.png'))) == 2
    else:
        pointer = json.loads((root/'latest_training.json').read_text())
        assert (root/pointer['directory']/'best.pt').exists()
