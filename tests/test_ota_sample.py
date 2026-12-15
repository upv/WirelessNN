"""Check the shipped measured example and fail-closed loading contracts."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from nr_ul_sim.ota_sample import load_ota_sample

DATA = Path(__file__).resolve().parents[1] / 'examples' / 'ota_8rx_two_ue'


def test_shipped_sample():
    sample = load_ota_sample(DATA)
    a = sample.arrays
    assert a['received'].shape == (8, 8, 13, 192)
    assert a['channel_oai'].shape == (8, 2, 2, 8, 13, 192)
    assert a['original_crc_ok'].all()
    assert np.all(np.sum(abs(a['received'])**2, axis=(2, 3)) > 0)
    for key in ('channel_ls', 'channel_oai'):
        assert np.all(np.sum(abs(a[key])**2, axis=(-2, -1)) > 0)
    assert not {'payload', 'rnti', 'imsi', 't_sec', 'frame', 'slot'} & a.keys()


def test_corruption_rejected(tmp_path):
    shutil.copy(DATA / 'manifest.json', tmp_path)
    raw = bytearray((DATA / 'sample.npz').read_bytes())
    raw[len(raw)//2] ^= 1
    (tmp_path / 'sample.npz').write_bytes(raw)
    with pytest.raises(ValueError, match='SHA-256'):
        load_ota_sample(tmp_path)


@pytest.mark.parametrize('bad', ['object', 'shape', 'nan', 'ports', 'crc', 'extra'])
def test_invalid_arrays_rejected_even_with_matching_hash(tmp_path, bad):
    a = load_ota_sample(DATA).arrays
    if bad == 'object':
        a['received'] = np.array([None], dtype=object)
    elif bad == 'shape':
        a['received'] = a['received'][:, :7]
    elif bad == 'nan':
        a['received'][0, 0, 0, 0] = np.nan
    elif bad == 'ports':
        a['dmrs_ports'][1] = a['dmrs_ports'][0]
    elif bad == 'crc':
        a['original_crc_ok'][0, 0] = False
    else:
        a['payload'] = np.zeros(1, np.uint8)
    p = tmp_path / 'sample.npz'
    np.savez_compressed(p, **a)
    meta = json.loads((DATA / 'manifest.json').read_text())
    meta['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    meta['bytes'] = p.stat().st_size
    (tmp_path / 'manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_ota_sample(tmp_path)
