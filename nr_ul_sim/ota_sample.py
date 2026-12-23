"""Load the sanitized eight-RX, two-UE OTA example without pickle.

The sample is a measured (over-the-air) uplink: two UEs with two layers each
(four DMRS ports, type 1, two CDM groups without data) received by an 8-antenna
gNB on a 16-PRB allocation of a 51-PRB cell. It is already in the frequency
domain on the allocated subcarriers (F = 16 · 12 = 192) and has 13 OFDM
symbols with DMRS on symbols 0, 5 and 10. It is used by
``notebooks/03_ota_8rx_two_ue.ipynb`` to look at real channels; there is no
ground truth and no payload, so no BER can be computed from it.

Array layout of one directory (``n`` = number of selected UE pairs):

* ``received``: complex64 [n, RX=8, T=13, F=192], the received grid;
* ``channel_ls`` / ``channel_oai``: complex64 [n, UE=2, L=2, RX=8, T=13, F=192],
  recorded estimates of the OAI (OpenAirInterface) gNB: the per-port LS
  estimates at the DMRS positions and OAI's interpolated channel. Neither is
  ground truth. The UE/layer axes come before RX, unlike the Sionna layout;
* ``dmrs_ports``: [[0, 1], [2, 3]], DMRS ports of UE 0 and UE 1;
* ``rb_start``: first PRB of the allocation inside the cell, per pair;
* ``original_crc_ok`` / ``modulation_order``: [n, UE], CRC of the original
  decoding (all pairs were selected with both CRCs passing) and bits per
  QAM symbol (2, 4, 6 or 8).

:func:`load_ota_sample` checks size, SHA-256, archive members, every shape and
dtype against the manifest, and the acquisition geometry, so that a corrupted
or different export fails loudly instead of being analysed silently.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


@dataclass(frozen=True)
class OTASample:
    """Recorded allocation snapshots and their public acquisition metadata."""

    arrays: dict[str, np.ndarray]
    metadata: dict


def load_ota_sample(directory: str | Path) -> OTASample:
    """Verify and load an exported ``wirelessnn-ota-8rx-v1`` directory.

    This is frequency-domain measured data, not a simulator Capture: it has
    four streams and no true channel or transmitted payload. The directory
    must contain manifest.json and sample.npz. No network access is performed.
    """
    directory = Path(directory)
    metadata = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if metadata.get('schema') != 'wirelessnn-ota-8rx-v1' or metadata.get('file') != 'sample.npz':
        raise ValueError('Unsupported OTA sample schema or filename')
    path = directory / 'sample.npz'
    if path.stat().st_size != metadata.get('bytes') or path.stat().st_size > 32 * 1024**2:
        raise ValueError('OTA sample size mismatch or size limit exceeded')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != metadata.get('sha256'):
        raise ValueError('OTA sample SHA-256 mismatch')
    n = metadata.get('pairs')
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 32:
        raise ValueError('Invalid pair count')
    # Expected (shape, dtype) of every archive member; see the module docstring.
    specs = {
        'pair_id': ((n,), 'int32'),
        'rb_start': ((n,), 'int32'),
        'symbol_indices': ((13,), 'int32'),
        'dmrs_symbol_indices': ((3,), 'int32'),
        'dmrs_ports': ((2, 2), 'int32'),
        'original_crc_ok': ((n, 2), 'bool'),
        'modulation_order': ((n, 2), 'int32'),
        'received': ((n, 8, 13, 192), 'complex64'),
        'channel_ls': ((n, 2, 2, 8, 13, 192), 'complex64'),
        'channel_oai': ((n, 2, 2, 8, 13, 192), 'complex64'),
    }
    # Inspect the zip directory before decompressing: exact member set and a
    # bound on the expanded size (guards against a zip bomb).
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != len(specs)
                or {e.filename for e in entries} != {k + '.npy' for k in specs}
                or sum(e.file_size for e in entries) > 64 * 1024**2):
            raise ValueError('Unexpected OTA archive members or expanded size')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in specs}
    for key, (shape, dtype) in specs.items():
        value = arrays[key]
        if value.shape != shape or value.dtype != np.dtype(dtype) or not np.isfinite(value).all():
            raise ValueError(f'Invalid OTA array: {key}')
        if metadata.get('arrays', {}).get(key) != {'shape': list(shape), 'dtype': str(value.dtype)}:
            raise ValueError(f'Array manifest mismatch: {key}')
    # Acquisition geometry and indexing that the notebooks rely on; the
    # allocation [rb_start, rb_start + 16) must lie inside the 51-PRB cell.
    required = {'rx_channels': 8, 'ues': 2, 'layers_per_ue': 2, 'allocated_prbs': 16,
                'domain': 'allocated_frequency_grid', 'dmrs_type': 1,
                'cdm_groups_without_data': 2, 'cell_prbs': 51}
    if any(metadata.get(key) != value for key, value in required.items()):
        raise ValueError('Inconsistent acquisition geometry')
    expected = {'pair_id': np.arange(n), 'symbol_indices': np.arange(13),
                'dmrs_symbol_indices': [0, 5, 10], 'dmrs_ports': [[0, 1], [2, 3]]}
    if any(not np.array_equal(arrays[key], value) for key, value in expected.items()):
        raise ValueError('Invalid pair, symbol, or port indexing')
    if (not arrays['original_crc_ok'].all()
            or not np.isin(arrays['modulation_order'], [2, 4, 6, 8]).all()
            or np.any(arrays['rb_start'] < 0) or np.any(arrays['rb_start'] + 16 > 51)):
        raise ValueError('Invalid allocation or selection metadata')
    return OTASample(arrays=arrays, metadata=metadata)
