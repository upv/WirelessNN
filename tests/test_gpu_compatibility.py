"""Reject invalid cross-device comparisons and preserve JSON portability."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'v100_check', Path(__file__).resolve().parents[1] / 'tools/compatibility/run_v100_check.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def reference():
    return {'fixture_sha256': 'fixture', 'metrics': [
        dict(case='one', estimator='ls_lin', bit_errors=1, num_bits=10,
             block_errors=1, num_blocks=2, nmse_db=-10.)]}


def test_numpy_comparison_is_json_serializable():
    ref = reference()
    actual = copy.deepcopy(ref)
    actual['metrics'][0]['nmse_db'] = np.float64(-10. + 1e-9)
    result = check.compare(ref, actual)
    assert result['review_required'] is False
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('kind', ['hash', 'missing', 'duplicate', 'nan', 'validity'])
def test_invalid_comparison_is_rejected(kind):
    ref = reference()
    actual = copy.deepcopy(ref)
    if kind == 'hash': actual['fixture_sha256'] = 'different'
    if kind == 'missing': actual['metrics'] = []
    if kind == 'duplicate': actual['metrics'] *= 2
    if kind == 'nan': actual['metrics'][0]['nmse_db'] = float('nan')
    if kind == 'validity': actual['metrics'][0]['nmse_db'] = None
    with pytest.raises(ValueError):
        check.compare(ref, actual)


@pytest.mark.parametrize('field,value', [('bit_errors', 2), ('nmse_db', -9.)])
def test_numerical_differences_require_review(field, value):
    ref = reference()
    actual = copy.deepcopy(ref)
    actual['metrics'][0][field] = value
    assert check.compare(ref, actual)['review_required'] is True


def test_empty_or_duplicate_reference_is_rejected():
    ref = reference()
    actual = copy.deepcopy(ref)
    ref['metrics'] *= 2
    with pytest.raises(ValueError):
        check.compare(ref, actual)
    ref['metrics'] = []
    with pytest.raises(ValueError):
        check.compare(ref, ref)
