"""Run the shipped teaching notebooks with a real kernel when [lab] is installed."""
from pathlib import Path

import pytest

nbformat = pytest.importorskip('nbformat')
nbclient = pytest.importorskip('nbclient')
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name', ['01_dmrs_simulation.ipynb', '02_dmrs_iq_recording.ipynb',
                                  '03_ota_8rx_two_ue.ipynb'])
def test_notebook_runs_from_clean_kernel(name, tmp_path):
    nb = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count is None and cell.outputs == []
    nbclient.NotebookClient(nb, timeout=180, kernel_name='python3',
                            resources={'metadata': {'path': str(ROOT)}}).execute()
    for cell in nb.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count is not None
            assert all(o.output_type != 'error' for o in cell.outputs)
    nbformat.write(nb, tmp_path / name)
