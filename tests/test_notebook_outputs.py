"""
Tests for notebooks/check_outputs.py, which executes the notebooks in CI and compares what they print
with the outputs stored in git
"""

import copy
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / 'notebooks' / 'check_outputs.py'
spec = importlib.util.spec_from_file_location('check_outputs', SCRIPT)
check_outputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_outputs)

NOTEBOOKS = sorted(
    path for folder in ('notebooks', 'fortran') for path in (ROOT / folder).rglob('*.ipynb')
    if '.ipynb_checkpoints' not in path.parts and 'output' not in path.parts
)


@pytest.mark.parametrize('stored, now, same', [
    ('T = 1.24 K', 'T = 1.24 K', True),
    ('T = 1.24 K', 'T = 1.25 K', False),
    ('z = 3.50612 nm', 'z = 3.50613 nm', True),
    ('z = 3.50612 nm', 'z = 3.51612 nm', False),
    ('g = -2.00 kHz', 'g = 2.00 kHz', False),
    ('3 of 10 modes grow', '4 of 10 modes grow', False),
    ('stable: True', 'stable: False', False),
    ('x [ 1.00 -0.00]', 'x [1.00  0.00]', True),
    ('g12/g21 = -1.0000+0.0000j', 'g12/g21 = -1.0000-0.0000j', True),
    ('g12/g21 = 1.2e-03+0.5000j', 'g12/g21 = 1.2e-03-0.5000j', False),
    ('modes 3-4 of 6 grow', 'modes 3-5 of 6 grow', False),
    # round-off is told from small numbers in SI units by the words of the line
    ('largest relative difference 4.5e-15', 'largest relative difference 0.0e+00', True),
    ('largest relative difference 4.5e-15', 'largest relative difference 4.5e-08', False),
    ('max |S/S_LAM - 1| = 5.6e-14', 'max |S/S_LAM - 1| = 5.8e-14', True),
    ('F = 4.5e-15 N', 'F = 4.6e-15 N', False),
])
def test_same_line(stored, now, same):
    assert check_outputs.same_line(stored, now) is same
    assert check_outputs.same_line(now, stored) is same


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda path: path.stem)
def test_a_changed_number_is_found_in_every_line_that_is_compared(path):
    notebook = json.loads(path.read_text(encoding='utf-8'))
    assert check_outputs.compare(notebook, notebook) == []

    changed = copy.deepcopy(notebook)
    lines = 0
    for cell in changed['cells']:
        tags = cell['metadata'].get('tags', [])
        assert all(re.fullmatch(r'varies|[ra]tol=[\d.e-]+', tag) for tag in tags), 'a tag that check_outputs.py does not know'
        if cell['cell_type'] != 'code' or 'varies' in tags:
            continue
        rtol, atol = check_outputs.tolerance(tags, 'rtol', 1e-3), check_outputs.tolerance(tags, 'atol', 0)
        factor = 1 + 2 * rtol
        texts = check_outputs.printed_lines(cell)
        with_number = [line for line in texts if any(
            abs(float(number.replace(',', ''))) > max(1e-9, atol / rtol) for number in check_outputs.NUMBER.findall(line))]
        lines += len(with_number)
        cell['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': '\n'.join(
            check_outputs.NUMBER.sub(lambda m: f'{factor * float(m[0].replace(",", "")):.12g}', line)
            if line in with_number else line for line in texts
        )}] + [output for output in cell['outputs'] if 'image/png' in output.get('data', {}) or 'image/gif' in output.get('data', {})]
    assert len(check_outputs.compare(notebook, changed)) == lines


####################################################################################################
# With a kernel
# --------------------------------------------------------------------------------------------------
CELLS = [
    'import warnings\nfrom levisim.core.warnings import LevisimWarning',
    'print("Ω/2π = 156.3 kHz")',
    'import time; start = time.time(); print(f"run time {time.time() - start} s")',
    'warnings.warn("the gas is too dense", LevisimWarning)',
]


def write_notebook(path, sources):
    cell = dict(cell_type='code', execution_count=None, metadata={}, outputs=[])
    notebook = dict(cells=[dict(cell, id=str(index), source=source) for index, source in enumerate(sources)],
                    metadata={}, nbformat=4, nbformat_minor=5)
    path.write_text(json.dumps(notebook), encoding='utf-8')


def run_script(*arguments):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)], capture_output=True, text=True,
                          cwd=ROOT, timeout=300)


def test_script_finds_what_has_changed_since_the_outputs_were_stored(tmp_path):
    pytest.importorskip('nbclient')
    pytest.importorskip('ipykernel')
    path = tmp_path / 'notebook.ipynb'
    write_notebook(path, CELLS)

    assert run_script('--store', path).returncode == 0
    stored = path.read_text(encoding='utf-8')
    assert '156.3 kHz' in stored and '<cell 3>:1: LevisimWarning: the gas is too dense' in stored
    assert '"execution_count": 1' not in stored and 'ipykernel' not in stored

    run = run_script(path)
    assert run.returncode == 0 and 'PASS' in run.stdout, run.stdout + run.stderr

    path.write_text(stored.replace('Ω/2π = 156.3 kHz\\n"', 'Ω/2π = 165.3 kHz\\n"').replace('is too dense\\n"', 'is thin\\n"'), encoding='utf-8')
    run = run_script(path)
    assert run.returncode == 1 and 'does not print what is stored' in run.stdout
    assert 'stored: Ω/2π = 165.3 kHz\n    now:    Ω/2π = 156.3 kHz' in run.stdout
    assert 'stored: LevisimWarning: the gas is thin\n    now:    LevisimWarning: the gas is too dense' in run.stdout


def test_script_reports_a_cell_that_fails(tmp_path):
    pytest.importorskip('nbclient')
    pytest.importorskip('ipykernel')
    path = tmp_path / 'notebook.ipynb'
    write_notebook(path, ['assert 1 + 1 == 3, "wrong sum"'])
    run = run_script(path)
    assert run.returncode == 1 and 'a cell failed' in run.stdout and 'wrong sum' in run.stdout
