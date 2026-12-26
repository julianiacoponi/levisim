"""
The README and getting-started quickstart runs, on a linearly stable system, without a LevisimWarning

The quickstart's 2×2 physical system is unstable for a tweezer phase difference |φ2 - φ1| of
about 54-126° (modulo 180°), which includes the second built-in tweezer's 90°, so the quickstart
sets φ2 = 30°.
"""
import re
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from levisim.core.units import Hz, degrees
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs

matplotlib.use('Agg')

REPO_ROOT = Path(__file__).resolve().parent.parent


def quickstart_code(path):
    target = REPO_ROOT / path
    if not target.is_file():
        pytest.skip(f'{path} not present (e.g. sdist/wheel run)')
    text = target.read_text(encoding='utf-8')
    section = text[text.index('## Quickstart'):]
    return re.search(r'```python\n(.*?)```', section, flags=re.DOTALL).group(1)


def max_growth_rate(φ1, φ2):
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=2,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        φn_dict={1: φ1, 2: φ2}, ω_range=np.array([0.0, 1.0]),
    )
    return np.linalg.eigvals(mtrap.drift_matrix).real.max()


@pytest.mark.parametrize('path', ['README.md', 'docs/getting_started.md'])
def test_quickstart_runs_on_a_stable_system_without_warnings(path, tmp_path, monkeypatch, levisim_warnings):
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(compile(quickstart_code(path), path, 'exec'), namespace)
    assert not levisim_warnings
    assert np.linalg.eigvals(namespace['mtrap'].drift_matrix).real.max() < 0
    assert np.all(np.isfinite(namespace['S_hh'])) and namespace['S_hh'].min() > 1
    assert (tmp_path / 'quickstart_homodyne.png').exists()


@pytest.mark.parametrize('φ1, φ2, stable', [
    (0, 0, True), (0, 30, True), (0, 50, True), (0, 60, False), (0, 90, False),
    (20, 110, False), (0, 120, False), (0, 130, True), (0, 270, False),
])
def test_stability_depends_on_the_phase_difference(φ1, φ2, stable):
    assert (max_growth_rate(φ1*degrees, φ2*degrees) < 0) == stable


def test_builtin_phases_issue_the_instability_warning(levisim_warnings):
    MultiTrap(num_traps=2, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs)
    assert any('positive real part' in message for message in levisim_warnings)


@pytest.mark.skipif(not (REPO_ROOT / 'README.md').is_file(), reason='README.md not present (e.g. sdist/wheel run)')
def test_readme_phonon_occupancy_snippet_gives_the_quoted_numbers(tmp_path, monkeypatch):
    """The README quickstart computes the quoted steady-state phonon occupancies"""
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(compile(quickstart_code('README.md'), 'README.md', 'exec'), namespace)
    assert namespace['labels'] == ['x1', 'y1', 'x2', 'y2']
    assert np.allclose(namespace['n'], [139, 161, 76, 486], atol=0.5)


@pytest.mark.skipif(not (REPO_ROOT / 'docs').is_dir(), reason='docs/ not present (e.g. sdist/wheel run)')
def test_cavity_spectra_guide_snippets_run(tmp_path, monkeypatch):
    """
    The code blocks of docs/guide/cavity_spectra.md run in order, for a stable system whose narrowest
    line has the quoted width and is resolved by the frequency grid
    """
    monkeypatch.chdir(tmp_path)
    text = (REPO_ROOT / 'docs' / 'guide' / 'cavity_spectra.md').read_text(encoding='utf-8')
    namespace = {}
    for block in re.findall(r'```python\n(.*?)```', text, flags=re.DOTALL):
        exec(compile(block, 'cavity_spectra.md', 'exec'), namespace)
    mtrap = namespace['mtrap']
    assert mtrap.is_stable
    width = -2 * mtrap.max_growth_rate
    assert width / Hz == pytest.approx(86.0, abs=0.1)
    assert np.diff(mtrap.ω_range).max() < width / 5


@pytest.mark.skipif(not (REPO_ROOT / 'docs').is_dir(), reason='docs/ not present (e.g. sdist/wheel run)')
def test_docs_cross_references_resolve():
    """Every {class}/{func}/{meth}/{mod}/{attr} role in docs/ names an importable object (Sphinx does
    not warn about a dead one, because nitpicky is off)"""
    import importlib
    role = re.compile(r'\{(?:py:)?(?:class|func|meth|mod|attr|obj|data|exc)\}`([^`]+)`')
    targets = set()
    for page in (REPO_ROOT / 'docs').rglob('*.md'):
        if '_build' in page.parts or '_autosummary' in page.parts or '_notebooks' in page.parts:
            continue
        for match in role.findall(page.read_text(encoding='utf-8')):
            target = match.split('<')[-1].rstrip('>').lstrip('~').strip()
            if target.startswith('levisim'):
                targets.add((page.relative_to(REPO_ROOT), target))
    assert targets
    dead = []
    for page, target in sorted(targets):
        parts = target.split('.')
        for split in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module('.'.join(parts[:split]))
            except ImportError:
                continue
            try:
                for name in parts[split:]:
                    obj = getattr(obj, name)
            except AttributeError:
                dead.append(f'{page}: {target}')
            break
        else:
            dead.append(f'{page}: {target}')
    assert not dead, '\n'.join(dead)
