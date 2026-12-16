"""
Packaging: version consistency, PEP 561 py.typed marker, wheel package-data (including web static
assets), and cached on-the-fly power-series generation (no shipped binary pickles).
"""
from pathlib import Path

import pytest

import levisim
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import OFF_NODE_toy_params_pairs

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_pyproject():
    try:
        import tomllib  # Python 3.11+
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip('tomli')
    with open(REPO_ROOT / 'pyproject.toml', 'rb') as file:
        return tomllib.load(file)


def test_version_matches_pyproject():
    declared = read_pyproject()['project']['version']
    assert levisim.__version__ == declared


def test_package_data_includes_py_typed_and_web_static_and_no_pickles():
    package_data = read_pyproject()['tool']['setuptools']['package-data']
    assert 'py.typed' in package_data['levisim']
    assert (REPO_ROOT / 'levisim' / 'py.typed').is_file()
    assert 'levisim.web' in package_data and any('static/' in p for p in package_data['levisim.web'])
    assert 'levisim.multiphysics' not in package_data
    assert not (REPO_ROOT / 'levisim' / 'multiphysics' / 'power_series_data').exists()


def test_elk_removed_from_pyproject():
    project = read_pyproject()['project']
    assert 'elk' not in project.get('optional-dependencies', {})
    assert 'levisim-logs' not in project.get('scripts', {})
    assert 'levisim-web' in project.get('scripts', {})


def test_multitrap_load_in_power_series_generates_in_memory():
    mtrap = MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        toy_params=OFF_NODE_toy_params_pairs,
        load_in_power_series=True,
    )
    assert len(mtrap.deranged_determinant_by_order) > 0
    assert len(mtrap.deranged_determinant_by_order[4]) == 24


def test_citation_and_changelog_agree_with_the_version():
    """The release workflow refuses to upload unless these agree, so check them on every push"""
    import re
    version = read_pyproject()['project']['version']
    citation = (REPO_ROOT / 'CITATION.cff').read_text()
    assert f'\nversion: {version}\n' in citation
    assert re.search(r'^date-released: \d{4}-\d{2}-\d{2}$', citation, re.M)
    changelog = (REPO_ROOT / 'CHANGELOG.md').read_text()
    assert re.search(rf'^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$', changelog, re.M)
