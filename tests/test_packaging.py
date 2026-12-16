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
    pyproject = REPO_ROOT / 'pyproject.toml'
    if not pyproject.is_file():
        pytest.skip('pyproject.toml not present (e.g. installed wheel run)')
    try:
        import tomllib  # Python 3.11+
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip('tomli')
    with open(pyproject, 'rb') as file:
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
    citation_path = REPO_ROOT / 'CITATION.cff'
    changelog_path = REPO_ROOT / 'CHANGELOG.md'
    if not citation_path.is_file() or not changelog_path.is_file():
        pytest.skip('CITATION.cff or CHANGELOG.md not present (e.g. sdist/wheel run)')
    version = read_pyproject()['project']['version']
    citation = citation_path.read_text()
    assert f'\nversion: {version}\n' in citation
    released = re.search(r'^date-released: (\d{4}-\d{2}-\d{2})$', citation, re.M)
    assert released
    # the preferred citation (what GitHub's 'Cite this repository' shows) names the same release
    preferred = citation.split('\npreferred-citation:\n', 1)[1]
    assert f'\n  version: {version}\n' in preferred
    assert f'\n  date-released: {released.group(1)}\n' in preferred
    changelog = changelog_path.read_text()
    assert re.search(rf'^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$', changelog, re.M)


def test_shipped_optical_data_tables_and_web_assets_exist():
    """Optical refractive-index CSVs and web lab static files ship inside the installed package."""
    pkg_dir = Path(levisim.__file__).resolve().parent
    optical_dir = pkg_dir / 'physics' / 'optical_data'
    assert optical_dir.is_dir()
    csvs = list(optical_dir.glob('*.csv'))
    assert len(csvs) >= 3, f'Expected optical_data/*.csv tables, found {csvs}'
    web_static = pkg_dir / 'web' / 'static'
    assert (web_static / 'index.html').is_file()
    for lab in ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer'):
        assert (web_static / lab / 'index.html').is_file()


def test_web_cli_help_runs():
    """`levisim-web --help` exits cleanly without starting a server."""
    from levisim.web.server import main as web_main
    with pytest.raises(SystemExit) as exc:
        web_main(['--help'])
    assert exc.value.code == 0
