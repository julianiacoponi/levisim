"""
Packaging: version consistency, PEP 561 py.typed marker, wheel package-data (including web static
assets), and cached on-the-fly power-series generation (no shipped binary pickles).
"""
import json
import re
from pathlib import Path

import pytest

import levisim
from levisim import examples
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
    # what a clone that was never installed reports, and with it the documentation site
    assert f"__version__ = '{declared}'\n" in (REPO_ROOT / 'levisim' / '__init__.py').read_text(encoding='utf-8')


def test_one_package_has_everything():
    """`pip install levisim` brings the web labs and the examples: no second package, no extra, no power-series pickles"""
    pyproject = read_pyproject()
    package_data = pyproject['tool']['setuptools']['package-data']
    assert 'py.typed' in package_data['levisim']
    assert (REPO_ROOT / 'levisim' / 'py.typed').is_file()
    assert any('static/' in glob for glob in package_data['levisim.web'])
    assert 'exclude' not in pyproject['tool']['setuptools']['packages']['find']
    assert not (REPO_ROOT / 'levisim' / 'web' / 'pyproject.toml').exists()
    assert 'labs' not in pyproject['project']['optional-dependencies']
    assert pyproject['project']['scripts'] == {'levisim-labs': 'levisim.web.server:main', 'levisim-examples': 'levisim.examples:main'}
    assert 'levisim.multiphysics' not in package_data
    assert not (REPO_ROOT / 'levisim' / 'multiphysics' / 'power_series_data').exists()


def test_elk_removed_from_pyproject():
    project = read_pyproject()['project']
    assert 'elk' not in project.get('optional-dependencies', {})
    assert 'levisim-logs' not in project.get('scripts', {})


def read_page(path):
    page = REPO_ROOT / path
    if not page.is_file():
        pytest.skip(f'{path} not present (a run against an installed wheel)')
    return page.read_text(encoding='utf-8')


@pytest.mark.parametrize('path', ['README.md', 'PYPI_README.md', 'docs/getting_started.md'])
def test_every_page_starts_with_the_same_install_lines(path):
    """The first listings of a page install levisim, start its web labs, copy its examples and add Numba. They have no
    comments, because zsh, the shell of macOS, takes a pasted # for an argument of pip"""
    installation = read_page(path).split('\n## Quickstart\n')[0]
    assert re.findall(r'```sh\n(.*?)```', installation, re.S)[:4] == [
        'pip install levisim\n', 'levisim-labs\n', 'levisim-examples\n', 'pip install "levisim[fast]"\n']


@pytest.mark.parametrize('path', ['README.md', 'docs/getting_started.md'])
def test_every_extra_is_in_the_tables(path):
    listed = re.findall(r'^\| `([a-z]+)` \|', read_page(path), re.M)
    assert sorted(listed) == sorted(read_pyproject()['project']['optional-dependencies'])


def test_numga_is_only_asked_for_where_it_installs():
    """numga needs Python 3.11. Without a marker, pip on 3.10 goes back to levisim 0.1.1, which has no extra `ga`"""
    extras = read_pyproject()['project']['optional-dependencies']
    assert all(needed == "numga; python_version >= '3.11'" for extra in extras.values() for needed in extra if 'numga' in needed)


def test_the_command_of_the_web_labs_has_one_name():
    """`levisim-labs`: it was `levisim-web` before 1.0.0, which only the changelog says"""
    read_page('levisim/web/server.py')
    patterns = ['*.md', '*.toml', '*.json', 'docs/**/*.md', 'docs/**/*.py', 'levisim/web/*.py', 'levisim/web/*.md', 'levisim/web/static/**/*.js',
                'levisim/web/static/**/*.html', '.github/workflows/*.yml']
    files = {path for pattern in patterns for path in REPO_ROOT.glob(pattern) if '_build' not in path.parts}
    files.remove(REPO_ROOT / 'CHANGELOG.md')
    assert not [str(path) for path in files if re.search(r'levisim-web|python -m levisim\.web', path.read_text(encoding='utf-8'))]


def test_continuous_integration_tests_the_declared_versions():
    """tests.yml runs every Python version of the classifiers, and its `minimum` job installs the declared floors"""
    workflow = REPO_ROOT / '.github' / 'workflows' / 'tests.yml'
    if not workflow.is_file():
        pytest.skip('.github/workflows/tests.yml not present (e.g. an sdist)')
    text = workflow.read_text(encoding='utf-8')
    project = read_pyproject()['project']

    tested = re.search(r"python-version: \[(.*?)\]\n +dependencies: \['latest'\]", text)[1].replace("'", '').split(', ')
    classified = [c.rsplit(' ', 1)[1] for c in project['classifiers'] if re.fullmatch(r'Programming Language :: Python :: 3\.\d+', c)]
    assert tested == classified and project['requires-python'] == f'>={tested[0]}'

    extras = project['optional-dependencies']
    floors = dict(re.findall(r'([a-z-]+)>=([\d.]+)', ' '.join(project['dependencies'] + extras['fast'] + extras['notebooks'])))
    minimum = text[text.index('= "minimum" ]; then'):]
    installed = dict(re.findall(r'"([a-z-]+)==([\d.]+?)(?:\.\*)?"', minimum[:minimum.index('fi\n')]))
    assert installed.keys() == floors.keys() and {'numpy', 'scipy', 'numba'} <= floors.keys()
    for name, floor in floors.items():
        assert f'{installed[name]}.'.startswith(f'{floor}.'), f'{name}: {installed[name]} is tested, >={floor} declared'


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
    assert f'\n## [{version}] - {released.group(1)}\n' in changelog          # (the same day in both files)


def test_shipped_optical_data_tables_exist():
    """Optical refractive-index CSVs ship inside the installed package."""
    pkg_dir = Path(levisim.__file__).resolve().parent
    optical_dir = pkg_dir / 'physics' / 'optical_data'
    assert optical_dir.is_dir()
    csvs = list(optical_dir.glob('*.csv'))
    assert len(csvs) >= 3, f'Expected optical_data/*.csv tables, found {csvs}'


def test_web_lab_assets_exist():
    """The web lab pages sit beside the server, in a clone and in an installed levisim."""
    web_static = Path(levisim.__file__).resolve().parent / 'web' / 'static'
    assert (web_static / 'index.html').is_file()
    for lab in ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer'):
        assert (web_static / lab / 'index.html').is_file()


def test_web_cli_help_runs(capsys):
    """`levisim-labs --help` names itself and exits cleanly without starting a server."""
    from levisim.web.server import main as web_main
    with pytest.raises(SystemExit) as exc:
        web_main(['--help'])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith('usage: levisim-labs ')


def test_examples_are_complete_in_their_folder(tmp_path):
    """
    `levisim-examples` copies the notebooks without outputs. Their links lead to files of the copy, or to GitHub, and the
    Fortran engine has every file that its Makefile names. The source is the clone, or the installed package
    """
    folder = tmp_path / 'examples'
    names = examples.copy_examples(folder)
    assert sorted(names) == sorted(path.relative_to(folder).as_posix() for path in folder.rglob('*') if path.is_file())
    notebooks = [folder / name for name in names if name.endswith('.ipynb')]
    assert len(notebooks) == 21 and sum('showcase' in path.parts for path in notebooks) == 8 and sum('tutorials' in path.parts for path in notebooks) == 6
    for path in [*notebooks, folder / 'fortran' / 'README.md']:
        text = path.read_text(encoding='utf-8')
        if path.suffix == '.ipynb':
            cells = json.loads(text)['cells']
            assert not any(cell.get('outputs') or cell.get('execution_count') for cell in cells), path
            text = '\n'.join(''.join(cell['source']) for cell in cells if cell['cell_type'] == 'markdown')
        for target in re.findall(r'\]\(([^)#\s]+)', text):
            if target.startswith('https://github.com/julianiacoponi/levisim/blob/main/') and (REPO_ROOT / 'docs').is_dir():
                assert (REPO_ROOT / target.split('/blob/main/')[1]).exists(), (path.name, target)
            elif '://' not in target:
                assert (path.parent / target).exists(), (path.name, target)
    makefile = (folder / 'fortran' / 'Makefile').read_text(encoding='utf-8')
    assert all((folder / 'fortran' / name).is_file() for name in re.findall(r'\b(?:src|tests)/\w+\.f90', makefile))
    assert (folder / 'fortran' / 'python' / 'levisim_fortran.py').is_file()


def test_examples_command(tmp_path, monkeypatch, capsys):
    """It names the folder and what it copied, and never writes into a folder that exists"""
    monkeypatch.chdir(tmp_path)
    assert examples.main([]) == 0
    assert capsys.readouterr().out.startswith(f'Copied 21 notebooks and the Fortran engine to {(tmp_path / "levisim-examples").resolve()}\n')
    for page in ('README.md', 'PYPI_README.md', 'docs/getting_started.md'):
        if (REPO_ROOT / page).is_file():
            assert 'the Fortran engine and 21 notebooks' in (REPO_ROOT / page).read_text(encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        examples.main([])
    assert exc.value.code == 2 and 'levisim-examples exists already' in capsys.readouterr().err
