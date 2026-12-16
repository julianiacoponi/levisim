"""
Import-level regression tests

These guard the two problems that made `import levisim` impossible on a fresh clone:
  - heavy `MultiTrap` fixtures being constructed at module import time
  - optional third-party packages being hard import-time requirements
"""
import pytest


def test_import_levisim_succeeds():
    """A bare `import levisim` must work with no optional packages and no pickle data"""
    import levisim
    assert levisim.__name__ == 'levisim'


def test_no_multitrap_fixtures_built_at_import():
    """
    Importing levisim must not construct any of the heavy shelf fixtures

    These used to be built eagerly - 17 MultiTrap instances - which both made every import
    slow and made it fail outright when the power-series pickles were absent.

    NOTE: this runs in a SUBPROCESS deliberately. The fixtures are cached in the module
    globals on first access, so once any other test in the session has touched one, an
    in-process check would see it and fail for the wrong reason. The claim being tested is
    about a fresh interpreter, so it needs a fresh interpreter.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    # make the in-tree package importable in the fresh interpreter whatever the environment:
    # pytest.ini's pythonpath only affects this process, and with PYTHONSAFEPATH set (or when
    # pytest is launched from elsewhere) the child would not see the repo root otherwise
    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(p for p in (repo_root, env.get('PYTHONPATH')) if p)

    script = (
        'import levisim\n'
        'from levisim.multiphysics.utils import shelf\n'
        'built = [n for n in shelf._LAZY_ATTRIBUTES if n in vars(shelf)]\n'
        'print("FIXTURES_BUILT_AT_IMPORT:" + ",".join(built))\n'
    )
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True, text=True, timeout=300, env=env,
    )
    assert result.returncode == 0, f'importing levisim failed:\n{result.stderr[-2000:]}'
    marker = 'FIXTURES_BUILT_AT_IMPORT:'
    reported = [l for l in result.stdout.splitlines() if l.startswith(marker)]
    assert reported, f'subprocess produced no verdict line; stdout tail:\n{result.stdout[-1000:]}'
    eagerly_built = [n for n in reported[-1][len(marker):].split(',') if n]
    assert eagerly_built == [], f'built at import time: {eagerly_built}'


def test_lazy_fixture_resolves_through_every_access_path():
    """All three historical ways of reaching FORTRAN_8x2 must give the same cached object"""
    import levisim
    from levisim.multiphysics.utils.shelf import FORTRAN_8x2 as from_shelf
    from levisim import FORTRAN_8x2 as from_package

    assert from_shelf is from_package
    assert levisim.FORTRAN_8x2 is from_shelf
    assert type(from_shelf).__name__ == 'MultiTrap'


def test_unknown_attribute_still_raises_attribute_error():
    """The lazy __getattr__ must not swallow genuine typos"""
    import levisim
    from levisim.multiphysics.utils import shelf

    with pytest.raises(AttributeError, match='NOT_A_REAL_FIXTURE'):
        levisim.NOT_A_REAL_FIXTURE
    with pytest.raises(AttributeError, match='NOT_A_REAL_FIXTURE'):
        shelf.NOT_A_REAL_FIXTURE


def test_lazy_fixtures_are_listed_in_dir():
    """dir() must still advertise the fixtures, which __getattr__ alone would hide"""
    from levisim.multiphysics.utils import shelf
    for name in shelf._LAZY_ATTRIBUTES:
        assert name in dir(shelf)


def test_top_level_import_is_lazy_and_clean():
    """Bare `import levisim` must not eagerly load matplotlib, elasticsearch, cv2, or scipy."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(p for p in (repo_root, env.get('PYTHONPATH')) if p)
    script = (
        'import sys, levisim\n'
        'loaded = [m for m in ("matplotlib", "elasticsearch", "cv2", "scipy") if m in sys.modules]\n'
        'print("LOADED:" + ",".join(loaded))\n'
    )
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60, env=env)
    assert result.returncode == 0, result.stderr[-2000:]
    line = [l for l in result.stdout.splitlines() if l.startswith('LOADED:')][-1]
    assert line == 'LOADED:', f'Unexpected eager imports: {line}'
