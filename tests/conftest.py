"""
Shared fixtures and markers for the levisim test suite

Several of these tests are converted from the notebooks in notebooks/multiphysics/tests/.
Those notebooks built `MultiTrap` systems and compared spectra or noise vectors across
calculation methods, but reported failures by appending to a `Test.exceptions` list and
printing PASSED/FAILED - so a failing notebook still ran to completion and the failure was
only visible by reading the printed output. Here they raise, as tests should.
"""
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import warnings

# keep test runs out of the developer's log file and enable WARNING-level logging in-process
# (levisim's own warnings are LevisimWarnings, caught by the `levisim_warnings` fixture; fresh-subprocess
# tests clear LEVISIM_*)
os.environ.setdefault('LEVISIM_LOG_FILE', '0')
os.environ.setdefault('LEVISIM_LOG_LEVEL', 'WARNING')

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from loguru import logger  # noqa: E402

from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import (
    DEFAULT_cavity_kwargs,
    DEFAULT_gas_kwargs,
    PHASE_DEPENDENT_toy_params,
)


# Comparisons that cannot fail. pytest.approx has a default absolute tolerance of 1e-12, np.isclose and np.allclose
# one of 1e-8. Most SI numbers of a levitated particle are far smaller (a force of 1e-14 N, a mass of 1e-18 kg), and
# compared with such a number everything passes: zero, twice the value, the wrong sign. In this suite a comparison
# whose default absolute tolerance is larger than the relative tolerance beside it is therefore an error: write abs=0
# or atol=0, or an absolute tolerance that means something.
TESTS_DIR = str(Path(__file__).resolve().parent)
_pytest_approx, _np_isclose, _np_allclose = pytest.approx, np.isclose, np.allclose


def _largest(expected):
    """The largest finite absolute value in a number, array, sequence or dict (0 if there is none)"""
    if isinstance(expected, dict):
        expected = list(expected.values())
    if isinstance(expected, (list, tuple)):
        return max((_largest(item) for item in expected), default=0.0)
    try:
        values = np.abs(np.asarray(expected, dtype=complex))
    except (TypeError, ValueError):
        return 0.0
    return float(np.max(values[np.isfinite(values)], initial=0.0))


def _refuse_hidden_tolerance(expected, relative, absolute, keyword):
    largest = _largest(expected)
    if 0.0 < relative * largest < absolute:
        raise AssertionError(
            f'the default absolute tolerance {absolute:.0e} hides the relative tolerance {relative:.0e} of this '
            f'comparison with {largest:.1e}: pass {keyword}=0, or an absolute tolerance that means something'
        )


def _approx(expected, rel=None, abs=None, nan_ok=False):
    if abs is None:
        _refuse_hidden_tolerance(expected, 1e-6 if rel is None else rel, 1e-12, 'abs')
    return _pytest_approx(expected, rel=rel, abs=abs, nan_ok=nan_ok)


def _checked(function):
    """np.isclose or np.allclose that refuses a hidden absolute tolerance when a test file calls it"""
    def compare(a, b, rtol=1e-5, atol=None, equal_nan=False):
        if atol is None:
            atol = 1e-8
            if sys._getframe(1).f_code.co_filename.startswith(TESTS_DIR):
                _refuse_hidden_tolerance(b, float(np.max(rtol)), atol, 'atol')
        return function(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)
    return compare


def pytest_configure(config):
    pytest.approx = _approx
    np.isclose, np.allclose = _checked(_np_isclose), _checked(_np_allclose)
    for spec in (
        'slow: test takes more than ~10 seconds (deselect with -m "not slow")',
        'needs_power_series: test exercises symbolic deranged power-series evaluation',
        'numba: test requires optional numba compiled kernels',
        'mie: test requires optional miepython backend',
        'fortran: test requires compiled Fortran shared library',
        'ga: test requires optional numga geometric-algebra backend',
        'web: test verifies web labs, server routes, or browser JS parity',
    ):
        config.addinivalue_line('markers', spec)


@pytest.fixture(autouse=True)
def _preserve_loguru_handlers():
    """Ensure no test can leave loguru with zero handlers after calling logger.remove()."""
    had_handlers = bool(logger._core.handlers)
    yield
    if had_handlers and not logger._core.handlers:
        logger_mod = sys.modules.get('levisim.core.logger')
        if logger_mod is not None:
            importlib.reload(logger_mod)


@pytest.fixture
def given_normals(monkeypatch):
    """
    give(z): from now on the free-space, many-particle and rigid-body simulations take the standard normals z
    (steps, stages, columns) instead of random numbers, in every backend
    """
    from levisim.simulation.base import StochasticSimulation

    def give(z):
        def chunks(self, num_steps, num_stages, num_noises, chunk_size=2**15):
            assert z.shape == (num_steps, num_stages, num_noises)
            for start in range(0, num_steps, chunk_size):
                yield start, z[start:start + chunk_size]
        monkeypatch.setattr(StochasticSimulation, '_noise_chunks', chunks)
    return give


class LevisimWarningMessages:
    """The messages of the LevisimWarnings among caught warnings, read live (a list of str)"""

    def __init__(self, caught):
        self._caught = caught

    def _messages(self):
        return [str(w.message) for w in self._caught if issubclass(w.category, LevisimWarning)]

    def __iter__(self):
        return iter(self._messages())

    def __len__(self):
        return len(self._messages())

    def __getitem__(self, index):
        return self._messages()[index]

    def __repr__(self):
        return repr(self._messages())


@pytest.fixture
def levisim_warnings():
    """The messages of every LevisimWarning issued while the test runs (each one, not once per place)"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        yield LevisimWarningMessages(caught)
# The web labs are the separate distribution levisim-labs. Where only levisim is installed (a test
# run against the bare wheel), the test files that import levisim.web are left out.
if importlib.util.find_spec('levisim.web') is None:
    collect_ignore_glob = ['test_web_*.py', 'test_brand.py', 'test_cross_engine_parity.py']

NODE = shutil.which('node')
REPO_ROOT = Path(__file__).resolve().parents[1]


def run_node(*args, cwd=REPO_ROOT, input=None, check=True, timeout=60):
    """
    Runs `node *args` (with `input` on stdin) and returns the completed process, stdout and stderr as text

    Runs in the repository root by default, where a bare `import 'three'` finds ./node_modules/three
    (`npm ci`). Skips the calling test when node is not installed. A run longer than `timeout` seconds raises
    subprocess.TimeoutExpired, so a hung script cannot stall CI; with `check`, a non-zero exit
    fails the test with node's stderr.
    """
    if NODE is None:
        pytest.skip('node is not installed')
    res = subprocess.run([NODE, *map(str, args)], input=input, capture_output=True, text=True, cwd=cwd,
                         timeout=timeout)
    if check and res.returncode != 0:
        pytest.fail(f'node exited with code {res.returncode}:\n{res.stderr[-3000:]}', pytrace=False)
    return res


def node_json(script, *argv, cwd=REPO_ROOT, timeout=60):
    """Runs the ES-module `script` (with `argv` after it) in node and parses its last line of stdout as JSON"""
    res = run_node('--input-type=module', '-e', script, *argv, cwd=cwd, timeout=timeout)
    return json.loads(res.stdout.strip().splitlines()[-1])


def parse_system(system):
    """'3×2' -> (3, 2), i.e. 3 traps with 2 Cartesian axes each"""
    traps, axes = system.split('×')
    return int(traps), int(axes)


@pytest.fixture
def make_mtrap():
    """
    Builds a fresh MultiTrap per test

    Deliberately does NOT reuse the cached shelf fixtures (PHASE_DEPENDENT_xy_dict etc.):
    the notebooks assigned to `mtrap.ω_range` on those shared objects, which leaks state
    between tests now that the fixtures are built once and cached.
    """
    def _make(system, ω_range=None, **kwargs):
        num_traps, axes = parse_system(system)
        kwargs.setdefault('gas_kwargs', DEFAULT_gas_kwargs)
        kwargs.setdefault('cavity_kwargs', DEFAULT_cavity_kwargs)
        if ω_range is not None:
            kwargs['ω_range'] = ω_range
        return MultiTrap(
            num_traps=num_traps,
            Cartesian_axes_per_trap=axes,
            **kwargs,
        )
    return _make


@pytest.fixture
def make_phase_dependent_mtrap(make_mtrap):
    """A MultiTrap using the phase-dependent toy parameters, as the noise-vector notebooks do"""
    def _make(system, ω_range=None, sign=+1, **kwargs):
        num_traps, axes = parse_system(system)
        kwargs.setdefault('toy_params', PHASE_DEPENDENT_toy_params)
        kwargs.setdefault('tweezer_phase_sign_convention', sign)
        kwargs.setdefault('load_in_power_series', num_traps * axes <= 6)
        return make_mtrap(system, ω_range=ω_range, **kwargs)
    return _make
