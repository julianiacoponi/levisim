# Testing

## Running the tests

From the repo root:

```sh
pip install pytest pytest-xdist
python -m pytest -n auto          # in parallel
python -m pytest -m "not slow"    # skip the tests that take more than ~10 s
```

`pytest.ini` sets `pythonpath = .` and `testpaths = tests`, so the in-tree package is found without installing it and without
setting `PYTHONPATH`. One test (`tests/test_import.py::test_no_multitrap_fixtures_built_at_import`)
imports `levisim` in a fresh subprocess, which relies on Python putting the working directory on
`sys.path`; it fails if `PYTHONSAFEPATH` is set in the environment, unless `levisim` is installed.

The suite runs on every push and pull request through GitHub Actions
(`.github/workflows/tests.yml`).

## What the suites cover

| File | Covers |
|---|---|
| `test_import.py` | `import levisim` on a clean clone: no fixtures built at import, lazy fixtures resolve, optional dependencies (OpenCV, ...) are guarded |
| `test_public_api.py` | the package's public export surface, pinned |
| `test_constants.py`, `test_units.py` | the physical constants re-exported from SciPy, and unit-conversion sanity |
| `test_fixed_call_sites.py` | regressions for three call sites that used to raise `NameError` |
| `test_drift_matrix.py` | assembly of the drift matrix $\mathbf A$ for the Linear Amplifier Model |
| `test_method_equivalence.py` | spectra from the seven calculation methods agree with each other |
| `test_noise_vector_equivalence.py` | noise vectors agree across methods (marked `slow`) |
| `test_fortran_reference.py` | spectra against the historical Fortran reference data |
| `test_fortran_bindings.py` | modern Fortran shared library against `FreeSpaceSimulation` and `MultiTrap` |
| `test_gaussian_states.py` | two-mode Gaussian-state measures (PPT, log-negativity, discord, witnesses) |
| `test_two_tone.py`, `test_two_tone_traps.py`, `test_focal_expansion.py` | covariance dynamics, the multi-tone Floquet drive, the two-tone scheme, and traps built from the focal field |
| `test_readme_showcase.py` | the README showcase: each of its snippets runs (the stochastic one is marked `slow`), and the scripts in `docs/guide/scripts/showcase/` give the cancellation point, co-spectrum sign, bright-mode shift and stability window that the README quotes |
| `test_output_modes.py` | covariance of filtered (propagating) cavity-output modes: frequency integration against a cascaded filter cavity, several cavity modes on one particle, and the worked example of Deplano et al. (2026), Eq. (S45) |
| `test_brand.py` | the logo and favicon: every web lab page links the favicon, every file under `levisim/web/static/` is covered by the package-data globs, the copies in the package are byte-identical to `docs/_static/brand/`, `docs/brand/make_brand_assets.py` still draws the tracked SVGs, and the favicon check of the built site finds and fixes a page without a link |

Two markers are registered in `tests/conftest.py`: `slow` (more than about 10 s) and
`needs_power_series` (needs a power-series pickle; the three small ones the suite uses ship with
the package, in `levisim/multiphysics/power_series_data/`).

## The Fortran engine and reference data

`fortran/` holds a modern Fortran 2008 implementation of `levisim`'s free-space stochastic
Runge-Kutta integrators and analytic multi-particle cavity QLT spectra (with Python `ctypes`
bindings), alongside the historical `.dat` reference files in `fortran/reference_data/`.

- `tests/test_fortran_reference.py` rebuilds the 8 × 2 `FORTRAN_8x2` system in `levisim` and
  compares its heterodyne spectrum, homodyne spectrum, and position PSDs against
  `fortran/reference_data/FTanXYZ.dat` and `FTanOPT.dat` (agreement to the seven-significant-digit
  file format limit, $7.4 \times 10^{-7}$).
- `tests/test_fortran_bindings.py` cross-checks the compiled `fortran/build/lib/liblevisim_fortran`
  shared library against `FreeSpaceSimulation` (Kasdin RK4 and Heun) and `MultiTrap` (LAM,
  Numerical Hybridisation, and drift eigenvalues). It skips cleanly if the library has not been
  built yet.

To build and test the Fortran engine (requires `gfortran` and LAPACK), see `fortran/README.md`:
`make -C fortran` builds the shared library and CLI, and `make -C fortran test` runs the Fortran
self-tests.
