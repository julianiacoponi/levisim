# Testing

## Running the test suite

From the repository root (`pytest.ini` sets `pythonpath = .` and `testpaths = tests`, so no
editable install or `PYTHONPATH` is required):

```sh
pip install -e ".[dev]"
python -m pytest -n auto          # full suite in parallel
python -m pytest -m "not slow"    # skip tests taking > ~10 s
```

The tests of the web labs' 3D scenes, and those that use whole pages as a visitor does
(`test_web_app.py`), also need the `three` npm package: `npm ci` installs the version pinned
in `package-lock.json` into `./node_modules` (without it they skip, as do all the web parity tests
without node).

Tests run automatically on every pull request and push to main in `.github/workflows/tests.yml`: without the
optional parts on Python 3.10 to 3.13, with the lowest versions that `pyproject.toml` allows on Python 3.10, and
with everything optional (numba, miepython, numga, Fortran, node, sphinx and plotly) on Python 3.11 and 3.13. In
the last two runs nothing may be skipped, since a skip would mean that a part is missing or does not load. Note that
`tests/test_import.py::test_no_multitrap_fixtures_built_at_import` spawns a clean subprocess and
expects the working directory on `sys.path` (fails if `PYTHONSAFEPATH` is set without installing
`levisim`).

## Test categories

| Area | Representative suites | What is verified |
|---|---|---|
| **Core & packaging** | `test_import.py`, `test_public_api.py`, `test_packaging.py`, `test_core_constants_units.py`, `test_brand.py` | Clean import, public API surface, version/citation/changelog consistency, brand SVGs & favicons |
| **Single-particle & traps** | `test_trap_*.py`, `test_paul_trap.py`, `test_magnetic_*.py`, `test_dark_focus.py`, `test_vectorial_tweezer.py`, `test_shapes.py`, `test_rotation.py`, `test_mie.py` | Tweezer, vectorial focus, dark-focus, Paul, magnetic, Meissner, non-spherical shapes, Mie scattering, 6-DOF rotation |
| **Cavity QLT & quantum states** | `test_drift_and_coupling_matrices.py`, `test_method_equivalence.py`, `test_static_cavity_shifts.py`, `test_two_tone*.py`, `test_gaussian_states.py`, `test_output_modes.py` | All 7 QLT methods agree to rounding error (`< 1e-12`), stability, static shifts, Floquet covariance, PPT entanglement |
| **Time-domain & Numba** | `test_simulation*.py`, `test_cavity_simulation.py`, `test_compiled_kernels.py`, `test_optical_binding.py`, `test_spectral_density_*.py` | Linear/nonlinear cavity & free-space SDEs, Numba/NumPy equivalence, pair interactions, PSD estimators |
| **Web labs & docs** | `test_web_*.py`, `test_quickstart.py`, `test_readme_showcase.py`, `test_documentation_examples.py` | Python/JS parity across all 6 web labs, the numbers and curves that the cavity and tweezer pages show; the examples of every page run in order, warn only where the page says so, and give the numbers in their comments |
| **Fortran engine** | `test_fortran_reference.py`, `test_fortran_bindings.py` | Historical `FORTRAN_8x2` `.dat` parity ($7.4 \times 10^{-7}$ format limit) and compiled C-ABI bindings |

Registered pytest markers (`pytest.ini`): `slow` (tests taking > ~10 s), `needs_power_series`,
`numba`, `mie`, `fortran`, `ga` and `web`.

## Building & testing the Fortran engine

Requires `gfortran` and LAPACK (see `fortran/README.md`):

```sh
make -C fortran          # build liblevisim_fortran shared library and CLI
make -C fortran test     # run native Fortran unit tests
```

`tests/test_fortran_bindings.py` skips cleanly when `fortran/build/lib/liblevisim_fortran` has not
been compiled.
