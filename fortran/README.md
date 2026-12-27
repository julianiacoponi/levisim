# `levisim` Fortran Engine

Modern Fortran 2008 implementation of two core capabilities of `levisim`, with a zero-dependency
Python `ctypes` interface and a unified CLI:

1. **Free-space optical tweezer stochastic simulation** (`src/free_space.f90`):
   - 3D elliptical Gaussian optical tweezer potential (or harmonic frequency override), gas +
     cold-feedback damping, optional axial photon-recoil radiation pressure, and arbitrary additive
     white noise channels (thermal + directed force).
   - All three `levisim` stochastic integrators: **Kasdin RK4** (`vector_4`), **Heun / improved
     Euler** (`vector_2`), and symplectic **BAOAB** (`baoab`), with either a fast built-in
     `xoshiro256++` (Blackman & Vigna, 2021) + Marsaglia polar Gaussian PRNG or externally supplied
     normal variates, with which it agrees with NumPy/Numba to floating-point round-off.
2. **Analytic multi-particle coherent-scattering cavity QLT spectra** (`src/cavity_spectra.f90`):
   - **Linear Amplifier Model (LAM)** solving $(-i\omega I - A) C = \operatorname{diag}(\sqrt{\gamma})$
     via LAPACK `ZGESV` for arbitrary $N$ traps, arbitrary tweezer phases $\phi_n$, and
     mechanical couplings $g_{jk}$.
   - **Numerical Hybridisation** solving $D(\omega) X = X_{\text{1D}}$ via LAPACK `ZGESV`.
   - **Linear stability eigenvalues** of the complex drift matrix $A$ via LAPACK `ZGEEV`.

## Requirements

- `gfortran` (GCC 10+ recommended; tested with GCC 11–15)
- LAPACK / BLAS:
  - **macOS**: Apple Accelerate (`-framework Accelerate`, selected automatically)
  - **Linux**: system LAPACK/BLAS (`sudo apt install gfortran liblapack-dev libblas-dev`)

## Build & Install

From `fortran/`:

```sh
make            # builds shared library (build/lib/liblevisim_fortran.{dylib,so}) and CLI (build/bin/levisim-fortran)
make test       # compiles with -fcheck=all and runs the Fortran self-test suite
make lint       # strict compile-only check (-Wall -Wextra -Wconversion -Wimplicit-interface -Werror)
make clean      # removes build/
```

Custom compiler or LAPACK flags can be overridden on the command line (e.g. under conda):

```sh
make LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib" LDLIBS="-llapack -lblas"
```

## CLI Usage

```sh
# Analytic 8x2 cavity reference comb (presets: pairs, equal, random; methods: lam, hybrid),
# written to FTanXYZ.dat and FTanOPT.dat in an existing directory
mkdir -p build/out
./build/bin/levisim-fortran cavity pairs --method hybrid --out build/out

# Free-space stochastic simulation of the default trap, levisim.Trap() (methods: rk4, heun, baoab)
./build/bin/levisim-fortran free-space --steps 100000 --dt-us 0.2 --method baoab --seed 2026
```

`free-space` prints the rms position along x, y and z over the run, which starts at rest at the focus.
The feedback of `Trap()` cools x and y only: they are stationary after a few tenths of a millisecond,
while z warms up to 300 K over a few times 37 ms, the damping time of the gas.

## Python Bindings (`ctypes`)

After running `make lib`, import `fortran/python/levisim_fortran.py` directly from Python (no
`f2py`, `meson`, or C headers required; works on Python 3.10–3.14):

```python
import sys
sys.path.insert(0, 'fortran/python')
import levisim_fortran as lf

# 1. Free-space stochastic trajectory [x, y, z, px, py, pz] of a levisim Trap (one Gaussian tweezer)
from levisim.physics.trap import Trap
from levisim.core.units import μs
X = lf.integrate_free_space(Trap(), num_steps=100_000, dt=0.2 * μs, method='baoab', seed=2026)

# 2. Analytic cavity QLT spectra and drift eigenvalues on any levisim MultiTrap
from levisim.multiphysics.utils.shelf import FORTRAN_8x2
spectra = lf.cavity_spectra(FORTRAN_8x2, method='hybrid')   # or method='lam'
eigs    = lf.cavity_drift_eigenvalues(FORTRAN_8x2)
```

`'baoab'` gives the position variance of a harmonic trap exactly. The default `'vector_4'` (Kasdin
RK4) damps an oscillation at the rate $\Omega^4 \Delta t^3 / 12$ in addition to the gas and the
feedback: for `Trap()` and this time step the variances along x, y and z come out 4.4, 2.2 and 5.4 %
too small, and in high vacuum it outweighs the damping of the gas. `'vector_2'` (Heun) amplifies it at
the rate $\Omega^4 \Delta t^3 / 4$ (variances 15, 6 and 21 % too large here), and diverges where that is
faster than the damping.

Cross-verification against `levisim`'s Python engines lives in `tests/test_fortran_bindings.py`:

```sh
pytest tests/test_fortran_bindings.py tests/test_fortran_reference.py
```

## Benchmarks

See [`benchmark.ipynb`](benchmark.ipynb) for a concise comparison of wall-clock speed and
numerical agreement across **NumPy**, **Numba**, and **Fortran** for both free-space stochastic
RK4/Heun and multi-particle cavity QLT spectra.

## Layout

| Path | Purpose |
|---|---|
| `src/constants.f90` | Double-precision (`real64`) constants, units, and Kasdin RK4 coefficients |
| `src/rng.f90` | Re-entrant `xoshiro256++` (Blackman & Vigna, 2021), seeded with SplitMix64, + Marsaglia polar Gaussian PRNG |
| `src/free_space.f90` | 3D Gaussian/harmonic tweezer drift, Kasdin RK4, Heun, and symplectic BAOAB integrators |
| `src/cavity_spectra.f90` | Arbitrary-dimension cavity LAM, Numerical Hybridisation, and `ZGEEV` eigenvalues |
| `src/cavity_presets.f90` | `pairs`/`equal`/`random` 8×2 combs (physical systems are built in Python by `MultiTrap`) |
| `src/c_api.f90` | Standard Fortran 2003 `iso_c_binding` C ABI for zero-copy NumPy arrays |
| `src/cli.f90` | Unified command-line executable (`levisim-fortran`) |
| `python/levisim_fortran.py` | Thin Python `ctypes` wrapper around `liblevisim_fortran.{dylib,so}` |
| `tests/test_fortran_core.f90` | Standalone Fortran self-tests (`make test`) |
| `reference_data/` | Historical 8×2 `.dat` reference files verified by `tests/test_fortran_reference.py` |
| `benchmark.ipynb` | Executed Fortran vs NumPy vs Numba comparison notebook |

*(The pre-refactor Fortran 77 sources and `legacy/` archive remain preserved in git history.)*
