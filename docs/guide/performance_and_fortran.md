# Performance: Numba JIT and Fortran 2008

`levisim` defaults to pure NumPy for portability, and accelerates long simulations and large
ensembles with two optional compiled backends: **Numba JIT** (integrated into every time-domain
solver) and a standalone **Fortran 2008** engine with zero-dependency Python `ctypes` bindings.

## Numba JIT backend (`levisim[fast]`)

Install with `pip install "levisim[fast]"`. Every time-domain simulation accepts
`backend='auto'` (default), `'numpy'` (tested reference), or `'numba'` (explicit request; raises
`ImportError` if Numba is missing or `UnsupportedBackendError` if the configuration has no compiled
kernel). Check `sim.backend_used` after a run. Compiled kernels draw from the exact same chunked
random streams as NumPy, agreeing to floating-point round-off, and cache on disk (`cache=True`).

`backend='auto'` selects Numba according to verified thresholds in `levisim.simulation.backends` and
`levisim.simulation.cavity`:

| Parameter | Threshold | Applies to |
|---|---|---|
| `AUTO_NUMBA_MIN_STEPS` | $2^{14}$ (16,384) steps | All solvers (`FreeSpaceSimulation`, `MultiParticleFreeSpaceSimulation`, `RigidBodySimulation`, `CavitySimulation`) |
| `AUTO_NUMBA_MAX_STATE` | $n \le 384$ | Linear `CavitySimulation` (above $n = 384$, dense BLAS products dominate) |
| `AUTO_NUMBA_MAX_STATE_NONLINEAR` | $n \le 128$ | Nonlinear split-step `CavitySimulation` (checked against `num_samples * substeps >= 2**14`) |
| `MIN_SETUPS_TO_THREAD` | $K \ge 8$ | Multi-trajectory / multi-setup parallel threading (`choose_threading`) |

**Compiled element coverage:** `numba_elements` covers Gaussian `Tweezer`, `PaulTrap`,
`MagneticTrap` (polynomial, `CurrentLoop`, `CuboidMagnet`, `CoilPair`, `FieldSum`),
`HarmonicPotential`, `UniformElectricField`, `Feedback`, `EddyCurrentDamping`, `Kick`,
`PhotonRecoil`, `Gravity`, power-law interactions (`Coulomb`, `NewtonianGravity`, `Casimir`), and one
`OpticalBinding`. Configurations using `CallableField`, `MeissnerImagePlane`, `DarkFocusTweezer`, `VectorialTweezer`,
`PaulTrap` inside nonlinear `CavitySimulation`, or custom subclasses run in NumPy under `backend='auto'`.

## Fortran 2008 engine (`fortran/`)

The optional Fortran 2008 engine accelerates free-space trajectories (BAOAB, Kasdin RK4, Heun) and
LAPACK analytic multi-particle cavity QLT spectra (`lam`, `hybrid`, and `ZGEEV` stability eigenvalues).
Its source comes with levisim: `levisim-examples` copies it to a new folder `levisim-examples`, where the commands
below work as in a clone. It requires `gfortran` and LAPACK/BLAS (Apple Accelerate on macOS, `liblapack-dev` on Linux):

```sh
make -C fortran          # builds liblevisim_fortran.{dylib,so} and build/bin/levisim-fortran
make -C fortran test     # runs Fortran self-tests with -fcheck=all
```

Call directly from Python via the thin `ctypes` wrapper (no `f2py` or C headers needed):

```python
import sys
sys.path.insert(0, 'fortran/python')
import levisim_fortran as lf
from levisim.physics.trap import Trap
from levisim.core.units import μs
from levisim.multiphysics.utils.shelf import FORTRAN_8x2

X = lf.integrate_free_space(Trap(), num_steps=100_000, dt=0.2*μs, method='baoab', seed=2026)
spectra = lf.cavity_spectra(FORTRAN_8x2, method='hybrid')   # or method='lam'
eigs = lf.cavity_drift_eigenvalues(FORTRAN_8x2)
```

`'baoab'` gives the position variance of a harmonic trap exactly. The default `'vector_4'` (Kasdin
RK4) damps an oscillation at the rate $\Omega^4 \Delta t^3 / 12$ in addition to the gas and the
feedback: for `Trap()` and this time step the variances along x, y and z come out 4.4, 2.2 and 5.4 %
too small, and in high vacuum it outweighs the damping of the gas.

See [`fortran/README.md`](https://github.com/julianiacoponi/levisim/blob/main/fortran/README.md) for
CLI options, custom LAPACK flags, and
[`fortran/benchmark.ipynb`](https://github.com/julianiacoponi/levisim/blob/main/fortran/benchmark.ipynb)
for NumPy vs Numba vs Fortran timings.
