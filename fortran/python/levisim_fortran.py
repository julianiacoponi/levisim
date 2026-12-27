"""
Thin zero-dependency Python ctypes bindings for the `levisim` Fortran engine.

Build the shared library first from `fortran/`::

    make lib

Then import and call directly from Python with NumPy arrays or `levisim` objects::

    from levisim_fortran import integrate_free_space, cavity_spectra, cavity_drift_eigenvalues
"""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path

import numpy as np

__all__ = [
    'default_library_path',
    'load_library',
    'free_space_params_vector',
    'free_space_rk4',
    'free_space_heun',
    'free_space_baoab',
    'integrate_free_space',
    'cavity_spectra_raw',
    'cavity_spectra',
    'cavity_drift_eigenvalues',
]

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int_p = ctypes.POINTER(ctypes.c_int)
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def default_library_path() -> Path:
    """Path to `fortran/build/lib/liblevisim_fortran.{dylib,so}`."""
    ext = 'dylib' if platform.system() == 'Darwin' else 'so'
    return Path(__file__).resolve().parent.parent / 'build' / 'lib' / f'liblevisim_fortran.{ext}'


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.levisim_free_space_rk4.argtypes = [
        _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
        ctypes.c_double, ctypes.c_int, ctypes.c_int64, _c_double_p,
    ]
    lib.levisim_free_space_rk4.restype = None

    lib.levisim_free_space_rk4_noise.argtypes = [
        _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
        ctypes.c_double, ctypes.c_int, _c_double_p, _c_double_p,
    ]
    lib.levisim_free_space_rk4_noise.restype = None

    lib.levisim_free_space_heun.argtypes = [
        _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
        ctypes.c_double, ctypes.c_int, ctypes.c_int64, _c_double_p,
    ]
    lib.levisim_free_space_heun.restype = None

    lib.levisim_free_space_heun_noise.argtypes = [
        _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
        ctypes.c_double, ctypes.c_int, _c_double_p, _c_double_p,
    ]
    lib.levisim_free_space_heun_noise.restype = None

    lib.levisim_free_space_baoab.argtypes = [
        _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
        ctypes.c_double, ctypes.c_int, ctypes.c_int64, _c_double_p, _c_int_p,
    ]
    lib.levisim_free_space_baoab.restype = None

    lib.levisim_free_space_baoab_noise.argtypes = [
        _c_double_p, _c_double_p, ctypes.c_int, _c_double_p, _c_double_p,
        ctypes.c_double, ctypes.c_int, _c_double_p, _c_double_p, _c_int_p,
    ]
    lib.levisim_free_space_baoab_noise.restype = None

    cavity_argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _c_double_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p,
        ctypes.c_int, _c_double_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p, _c_int_p,
    ]
    lib.levisim_cavity_lam_spectra.argtypes = cavity_argtypes
    lib.levisim_cavity_lam_spectra.restype = None
    lib.levisim_cavity_hybrid_spectra.argtypes = cavity_argtypes
    lib.levisim_cavity_hybrid_spectra.restype = None

    lib.levisim_cavity_drift_eigenvalues.argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _c_double_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p, _c_double_p,
        _c_double_p, _c_double_p, _c_int_p,
    ]
    lib.levisim_cavity_drift_eigenvalues.restype = None


def load_library(path: str | Path | None = None) -> ctypes.CDLL:
    """Loads and caches `liblevisim_fortran.{dylib,so}`."""
    lib_path = Path(path).resolve() if path is not None else default_library_path()
    if lib_path not in _LIB_CACHE:
        if not lib_path.is_file():
            raise FileNotFoundError(
                f'Fortran shared library not found at {lib_path}. '
                f'Build it with `make -C {lib_path.parents[2]} lib`.'
            )
        lib = ctypes.CDLL(str(lib_path))
        _configure_signatures(lib)
        _LIB_CACHE[lib_path] = lib
    return _LIB_CACHE[lib_path]


def _f64(
    arr,
    *,
    name: str = 'array',
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Validates a real array of finite numbers and returns a C-contiguous float64 ndarray."""
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValueError(f'{name} must be real-valued, got complex dtype {raw.dtype}')
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f'{name} must have a real numeric dtype, got {raw.dtype}')
    out = np.ascontiguousarray(raw, dtype=np.float64)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f'Expected {name} to be {ndim}D, got {out.ndim}D with shape {out.shape}')
    if shape is not None and out.shape != shape:
        raise ValueError(f'Expected {name} shape {shape}, got {out.shape}')
    if out.dtype != np.float64 or not out.flags['C_CONTIGUOUS']:
        raise ValueError(f'{name} must be a C-contiguous float64 array')
    if not np.all(np.isfinite(out)):
        index = np.argwhere(~np.isfinite(out))[0]
        raise ValueError(f'{name} must be finite, got {out[tuple(index)]} at index {index.tolist()}')
    return out


def _ptr(arr: np.ndarray):
    if not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or not arr.flags['C_CONTIGUOUS']:
        raise ValueError(
            f'FFI pointer requires a C-contiguous float64 ndarray, got '
            f'type={type(arr).__name__}, dtype={getattr(arr, "dtype", None)}, '
            f'c_contiguous={getattr(getattr(arr, "flags", None), "c_contiguous", False)}'
        )
    return arr.ctypes.data_as(_c_double_p)


# ---------------------------------------------------------------------------
# Free-space stochastic simulation (Kasdin RK4, Heun, symplectic BAOAB)
# ---------------------------------------------------------------------------

def _validate_free_space_trap(trap) -> None:
    """Raises NotImplementedError if `trap` uses elements not modelled by the Fortran free-space kernel."""
    from levisim.core.utils import replaced
    from levisim.physics.fields.elements import Feedback, PhotonRecoil
    from levisim.physics.trap import Trap
    from levisim.physics.tweezer import Tweezer

    name = replaced(trap, Trap, Trap._FORCE_METHODS)
    if name:
        raise NotImplementedError(f'Fortran free-space kernel does not know the {name} of {type(trap).__name__}')
    fields = list(getattr(trap, 'fields', ()))
    if not trap._harmonic_Ωj:
        field_group = [e for e in fields if getattr(e, 'simulation_group', 'field') == 'field']
        if len(field_group) != 1 or type(field_group[0]) is not Tweezer:
            names = [type(e).__name__ for e in field_group] or ['none']
            raise NotImplementedError(
                'Fortran free-space kernel supports only a single plain Tweezer (or override_Ω_dict); '
                f'got field elements: {", ".join(names)}'
            )

    recoils = []
    for element in fields:
        group = getattr(element, 'simulation_group', 'field')
        if group == 'field':
            continue
        if type(element) is Feedback:
            continue
        if type(element) is PhotonRecoil:
            recoils.append(element)
            continue
        raise NotImplementedError(
            f'Fortran free-space kernel does not support force element {type(element).__name__}'
        )

    if len(recoils) > 1 or (recoils and recoils[0].tweezer is not trap.tweezer):
        raise NotImplementedError(
            'Fortran free-space kernel supports at most one PhotonRecoil belonging to trap.tweezer'
        )

    for element in fields:
        if getattr(element, 'noise_in_simulation', False):
            noise = np.asarray(element.noise(trap.bead), dtype=float)
            if np.any(noise):
                raise NotImplementedError(
                    'Fortran free-space kernel does not support simulated field noise from '
                    f'{type(element).__name__} (field_noise_modes)'
                )


def free_space_params_vector(trap) -> np.ndarray:
    """
    Packs a `levisim.physics.trap.Trap` into the 17-element parameter vector expected by Fortran: m, Γx, Γy, Γz,
    override of the frequencies (0 or 1), Ωx, Ωy, Ωz, E0, zR, wx0, wy0, wz0, Re α_eff, Im α_eff, k, photon recoil
    (0 or 1), in SI units. As in `FreeSpaceSimulation`, an override_Ω_dict that names x, y or z makes the force
    harmonic along all three, with the calculated frequency of an axis that it does not name.
    """
    _validate_free_space_trap(trap)
    p = np.zeros(17, dtype=np.float64)
    p[0] = trap.bead.m
    p[1:4] = trap.Γx, trap.Γy, trap.Γz
    harmonic = trap._harmonic_Ωj
    if harmonic:
        p[4] = 1.0
        p[5:8] = harmonic['x'], harmonic['y'], harmonic['z']
    else:
        tw = trap.tweezer
        α_eff = trap.α_eff
        p[8] = tw.E0
        p[9] = tw.zR
        p[10], p[11], p[12] = tw.wx0, tw.wy0, tw.wz0
        p[13], p[14] = float(np.real(α_eff)), float(np.imag(α_eff))
        p[15] = tw.k
    if trap.photon_recoil:
        tw = trap.tweezer
        α_eff = trap.α_eff
        p[8] = tw.E0
        p[9] = tw.zR
        p[10], p[11] = tw.wx0, tw.wy0
        p[14] = float(np.imag(α_eff))
        p[15] = tw.k
        p[16] = 1.0
    return p


def _validate_free_space_inputs(X0, p_vec, G, S, dt: float, num_steps: int):
    X0_a = _f64(X0, name='X0', ndim=1, shape=(6,))
    p_a = _f64(p_vec, name='p_vec', ndim=1, shape=(17,))
    G_a = _f64(G, name='G', ndim=2)
    if G_a.shape[0] != 6 or G_a.shape[1] < 1:
        raise ValueError(f'Expected G shape (6, num_noises) with num_noises >= 1, got {G_a.shape}')
    num_noises = G_a.shape[1]
    S_a = _f64(S, name='S', ndim=1, shape=(num_noises,))
    if np.any(S_a < 0.0):
        raise ValueError('S must contain non-negative spectral densities')
    dt_f = float(dt)
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f'dt must be finite and positive, got {dt!r}')
    if isinstance(num_steps, bool) or not isinstance(num_steps, (int, np.integer)):
        raise ValueError(f'num_steps must be an integer, got {type(num_steps).__name__}')
    n_steps = int(num_steps)
    if n_steps < 0:
        raise ValueError(f'num_steps must be non-negative, got {n_steps}')
    return X0_a, p_a, G_a, S_a, num_noises, dt_f, n_steps


def free_space_rk4(
    X0,
    p_vec,
    G,
    S,
    dt: float,
    num_steps: int,
    *,
    seed: int = 0,
    normals: np.ndarray | None = None,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Runs Kasdin 4-stage stochastic RK4 in Fortran, returning `X` of shape `(num_steps + 1, 6)`."""
    X0_a, p_a, G_a, S_a, num_noises, dt_f, n_steps = _validate_free_space_inputs(
        X0, p_vec, G, S, dt, num_steps
    )
    if n_steps == 0:
        if normals is not None:
            _f64(normals, name='normals', ndim=3, shape=(0, 4, num_noises))
        return X0_a.reshape(1, 6).copy()

    lib = load_library(lib_path)
    X_out = np.empty((n_steps + 1, 6), dtype=np.float64)

    if normals is not None:
        n_a = _f64(normals, name='normals', ndim=3, shape=(n_steps, 4, num_noises))
        lib.levisim_free_space_rk4_noise(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            dt_f, n_steps, _ptr(n_a), _ptr(X_out),
        )
    else:
        lib.levisim_free_space_rk4(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            dt_f, n_steps, int(seed), _ptr(X_out),
        )
    return X_out


def free_space_heun(
    X0,
    p_vec,
    G,
    S,
    dt: float,
    num_steps: int,
    *,
    seed: int = 0,
    normals: np.ndarray | None = None,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Runs Improved Euler (Heun / 'vector_2') in Fortran, returning `X` of shape `(num_steps + 1, 6)`."""
    X0_a, p_a, G_a, S_a, num_noises, dt_f, n_steps = _validate_free_space_inputs(
        X0, p_vec, G, S, dt, num_steps
    )
    if n_steps == 0:
        if normals is not None:
            _f64(normals, name='normals', ndim=2, shape=(0, num_noises))
        return X0_a.reshape(1, 6).copy()

    lib = load_library(lib_path)
    X_out = np.empty((n_steps + 1, 6), dtype=np.float64)

    if normals is not None:
        n_a = _f64(normals, name='normals', ndim=2, shape=(n_steps, num_noises))
        lib.levisim_free_space_heun_noise(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            dt_f, n_steps, _ptr(n_a), _ptr(X_out),
        )
    else:
        lib.levisim_free_space_heun(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            dt_f, n_steps, int(seed), _ptr(X_out),
        )
    return X_out


def free_space_baoab(
    X0,
    p_vec,
    G,
    S,
    dt: float,
    num_steps: int,
    *,
    seed: int = 0,
    normals: np.ndarray | None = None,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Runs symplectic BAOAB Langevin splitting in Fortran, returning `X` of shape `(num_steps + 1, 6)`."""
    X0_a, p_a, G_a, S_a, num_noises, dt_f, n_steps = _validate_free_space_inputs(
        X0, p_vec, G, S, dt, num_steps
    )
    if np.any(G_a[:3, :] != 0.0):
        raise ValueError('BAOAB requires noise to act only on momenta (G[:3, :] must be zero)')
    if n_steps == 0:
        if normals is not None:
            _f64(normals, name='normals', ndim=2, shape=(0, 3))
        return X0_a.reshape(1, 6).copy()

    lib = load_library(lib_path)
    X_out = np.empty((n_steps + 1, 6), dtype=np.float64)
    info = ctypes.c_int(0)

    if normals is not None:
        n_a = _f64(normals, name='normals', ndim=2, shape=(n_steps, 3))
        lib.levisim_free_space_baoab_noise(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            dt_f, n_steps, _ptr(n_a), _ptr(X_out), ctypes.byref(info),
        )
    else:
        lib.levisim_free_space_baoab(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            dt_f, n_steps, int(seed), _ptr(X_out), ctypes.byref(info),
        )
    if info.value == 1000:      # info_overflow in free_space.f90
        raise RuntimeError('the growth exp(-Γ·Δt) of an anti-damped axis in one BAOAB step, or the noise that grows with it, overflows: '
                           'use a shorter Δt')
    if info.value != 0:
        raise RuntimeError(f'LAPACK DSYEVD failed with INFO = {info.value}')
    return X_out


def integrate_free_space(
    trap,
    *,
    num_steps: int,
    dt: float,
    X0=None,
    method: str = 'vector_4',
    seed: int = 0,
    normals: np.ndarray | None = None,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """
    Integrates a `levisim.physics.trap.Trap` in Fortran matching `FreeSpaceSimulation`.

    Parameters
    ----------
    trap : levisim.physics.trap.Trap
        Free-space trap configuration (single plain Gaussian tweezer or harmonic override,
        damping, optional photon recoil, directed force). Extra `ForceElement`s (e.g. Gravity,
        PaulTrap, MagneticTrap, Kick, EddyCurrentDamping) and `field_noise_modes` raise
        `NotImplementedError`.
    num_steps : int
        Number of integration steps.
    dt : float
        Time step [s].
    X0 : array-like, optional
        Initial state `[x, y, z, px, py, pz]`. Defaults to zeros.
    method : {'vector_4', 'rk4', 'vector_2', 'heun', 'baoab'}
        Stochastic integrator (`'vector_4'` / `'rk4'` for Kasdin RK4, `'vector_2'` / `'heun'`
        for Heun, `'baoab'` for symplectic BAOAB Langevin splitting). An oscillation at Ω has a
        numerical damping rate Ω⁴Δt³/12 with Kasdin RK4 and grows at the rate Ω⁴Δt³/4 with Heun;
        BAOAB does neither, which matters most in high vacuum. A LevisimWarning says, as for
        `FreeSpaceSimulation`, when `dt` is too long for the trap (`levisim.simulation.time_step`).
    seed : int
        64-bit seed for Fortran's built-in xoshiro256++ PRNG (ignored if `normals` is provided);
        runs with neighbouring seeds, such as 0, 1, 2, ..., are independent.
    normals : ndarray, optional
        Pre-generated standard normal variates, of shape `(num_steps, 4, 4)` (step, stage, noise) for
        `'vector_4'`, `(num_steps, 4)` for `'vector_2'` and `(num_steps, 3)` for `'baoab'`, with which
        the trajectory equals that of NumPy/Numba to floating-point round-off.
    """
    from levisim.simulation.time_step import check_time_step, translational_motions

    runs = {
        'vector_4': free_space_rk4, 'rk4': free_space_rk4, 'vector_2': free_space_heun, 'heun': free_space_heun,
        'baoab': free_space_baoab,
    }
    if method not in runs:
        raise ValueError(
            f'Unknown method {method!r}; expected "vector_4"/"rk4", "vector_2"/"heun", or "baoab"'
        )
    p_vec = free_space_params_vector(trap)
    X0_arr = np.zeros(6, dtype=np.float64) if X0 is None else _f64(X0, name='X0', ndim=1, shape=(6,))

    # Noise matrix G (6 x 4): 3 independent thermal noises + 1 directed force noise
    G = np.zeros((6, 4), dtype=np.float64)
    G[3, 0] = 1.0
    G[4, 1] = 1.0
    G[5, 2] = 1.0
    G[3, 3] = np.cos(trap.ψ)
    G[4, 3] = np.sin(trap.ψ)

    # Per-axis two-sided thermal force spectral densities matching FreeSpaceSimulation:
    # S = [Sth_x, Sth_y, Sth_z, Sdir] (identical to fth^2 for a sphere, anisotropic for spheroids/ellipsoids)
    Sth_j = trap.Sth_j
    S = np.array([Sth_j['x'], Sth_j['y'], Sth_j['z'], trap.Sdir], dtype=np.float64)

    X = runs[method](X0_arr, p_vec, G, S, dt, num_steps, seed=seed, normals=normals, lib_path=lib_path)
    check_time_step(
        'integrate_free_space', {'rk4': 'vector_4', 'heun': 'vector_2'}.get(method, method), dt, num_steps * dt,
        translational_motions([trap]), friction=max(trap.Γj.values()),
        option=f'method={method!r}', instead="method='baoab'", symbol='dt',
    )
    trap._warn_of_missing_recoil(
        'integrate_free_space', num_steps * dt, X0_arr,
        remedy='use FreeSpaceSimulation with trap.tweezer.noise_in_simulation = True to include it',
    )
    return X


# ---------------------------------------------------------------------------
# Analytic cavity spectra (LAM & Numerical Hybridisation) + drift eigenvalues
# ---------------------------------------------------------------------------

def _validate_cavity_arrays(omega_m, gamma_m, g_light, phase, n_bath, g_mech):
    omega_m_a = _f64(omega_m, name='omega_m', ndim=1)
    num_dims = len(omega_m_a)
    if num_dims < 1:
        raise ValueError(f'omega_m must be non-empty, got shape {omega_m_a.shape}')
    gamma_m_a = _f64(gamma_m, name='gamma_m', ndim=1, shape=(num_dims,))
    g_light_a = _f64(g_light, name='g_light', ndim=1, shape=(num_dims,))
    phase_a = _f64(phase, name='phase', ndim=1, shape=(num_dims,))
    n_bath_a = _f64(n_bath, name='n_bath', ndim=1, shape=(num_dims,))
    g_mech_a = _f64(g_mech, name='g_mech', ndim=2, shape=(num_dims, num_dims))
    return num_dims, omega_m_a, gamma_m_a, g_light_a, phase_a, n_bath_a, g_mech_a


def _extract_multitrap_arrays(mtrap):
    if getattr(mtrap, 'brownian_bath', False):
        raise NotImplementedError(
            'Fortran cavity kernels assume the rotating-wave mechanical bath and do not support '
            'MultiTrap(brownian_bath=True); use MultiTrap Linear Amplifier Model in Python instead.'
        )
    dims = list(mtrap.dimensions.values())
    num_dims = len(dims)
    if num_dims < 1:
        raise ValueError('MultiTrap has no dimensions')
    omega_m = _f64([d.Ω for d in dims], name='omega_m', ndim=1, shape=(num_dims,))
    gamma_m = _f64([d.Γ for d in dims], name='gamma_m', ndim=1, shape=(num_dims,))
    g_light = _f64([d.g for d in dims], name='g_light', ndim=1, shape=(num_dims,))
    # Extract the exact phase of complex coupling G = g * exp(i * phase), which automatically
    # includes the z-axis pi/2 phase, dispersive coupling_phase_offset, equilibrium linearisation,
    # and tweezer_phase_sign_convention (-1 or +1).
    phase = _f64(
        [float(np.angle(d.G / d.g)) if d.g != 0 else 0.0 for d in dims],
        name='phase', ndim=1, shape=(num_dims,),
    )
    qfac = _f64(mtrap.quantum_factor_per_noise_operator, name='quantum_factor_per_noise_operator', ndim=1)
    if len(qfac) != 2 * num_dims + 2:
        raise ValueError(
            f'Expected quantum_factor_per_noise_operator length {2 * num_dims + 2}, got {len(qfac)}'
        )
    noise_photons = float(qfac[1])
    n_bath = _f64(qfac[3::2], name='n_bath', ndim=1, shape=(num_dims,))
    g_mech = _f64(mtrap.mechanical_coupling_matrix, name='g_mech', ndim=2, shape=(num_dims, num_dims))
    cavity = mtrap.cavity
    delta, kappa, theta_hom = _f64([cavity.Δ_eff, cavity.κ, cavity.θhom], name='cavity [Δ_eff, κ, θhom]', ndim=1)
    return num_dims, delta, kappa, theta_hom, noise_photons, omega_m, gamma_m, g_light, phase, n_bath, g_mech


def cavity_spectra_raw(
    *,
    delta: float,
    kappa: float,
    theta_hom: float,
    noise_photons: float,
    omega_m,
    gamma_m,
    g_light,
    phase,
    n_bath,
    g_mech,
    omega_grid,
    method: str = 'lam',
    lib_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """
    Low-level cavity spectra call accepting raw SI/rad-s NumPy arrays.

    Returns a dict of the grid `omega` [rad/s], the output spectra `homodyne` and `heterodyne`, the
    `position_psd` of all dimensions, shape (frequencies, dimensions), in units of the zero-point
    motion, and `x1y1_re`, the real part of the cross-spectrum of the first two dimensions, whatever
    they are (zero for a single dimension).
    """
    (
        num_dims, omega_m_a, gamma_m_a, g_light_a, phase_a, n_bath_a, g_mech_a,
    ) = _validate_cavity_arrays(omega_m, gamma_m, g_light, phase, n_bath, g_mech)
    _f64([delta, kappa, theta_hom, noise_photons], name='[delta, kappa, theta_hom, noise_photons]', ndim=1)
    omega_a = _f64(omega_grid, name='omega_grid', ndim=1)
    n_omega = len(omega_a)

    if method not in ('lam', 'hybrid', 'hybridisation'):
        raise ValueError(f'Unknown cavity method {method!r}; expected "lam" or "hybrid"')

    if n_omega == 0:
        return {
            'omega': omega_a,
            'homodyne': np.empty(0, dtype=np.float64),
            'heterodyne': np.empty(0, dtype=np.float64),
            'position_psd': np.empty((0, num_dims), dtype=np.float64),
            'x1y1_re': np.empty(0, dtype=np.float64),
        }

    lib = load_library(lib_path)
    S_hh = np.empty(n_omega, dtype=np.float64)
    S_het = np.empty(n_omega, dtype=np.float64)
    S_pos = np.empty((n_omega, num_dims), dtype=np.float64)
    S_x1y1_re = np.empty(n_omega, dtype=np.float64)
    info = ctypes.c_int(0)

    fn = lib.levisim_cavity_lam_spectra if method == 'lam' else lib.levisim_cavity_hybrid_spectra

    fn(
        int(num_dims), float(delta), float(kappa), float(theta_hom), float(noise_photons),
        _ptr(omega_m_a), _ptr(gamma_m_a), _ptr(g_light_a), _ptr(phase_a), _ptr(n_bath_a), _ptr(g_mech_a),
        int(n_omega), _ptr(omega_a), _ptr(S_hh), _ptr(S_het), _ptr(S_pos), _ptr(S_x1y1_re),
        ctypes.byref(info),
    )
    if info.value != 0:
        raise RuntimeError(f'LAPACK ZGESV failed with INFO = {info.value}')

    return {
        'omega': omega_a,
        'homodyne': S_hh,
        'heterodyne': S_het,
        'position_psd': S_pos,
        'x1y1_re': S_x1y1_re,
    }


def cavity_spectra(
    mtrap,
    *,
    method: str = 'lam',
    omega_grid=None,
    lib_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """
    Computes optical (homodyne, heterodyne) and motional (all position PSDs, Re S_x1y1)
    spectra for a `levisim.multiphysics.multitrap.MultiTrap` in Fortran.

    Returns the dict of `cavity_spectra_raw`; `x1y1_re` is in it only if the first two dimensions of
    `mtrap` are x1 and y1 (`MultiTrap.position_cross_spectrum` gives the cross-spectrum of any two).

    Applies `mtrap.at_detected_port(...)` to the homodyne and heterodyne output spectra so
    lossy / multi-port cavities match `MultiTrap` exactly. Raises `NotImplementedError` for
    `MultiTrap(brownian_bath=True)`.
    """
    (
        _, delta, kappa, theta_hom, noise_photons,
        omega_m, gamma_m, g_light, phase, n_bath, g_mech,
    ) = _extract_multitrap_arrays(mtrap)
    grid = mtrap.ω_range if omega_grid is None else omega_grid
    result = cavity_spectra_raw(
        delta=delta, kappa=kappa, theta_hom=theta_hom, noise_photons=noise_photons,
        omega_m=omega_m, gamma_m=gamma_m, g_light=g_light, phase=phase, n_bath=n_bath,
        g_mech=g_mech, omega_grid=grid, method=method, lib_path=lib_path,
    )
    if hasattr(mtrap, 'at_detected_port'):
        result['homodyne'] = np.asarray(mtrap.at_detected_port(result['homodyne']), dtype=np.float64)
        result['heterodyne'] = np.asarray(mtrap.at_detected_port(result['heterodyne']), dtype=np.float64)
    if sorted(list(mtrap.dimensions)[:2]) != ['x1', 'y1']:
        del result['x1y1_re']
    return result


def cavity_drift_eigenvalues(mtrap, *, lib_path: str | Path | None = None) -> np.ndarray:
    """Computes complex drift-matrix eigenvalues of a `MultiTrap` via LAPACK ZGEEV."""
    (
        num_dims, delta, kappa, theta_hom, noise_photons,
        omega_m, gamma_m, g_light, phase, n_bath, g_mech,
    ) = _extract_multitrap_arrays(mtrap)
    lib = load_library(lib_path)

    num_ops = 2 * num_dims + 2
    eig_re = np.empty(num_ops, dtype=np.float64)
    eig_im = np.empty(num_ops, dtype=np.float64)
    info = ctypes.c_int(0)

    lib.levisim_cavity_drift_eigenvalues(
        int(num_dims), float(delta), float(kappa), float(theta_hom), float(noise_photons),
        _ptr(omega_m), _ptr(gamma_m), _ptr(g_light), _ptr(phase), _ptr(n_bath), _ptr(g_mech),
        _ptr(eig_re), _ptr(eig_im), ctypes.byref(info),
    )
    if info.value != 0:
        raise RuntimeError(f'LAPACK ZGEEV failed with INFO = {info.value}')
    return eig_re + 1j * eig_im
