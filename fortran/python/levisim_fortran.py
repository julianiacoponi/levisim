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


def _f64(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_c_double_p)


# ---------------------------------------------------------------------------
# Free-space stochastic Runge-Kutta simulation
# ---------------------------------------------------------------------------

def free_space_params_vector(trap) -> np.ndarray:
    """Packs a `levisim.physics.trap.Trap` into the 17-element parameter vector expected by Fortran."""
    p = np.zeros(17, dtype=np.float64)
    p[0] = trap.bead.m
    p[1:4] = trap.Γx, trap.Γy, trap.Γz
    if trap.override_Ω_dict:
        p[4] = 1.0
        p[5:8] = trap.override_Ω_dict['x'], trap.override_Ω_dict['y'], trap.override_Ω_dict['z']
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
    lib = load_library(lib_path)
    X0_a = _f64(X0)
    p_a = _f64(p_vec)
    G_a = _f64(G)
    S_a = _f64(S)
    num_noises = G_a.shape[1]
    X_out = np.empty((num_steps + 1, 6), dtype=np.float64)

    if normals is not None:
        n_a = _f64(normals)
        if n_a.shape != (num_steps, 4, num_noises):
            raise ValueError(f'Expected normals shape {(num_steps, 4, num_noises)}, got {n_a.shape}')
        lib.levisim_free_space_rk4_noise(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            float(dt), int(num_steps), _ptr(n_a), _ptr(X_out),
        )
    else:
        lib.levisim_free_space_rk4(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            float(dt), int(num_steps), int(seed), _ptr(X_out),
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
    lib = load_library(lib_path)
    X0_a = _f64(X0)
    p_a = _f64(p_vec)
    G_a = _f64(G)
    S_a = _f64(S)
    num_noises = G_a.shape[1]
    X_out = np.empty((num_steps + 1, 6), dtype=np.float64)

    if normals is not None:
        n_a = _f64(normals)
        if n_a.shape != (num_steps, num_noises):
            raise ValueError(f'Expected normals shape {(num_steps, num_noises)}, got {n_a.shape}')
        lib.levisim_free_space_heun_noise(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            float(dt), int(num_steps), _ptr(n_a), _ptr(X_out),
        )
    else:
        lib.levisim_free_space_heun(
            _ptr(X0_a), _ptr(p_a), num_noises, _ptr(G_a), _ptr(S_a),
            float(dt), int(num_steps), int(seed), _ptr(X_out),
        )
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
        Free-space trap configuration (Gaussian tweezer or harmonic override, damping, directed force).
    num_steps : int
        Number of integration steps.
    dt : float
        Time step [s].
    X0 : array-like, optional
        Initial state `[x, y, z, px, py, pz]`. Defaults to zeros.
    method : {'vector_4', 'rk4', 'vector_2', 'heun'}
        Stochastic integrator (`'vector_4'` / `'rk4'` for Kasdin RK4, `'vector_2'` / `'heun'` for Heun).
    seed : int
        64-bit seed for Fortran's built-in xoshiro256** PRNG (ignored if `normals` is provided).
    normals : ndarray, optional
        Pre-generated standard normal variates for exact trajectory comparison with NumPy/Numba.
    """
    p_vec = free_space_params_vector(trap)
    X0_arr = np.zeros(6, dtype=np.float64) if X0 is None else _f64(X0)

    # Noise matrix G (6 x 4): 3 independent thermal noises + 1 directed force noise
    G = np.zeros((6, 4), dtype=np.float64)
    G[3, 0] = 1.0
    G[4, 1] = 1.0
    G[5, 2] = 1.0
    G[3, 3] = np.cos(trap.ψ)
    G[4, 3] = np.sin(trap.ψ)

    # Two-sided spectral densities matching FreeSpaceSimulation (`S = [fth^2, fth^2, fth^2, (beta*fth)^2]`)
    S_th = trap.fth**2
    S_dir = (trap.β * trap.fth)**2
    S = np.array([S_th, S_th, S_th, S_dir], dtype=np.float64)

    if method in ('vector_4', 'rk4'):
        return free_space_rk4(X0_arr, p_vec, G, S, dt, num_steps, seed=seed, normals=normals, lib_path=lib_path)
    if method in ('vector_2', 'heun'):
        return free_space_heun(X0_arr, p_vec, G, S, dt, num_steps, seed=seed, normals=normals, lib_path=lib_path)
    raise ValueError(f'Unknown method {method!r}; expected "vector_4"/"rk4" or "vector_2"/"heun"')


# ---------------------------------------------------------------------------
# Analytic cavity spectra (LAM & Numerical Hybridisation) + drift eigenvalues
# ---------------------------------------------------------------------------

def _extract_multitrap_arrays(mtrap):
    dims = list(mtrap.dimensions.values())
    num_dims = len(dims)
    omega_m = _f64([d.Ω for d in dims])
    gamma_m = _f64([d.Γ for d in dims])
    g_light = _f64([d.g for d in dims])
    phase = _f64([d.φ for d in dims])
    qfac = np.asarray(mtrap.quantum_factor_per_noise_operator, dtype=np.float64)
    noise_photons = float(qfac[1])
    n_bath = _f64(qfac[3::2])
    g_mech = _f64(mtrap.mechanical_coupling_matrix)
    delta = float(mtrap.cavity.Δ_eff)
    kappa = float(mtrap.cavity.κ)
    theta_hom = float(mtrap.cavity.θhom)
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
    """Low-level cavity spectra call accepting raw SI/rad-s NumPy arrays."""
    lib = load_library(lib_path)
    omega_m_a = _f64(omega_m)
    gamma_m_a = _f64(gamma_m)
    g_light_a = _f64(g_light)
    phase_a = _f64(phase)
    n_bath_a = _f64(n_bath)
    g_mech_a = _f64(g_mech)
    omega_a = _f64(omega_grid)

    num_dims = len(omega_m_a)
    n_omega = len(omega_a)

    S_hh = np.empty(n_omega, dtype=np.float64)
    S_het = np.empty(n_omega, dtype=np.float64)
    S_pos = np.empty((n_omega, num_dims), dtype=np.float64)
    S_x1y1_re = np.empty(n_omega, dtype=np.float64)
    info = ctypes.c_int(0)

    if method == 'lam':
        fn = lib.levisim_cavity_lam_spectra
    elif method in ('hybrid', 'hybridisation'):
        fn = lib.levisim_cavity_hybrid_spectra
    else:
        raise ValueError(f'Unknown cavity method {method!r}; expected "lam" or "hybrid"')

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
    """
    (
        _, delta, kappa, theta_hom, noise_photons,
        omega_m, gamma_m, g_light, phase, n_bath, g_mech,
    ) = _extract_multitrap_arrays(mtrap)
    grid = mtrap.ω_range if omega_grid is None else omega_grid
    return cavity_spectra_raw(
        delta=delta, kappa=kappa, theta_hom=theta_hom, noise_photons=noise_photons,
        omega_m=omega_m, gamma_m=gamma_m, g_light=g_light, phase=phase, n_bath=n_bath,
        g_mech=g_mech, omega_grid=grid, method=method, lib_path=lib_path,
    )


def cavity_drift_eigenvalues(mtrap, *, lib_path: str | Path | None = None) -> np.ndarray:
    """Computes complex drift-matrix eigenvalues of a `MultiTrap` via LAPACK ZGEEV."""
    lib = load_library(lib_path)
    (
        num_dims, delta, kappa, theta_hom, noise_photons,
        omega_m, gamma_m, g_light, phase, n_bath, g_mech,
    ) = _extract_multitrap_arrays(mtrap)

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
