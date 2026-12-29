"""
Local HTTP server and JSON API for the interactive ``levisim`` Three.js web labs.

Launch from the command line via::

    levisim-labs                          # serves on http://127.0.0.1:8765 and opens browser
    levisim-labs --port 8080 --no-open    # serve without opening a browser tab
    levisim-labs --lab tweezer            # open directly to the free-space tweezer lab

Only the Python standard library is used for HTTP serving; physics calculations
delegate directly to ``levisim.physics`` and ``levisim.analysis``.
"""

from __future__ import annotations

import argparse
import http.server
import json
import mimetypes
import os
import sys
import urllib.parse
import webbrowser
from pathlib import Path

import numpy as np

from levisim.core.constants import kB
from levisim.core.logger import logger
from levisim.core.units import Hz, cm, degrees, kHz, mbar, mW, nm, μm, μs

__all__ = [
    'STATIC_DIR',
    'THREE_CDN_PREFIX',
    'compute_tweezer_spectra',
    'compute_cavity_spectra',
    'compute_paul_spectra',
    'compute_magnetic_spectra',
    'compute_two_tone_state',
    'compute_dark_focus_state',
    'run_tweezer_simulation',
    'dispatch_request',
    'create_server',
    'serve',
    'main',
]

STATIC_DIR = Path(__file__).resolve().parent / 'static'
THREE_CDN_PREFIX = 'https://cdn.jsdelivr.net/npm/three@0.188.0/'

# Explicit MIME types so ES modules load reliably across platforms
MIME_OVERRIDES = {
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.html': 'text/html; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.ico': 'image/x-icon',
    '.jpg': 'image/jpeg',
    '.webp': 'image/webp',
}


def _float_param(params: dict, key: str, default: float, *, min_value: float | None = None, max_value: float | None = None) -> float:
    """Extracts and validates a finite floating-point parameter from a request dict."""
    raw = params.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        msg = f'parameter {key!r} must be a number, got {raw!r}'
        logger.error(msg)
        raise ValueError(msg) from exc
    if not np.isfinite(value):
        msg = f'parameter {key!r} must be finite, got {value}'
        logger.error(msg)
        raise ValueError(msg)
    if min_value is not None and value < min_value:
        msg = f'parameter {key!r} must be >= {min_value}, got {value}'
        logger.error(msg)
        raise ValueError(msg)
    if max_value is not None and value > max_value:
        msg = f'parameter {key!r} must be <= {max_value}, got {value}'
        logger.error(msg)
        raise ValueError(msg)
    return value


def _float_list_param(params: dict, key: str) -> list[float] | None:
    """
    Extracts an optional list of finite numbers from a request dict.

    Returns ``None`` when the key is absent or ``None``; raises ``ValueError`` (HTTP 400) when the
    value is not a list or any entry is not a finite number (e.g. JSON ``null``).
    """
    raw = params.get(key)
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        msg = f'parameter {key!r} must be a list of numbers, got {raw!r}'
        logger.error(msg)
        raise ValueError(msg)
    values = []
    for i, item in enumerate(raw):
        if isinstance(item, bool):
            item_value = None
        else:
            try:
                item_value = float(item)
            except (TypeError, ValueError):
                item_value = None
        if item_value is None or not np.isfinite(item_value):
            msg = f'parameter {key!r}[{i}] must be a finite number, got {item!r}'
            logger.error(msg)
            raise ValueError(msg)
        values.append(item_value)
    return values


def _build_trap_from_params(params: dict):
    """Builds a ``levisim.physics.trap.Trap`` from user-facing web parameters."""
    from levisim.physics.bead import Bead
    from levisim.physics.gas import Gas
    from levisim.physics.trap import Trap
    from levisim.physics.tweezer import Tweezer

    power_mW = _float_param(params, 'power_mW', 485.0, min_value=1.0, max_value=5000.0)
    wavelength_nm = _float_param(params, 'wavelength_nm', 1064.0, min_value=300.0, max_value=3000.0)
    wx0_um = _float_param(params, 'wx0_um', 0.9276, min_value=0.25, max_value=5.0)
    wy0_um = _float_param(params, 'wy0_um', 1.0679, min_value=0.25, max_value=5.0)

    radius_nm = _float_param(params, 'radius_nm', 60.1, min_value=10.0, max_value=300.0)
    density = _float_param(params, 'density', 1850.0, min_value=200.0, max_value=20000.0)
    use_malitson = bool(params.get('use_malitson', False))

    pressure_mbar = _float_param(params, 'pressure_mbar', 4e-3, min_value=1e-9, max_value=100.0)
    temperature_K = _float_param(params, 'temperature_K', 300.0, min_value=1.0, max_value=1000.0)

    gamma_fbx_kHz = _float_param(params, 'gamma_fbx_kHz', 2.1, min_value=0.0, max_value=50.0)
    gamma_fby_kHz = _float_param(params, 'gamma_fby_kHz', 2.5, min_value=0.0, max_value=50.0)
    gamma_fbz_kHz = _float_param(params, 'gamma_fbz_kHz', 0.2, min_value=0.0, max_value=20.0)

    beta = _float_param(params, 'beta', float(np.sqrt(2.0)), min_value=0.0, max_value=20.0)
    psi_deg = _float_param(params, 'psi_deg', 45.0, min_value=-180.0, max_value=180.0)
    photon_recoil = bool(params.get('photon_recoil', False))

    tweezer = Tweezer(
        Power=power_mW * mW,
        λ=wavelength_nm * nm,
        wx0=wx0_um * μm,
        wy0=wy0_um * μm,
    )
    bead_kwargs = dict(r=radius_nm * nm, ρ=density, λ=wavelength_nm * nm)
    if use_malitson:
        bead_kwargs['permittivity_model'] = 'Malitson'
    else:
        bead_kwargs['εr'] = _float_param(params, 'eps_r', 1.98, min_value=1.05, max_value=12.0)
    bead = Bead(**bead_kwargs)
    gas = Gas(P=pressure_mbar * mbar, T=temperature_K)

    trap = Trap(
        tweezer=tweezer,
        bead=bead,
        gas=gas,
        Γ_fbx=gamma_fbx_kHz * kHz,
        Γ_fby=gamma_fby_kHz * kHz,
        Γ_fbz=gamma_fbz_kHz * kHz,
        β=beta,
        ψ=psi_deg * degrees,
        photon_recoil=photon_recoil,
    )
    return trap


def _tweezer_equilibrium(trap) -> tuple[float | None, dict]:
    """
    Position ``z_eq`` [m] of the bead on the beam axis and its angular frequencies ``{'x': Ωx, ...}`` [rad/s] there;
    ``None`` and zeros if the scattering force pushes the bead out of the trap
    """
    if not trap.photon_recoil:
        return 0.0, trap.Ωj
    try:
        z_eq, Ωj = float(trap.z_eq_exact), trap.Ωj_at_z_eq
    except ValueError:
        return None, dict.fromkeys('xyz', 0.0)
    return (z_eq, Ωj) if min(Ωj.values()) > 0 else (None, dict.fromkeys('xyz', 0.0))


def _recoil_noise_at(trap, z: float) -> np.ndarray:
    """
    Two-sided 3×3 recoil force noise of the bead at ``z`` on the beam axis: ``Tweezer.noise``, given for a bead at the
    focus, times the intensity at ``z`` relative to the focus
    [N²/Hz]
    """
    return np.asarray(trap.tweezer.noise(trap.bead), dtype=float) / (1.0 + (z / trap.tweezer.zR) ** 2)


def _escape_energy(trap, z_eq: float) -> float:
    """
    Energy that a bead at ``z_eq`` needs to leave the trap: the depth of the potential well or, with photon recoil, the
    lower barrier on the side to which the light pushes
    [J]
    """
    if z_eq == 0.0:
        return trap.U_depth
    α, zR, kzR = complex(trap.α_eff), trap.tweezer.zR, trap.tweezer.k * trap.tweezer.zR

    def U(ζ):   # potential of the gradient and scattering forces on the beam axis, ζ = z/zR
        return -trap.tweezer.E0**2 / 4 * (α.real / (1 + ζ**2) + α.imag * ((2 * kzR - 1) * np.arctan(ζ) - ζ / (1 + ζ**2)))

    # the forces balance at two points with ζ1 ζ2 = 1 - 1/(k zR): the equilibrium and the top of the barrier
    ζ_eq = z_eq / zR
    return float(U((1 - 1 / kzR) / ζ_eq) - U(ζ_eq))


def compute_tweezer_spectra(params: dict) -> dict:
    """
    Computes live free-space tweezer motional and optical spectra using ``Trap``.

    Parameters
    ----------
    params : dict
        Physical parameters (laser power, waists, wavelength, bead radius,
        gas pressure and temperature, cold feedback damping, directed force
        strength/angle, detection floor, photon recoil flag, and frequency grid).

    Returns
    -------
    dict
        JSON-serialisable dictionary with frequency grid (kHz), one-sided
        motional PSDs ``Sxx``, ``Syy``, ``Szz`` [m²/Hz], co-/quad-spectra
        ``Cxy``, ``Qxy`` [m²/Hz], thermal baselines, balanced optical detector
        spectra in shot-noise units, and derived trap telemetry.
    """
    from levisim.analysis.spectral_density_theory import SpectralDensityTheory

    trap = _build_trap_from_params(params)
    detection_floor = _float_param(params, 'detection_floor', 1e-27, min_value=1e-32, max_value=1e-18)
    f_min_kHz = _float_param(params, 'f_min_kHz', 10.0, min_value=0.1, max_value=1000.0)
    f_max_kHz = _float_param(params, 'f_max_kHz', 220.0, min_value=1.0, max_value=2000.0)
    if f_max_kHz <= f_min_kHz:
        raise ValueError(f'f_max_kHz ({f_max_kHz}) must exceed f_min_kHz ({f_min_kHz})')
    num_points = int(_float_param(params, 'num_points', 360, min_value=32, max_value=2000))

    # When photon recoil is active, the frequencies are those at z_eq and the recoil adds its momentum diffusion there
    z_eq, omega_eff = _tweezer_equilibrium(trap)
    trapped = z_eq is not None
    S_rec_two = np.diag(_recoil_noise_at(trap, z_eq or 0.0)) if trap.photon_recoil else np.zeros(3)
    # (told that its tweezer adds no noise, `trap` does not warn that it leaves out the recoil, which is added here)
    trap.tweezer.noise, trap.tweezer.noise_in_simulation = (lambda bead: np.zeros((3, 3))), True
    theory = trap.theory
    if trap.photon_recoil and trapped:
        theory = SpectralDensityTheory(
            trap.bead.m,
            omega_eff['x'], omega_eff['y'], omega_eff['z'],
            trap.Γx, trap.Γy, trap.Γz,
            trap.fth, trap.β, trap.ψ,
        )

    Γ = {'x': trap.Γx, 'y': trap.Γy, 'z': trap.Γz}
    f_kHz = _resonance_grid(f_min_kHz, f_max_kHz, num_points, [(omega_eff[j] / kHz, Γ[j] / kHz) for j in Γ])
    ω = f_kHz * kHz

    S_rec_one = 2.0 * S_rec_two
    # coherence of the shared part of the forces on x and y, recoil included
    γxy = float(abs(theory.Sfψ) / np.sqrt((theory.Sffx + S_rec_one[0]) * (theory.Sffy + S_rec_one[1])))
    if trapped:
        Sxx_pure = theory.Sxx(ω) + np.abs(theory.χx(ω)) ** 2 * S_rec_one[0]
        Syy_pure = theory.Syy(ω) + np.abs(theory.χy(ω)) ** 2 * S_rec_one[1]
        Szz_pure = theory.Szz(ω) + np.abs(theory.χz(ω)) ** 2 * S_rec_one[2]
        Sxx = Sxx_pure + detection_floor
        Syy = Syy_pure + detection_floor
        Szz = Szz_pure + detection_floor
        Sxx_th = np.abs(theory.χx(ω)) ** 2 * theory.Sth
        Syy_th = np.abs(theory.χy(ω)) ** 2 * theory.Sth
        Cxy = theory.Cxy(ω)
        Qxy = theory.Qxy(ω)

        # Balanced forward-scattered optical detection spectra in shot-noise units (SNU)
        S_opt_x = 1.0 + Sxx_pure / detection_floor
        S_opt_y = 1.0 + Syy_pure / detection_floor
        S_opt_z = 1.0 + Szz_pure / detection_floor
    else:
        Sxx = np.full(len(ω), detection_floor, dtype=float)
        Syy = np.full(len(ω), detection_floor, dtype=float)
        Szz = np.full(len(ω), detection_floor, dtype=float)
        Sxx_th = np.zeros(len(ω), dtype=float)
        Syy_th = np.zeros(len(ω), dtype=float)
        Cxy = np.zeros(len(ω), dtype=float)
        Qxy = np.zeros(len(ω), dtype=float)
        S_opt_x = np.ones(len(ω), dtype=float)
        S_opt_y = np.ones(len(ω), dtype=float)
        S_opt_z = np.ones(len(ω), dtype=float)

    T_eff_base = trap.T_eff
    denom_kB = 2.0 * trap.bead.m * kB
    T_eff_x = float(T_eff_base['x'] + S_rec_two[0] / (denom_kB * trap.Γx)) if trap.Γx > 0 else float('nan')
    T_eff_y = float(T_eff_base['y'] + S_rec_two[1] / (denom_kB * trap.Γy)) if trap.Γy > 0 else float('nan')
    T_eff_z = float(T_eff_base['z'] + S_rec_two[2] / (denom_kB * trap.Γz)) if trap.Γz > 0 else float('nan')

    depth_kT = _escape_energy(trap, z_eq) / (kB * max(T_eff_x, T_eff_y, T_eff_z)) if trapped else None

    recoil_rates = trap.photon_recoil_heating_rates
    # One-sided imprecision SQL: G_xx^imp * G_FF^ba >= ħ^2 => G_xx^imp,SQL = x_zpf^2 / (2 Γ_rec)
    S_imp_sql_x = float(trap.x_zpf ** 2 / (2.0 * recoil_rates['x'])) if recoil_rates['x'] > 0 else 0.0

    return {
        'engine': 'python-levisim',
        'f_kHz': f_kHz.tolist(),
        'Sxx': Sxx.tolist(),
        'Syy': Syy.tolist(),
        'Szz': Szz.tolist(),
        'Sxx_th': Sxx_th.tolist(),
        'Syy_th': Syy_th.tolist(),
        'Cxy': Cxy.tolist(),
        'Qxy': Qxy.tolist(),
        'S_opt_x': S_opt_x.tolist(),
        'S_opt_y': S_opt_y.tolist(),
        'S_opt_z': S_opt_z.tolist(),
        'detection_floor': detection_floor,
        'telemetry': {
            'trapped': trapped,
            'fx_kHz': float(omega_eff['x'] / kHz),
            'fy_kHz': float(omega_eff['y'] / kHz),
            'fz_kHz': float(omega_eff['z'] / kHz),
            'gamma_th_Hz': float(trap.Γth / Hz),
            'gamma_x_kHz': float(trap.Γx / kHz),
            'gamma_y_kHz': float(trap.Γy / kHz),
            'gamma_z_kHz': float(trap.Γz / kHz),
            'T_eff_x_K': T_eff_x,
            'T_eff_y_K': T_eff_y,
            'T_eff_z_K': T_eff_z,
            'depth_kT': depth_kT,
            'coherence_xy': γxy,
            'z_eq_nm': float(z_eq / nm) if trapped else None,
            'z_eq_linear_nm': float(trap.z_eq / nm),
            'mass_fg': float(trap.bead.m * 1e18),
            'x_zpf_pm': float(trap.x_zpf * 1e12),
            'recoil_x_kHz': float(recoil_rates['x'] / kHz),
            'S_imp_sql_x': S_imp_sql_x,
        },
    }


def _stationary_state(trap, z_eq: float, Ωj: dict, S_recoil: np.ndarray, seed: int) -> np.ndarray:
    """
    A state [x, y, z, p_x, p_y, p_z] [m, kg·m/s] drawn from the stationary distribution of the motion about ``z_eq``
    under the gas, the directed force and the recoil noise ``S_recoil`` (3×3, two-sided) [N²/Hz]
    """
    from scipy.linalg import solve_continuous_lyapunov

    Ω, zero = np.array([Ωj[axis] for axis in 'xyz']), np.zeros((3, 3))
    direction = np.array([np.cos(trap.ψ), np.sin(trap.ψ), 0.0])
    S = np.diag([trap.Sth_j[axis] for axis in 'xyz']) + trap.Sdir * np.outer(direction, direction) + S_recoil
    # the state (Ωj·qj, pj/m), in which every entry is a velocity
    drift = np.block([[zero, np.diag(Ω)], [-np.diag(Ω), -np.diag([trap.Γx, trap.Γy, trap.Γz])]])
    diffusion = np.block([[zero, zero], [zero, S / trap.bead.m**2]])
    covariance = solve_continuous_lyapunov(drift, -diffusion)
    state = np.random.default_rng([seed, 1]).multivariate_normal(np.zeros(6), covariance)
    return np.concatenate([state[:3] / Ω + [0.0, 0.0, z_eq], trap.bead.m * state[3:]])


def run_tweezer_simulation(params: dict) -> dict:
    """
    Runs a short stochastic BAOAB ``FreeSpaceSimulation`` and returns Bartlett spectral estimates.

    The bead starts in the stationary state of its trap (at ``z_eq`` with photon recoil, whose heating is then
    included), so that the estimates scatter about the spectra of ``compute_tweezer_spectra``. The scatter of the area
    of a line is about ``√(2/ΓT)`` for a run of length T: a run lasts 12 ms, or 80 ms if ``Γ·12 ms < 30`` on x or y.

    Parameters
    ----------
    params : dict
        Free-space trap parameters plus optional ``num_samples`` (the length of the run in steps of 0.2 μs; a trap
        with Ω > 1 rad/μs takes shorter steps, ``0.2/Ω``), ``num_segments`` and ``seed``.

    Returns
    -------
    dict
        Estimated frequency bins (kHz) and one-sided ``Sxx``, ``Syy`` and ``Cxy`` arrays, with the length of the run
        and the longest damping time ``1/Γ`` of x and y (ms).
    """
    from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
    from levisim.simulation import FreeSpaceSimulation

    trap = _build_trap_from_params(params)
    detection_floor = _float_param(params, 'detection_floor', 1e-27, min_value=1e-32, max_value=1e-18)
    Γ_min = min(trap.Γx, trap.Γy)
    default_samples = 60_000 if Γ_min * 60_000 * 0.2 * μs >= 30 else 400_000
    num_samples = int(_float_param(params, 'num_samples', default_samples, min_value=4_000, max_value=400_000))
    num_segments = int(_float_param(params, 'num_segments', 12, min_value=2, max_value=80))
    seed = int(_float_param(params, 'seed', 2026, min_value=0, max_value=1_000_000))
    f_min_kHz = _float_param(params, 'f_min_kHz', 10.0, min_value=0.1, max_value=1000.0)
    f_max_kHz = _float_param(params, 'f_max_kHz', 220.0, min_value=1.0, max_value=2000.0)
    if f_max_kHz <= f_min_kHz:
        raise ValueError(f'f_max_kHz ({f_max_kHz}) must exceed f_min_kHz ({f_min_kHz})')

    z_eq, Ωj = _tweezer_equilibrium(trap)
    if z_eq is None:
        raise ValueError('nothing to simulate: the scattering force pushes the bead out of the trap')
    # FreeSpaceSimulation leaves the recoil heating out unless told otherwise; here it is that of the bead at z_eq, or
    # none if it is switched off in the lab
    S_recoil = _recoil_noise_at(trap, z_eq) if trap.photon_recoil else np.zeros((3, 3))
    trap.tweezer.noise, trap.tweezer.noise_in_simulation = (lambda bead: S_recoil), True

    # BAOAB shifts a line by (ΩΔt)²/24: steps of at most 0.2/Ω keep that below 0.2 %
    Δt = min(0.2 * μs, 0.2 / max(Ωj.values()))
    sim = FreeSpaceSimulation(
        trap=trap,
        num_samples=min(400_000, round(num_samples * 0.2 * μs / Δt)),
        Δt=Δt,
        X0=_stationary_state(trap, z_eq, Ωj, S_recoil, seed),
        RK_method='baoab',
        seed=seed,
        detection_floor=detection_floor,
    )
    est_xx, est_yy, est_xy = (
        SpectralDensityEstimate(sim, axes, num_segments=num_segments, window='hann', fit=False)
        for axes in ('xx', 'yy', 'xy')
    )

    freq_kHz = np.asarray(est_xx.freq_range, dtype=float) / 1e3
    mask = (freq_kHz >= f_min_kHz) & (freq_kHz <= f_max_kHz)

    return {
        'engine': 'python-levisim-baoab',
        'f_kHz': freq_kHz[mask].tolist(),
        'Sxx': np.real(np.asarray(est_xx.values, dtype=complex))[mask].tolist(),
        'Syy': np.real(np.asarray(est_yy.values, dtype=complex))[mask].tolist(),
        'Cxy': np.real(np.asarray(est_xy.values, dtype=complex))[mask].tolist(),
        'duration_ms': 1e3 * sim.num_samples * Δt,
        'damping_time_ms': 1e3 / Γ_min,
    }


# Both the browser engine (cavity_physics.js) and the live server use MultiTrap's levisim 1.0
# defaults (static cavity shifts, complex tweezer phases in the static cavity drive, cavity
# dispersive coupling, cavity transverse envelope, and effective polarisability).
WEB_LAB_MULTITRAP_KWARGS = {
    'static_cavity_shifts': True,
    'static_cavity_phases': True,
    'cavity_dispersive_coupling': True,
    'cavity_envelope': True,
    'cavity_effective_polarisability': True,
    # the lab's traps have two axes by design
    'dropped_axis_warning': False,
}


def _x_like_mode_angle(mtrap) -> float:
    """
    Angle from the tweezer's x axis to the line along which particle 1 moves in its x-like normal mode: the
    eigenvector of the drift matrix with the largest weight on x1. The line is the long axis of the ellipse that the
    mode draws in the x-y plane. The same as ``xLikeModeAngle`` in ``cavity_physics.js``
    [radians]
    """
    # columns of unit length; the rows are a, a†, b_x1, b_x1†, b_y1, b_y1†, …
    vectors = np.linalg.eig(mtrap.drift_matrix)[1]
    mode = vectors[:, np.argmax(np.sum(np.abs(vectors[2:4])**2, axis=0))]
    # the zero-point fluctuations of the two motions are ∝ 1/√Ω
    x = (mode[2] + mode[3]) / np.sqrt(mtrap.dimensions['x1'].Ω)
    y = (mode[4] + mode[5]) / np.sqrt(mtrap.dimensions['y1'].Ω)
    return float(0.5 * np.arctan2(2 * np.real(np.conj(x) * y), abs(x)**2 - abs(y)**2))


def compute_cavity_spectra(params: dict) -> dict:
    """
    Computes live coherent-scattering cavity optical and motional spectra via ``MultiTrap``.

    Parameters
    ----------
    params : dict
        Physical or mode-comb cavity parameters: ``mode`` (``'physical'`` or ``'comb'``),
        ``num_traps``, ``delta_kHz``, ``finesse``, ``L_cm``, ``waist_um``, ``theta_hom_deg``,
        ``theta_tw_deg``, ``phi_sw_pi``, ``phi2_deg``, ``power_mW``, ``wavelength_nm``,
        ``radius_nm``, ``density`` (kg/m³), ``eps_r``, ``pressure_mbar``, ``temperature_K``, ``photon_recoil``, and grid
        (``num_points`` equidistant frequencies, plus points of its own for every mechanical line).

    Returns
    -------
    dict
        JSON-serialisable dictionary containing frequency grid (kHz), homodyne spectrum
        ``S_hh`` and heterodyne spectrum ``S_het`` (shot-noise units), hybridised position
        PSDs ``S_pos``, cross-spectrum ``S_x1y1_re``, drift eigenvalues, stability flags,
        and cavity/coupling telemetry. ``static_unstable_axes`` names the axes, modelled or not,
        along which the static cavity field pushes a particle out of its trap; there is then no
        ``max_growth_rate``.

    Raises
    ------
    ValueError
        If that happens along a modelled axis, which has no spectrum then.
    """
    from levisim.multiphysics.enums import QuantumLinearTheoryMethod
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.physics.bead import Bead
    from levisim.physics.tweezer import Tweezer

    mode = str(params.get('mode', 'physical')).lower()
    if mode not in ('physical', 'comb'):
        raise ValueError(f'mode must be "physical" or "comb", got {mode!r}')

    num_traps = int(_float_param(params, 'num_traps', 2, min_value=1, max_value=8))
    axes_per_trap = int(_float_param(params, 'axes_per_trap', 2, min_value=1, max_value=3))
    delta_kHz = _float_param(params, 'delta_kHz', -450.0, min_value=-2000.0, max_value=1000.0)
    finesse = _float_param(params, 'finesse', 40_000.0, min_value=1_000.0, max_value=500_000.0)
    L_cm = _float_param(params, 'L_cm', 0.96, min_value=0.1, max_value=10.0)
    waist_um = _float_param(params, 'waist_um', 61.0, min_value=10.0, max_value=300.0)
    theta_hom_deg = _float_param(params, 'theta_hom_deg', 45.0, min_value=-180.0, max_value=180.0)
    phi2_deg = _float_param(params, 'phi2_deg', 30.0, min_value=-180.0, max_value=360.0)
    phi_deg_list = _float_list_param(params, 'phi_deg_list')
    theta_deg_list = _float_list_param(params, 'theta_deg_list')
    auto_freq = bool(params.get('auto_freq', False))

    pressure_mbar = _float_param(params, 'pressure_mbar', 1e-6, min_value=1e-10, max_value=1.0)
    temperature_K = _float_param(params, 'temperature_K', 300.0, min_value=1.0, max_value=1000.0)

    f_min_kHz = _float_param(params, 'f_min_kHz', 122.0, min_value=1.0, max_value=1500.0)
    f_max_kHz = _float_param(params, 'f_max_kHz', 166.0, min_value=2.0, max_value=2000.0)
    if f_max_kHz <= f_min_kHz:
        raise ValueError(f'f_max_kHz ({f_max_kHz}) must exceed f_min_kHz ({f_min_kHz})')
    num_points = int(_float_param(params, 'num_points', 300, min_value=32, max_value=1500))

    gas_kwargs = dict(P=pressure_mbar * mbar, T=temperature_K)
    cavity_kwargs = dict(
        Δ=delta_kHz * kHz,
        L=L_cm * cm,
        w=waist_um * μm,
        Finesse=finesse,
        θhom=theta_hom_deg * degrees,
    )

    if mode == 'comb':
        comb_mid_kHz = _float_param(params, 'comb_mid_kHz', 300.0, min_value=20.0, max_value=1000.0)
        comb_span_kHz = _float_param(params, 'comb_span_kHz', 100.0, min_value=1.0, max_value=500.0)
        comb_g_kHz = _float_param(params, 'comb_g_kHz', -40.0, min_value=-200.0, max_value=200.0)
        if isinstance(phi_deg_list, list) and len(phi_deg_list) >= num_traps:
            φn_dict = {n: float(phi_deg_list[n - 1]) * degrees for n in range(1, num_traps + 1)}
        else:
            φn_dict = {n: (phi2_deg * degrees if n == 2 else 0.0) for n in range(1, num_traps + 1)}
        toy_kw = dict(
            Ω_model='equal spacing',
            Ω_mid=comb_mid_kHz * kHz,
            Ω_span=comb_span_kHz * kHz,
            toy_gx=comb_g_kHz * kHz,
            toy_gy=comb_g_kHz * kHz,
            toy_gz=comb_g_kHz * kHz,
            φn_dict=φn_dict,
        )
        mtrap = MultiTrap(
            num_traps=num_traps,
            Cartesian_axes_per_trap=axes_per_trap,
            gas_kwargs=gas_kwargs,
            cavity_kwargs=cavity_kwargs,
            toy_params=toy_kw,
        )
        static_unstable_axes = []
    else:
        theta_tw_deg = _float_param(params, 'theta_tw_deg', 45.0, min_value=0.0, max_value=90.0)
        phi_sw_pi = _float_param(params, 'phi_sw_pi', 0.5, min_value=0.0, max_value=1.0)
        power_mW = _float_param(params, 'power_mW', 485.0, min_value=10.0, max_value=3000.0)
        wavelength_nm = _float_param(params, 'wavelength_nm', 1064.0, min_value=400.0, max_value=2000.0)
        radius_nm = _float_param(params, 'radius_nm', 60.1, min_value=15.0, max_value=200.0)
        density = _float_param(params, 'density', 1850.0, min_value=200.0, max_value=20000.0)
        eps_r = _float_param(params, 'eps_r', 1.98, min_value=1.05, max_value=12.0)
        photon_recoil = bool(params.get('photon_recoil', True))

        builtin_waists = [
            (0.9276, 1.0679), (0.950, 1.050), (0.975, 1.025), (0.965, 1.015),
            (0.940, 1.020), (0.930, 1.010), (0.915, 1.055), (0.925, 1.045),
        ]
        # a preset may give the tweezers' own waists (the same for every tweezer)
        waists = params.get('tweezer_waists_um')
        if isinstance(waists, (list, tuple)) and len(waists) == 2:
            wx_um = _float_param({'w': waists[0]}, 'w', 0.93, min_value=0.3, max_value=5.0)
            wy_um = _float_param({'w': waists[1]}, 'w', 1.07, min_value=0.3, max_value=5.0)
            builtin_waists = [(wx_um, wy_um)] * len(builtin_waists)
        builtin_phases = [0.0, phi2_deg, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]

        tweezers = []
        for i in range(num_traps):
            th_i = float(theta_deg_list[i]) if isinstance(theta_deg_list, list) and i < len(theta_deg_list) else theta_tw_deg
            ph_i = float(phi_deg_list[i]) if isinstance(phi_deg_list, list) and i < len(phi_deg_list) else builtin_phases[i]
            tweezers.append(
                Tweezer(
                    Power=power_mW * mW,
                    λ=wavelength_nm * nm,
                    wx0=builtin_waists[i][0] * μm,
                    wy0=builtin_waists[i][1] * μm,
                    θ=th_i * degrees,
                    φ=ph_i * degrees,
                )
            )
        beads = [
            Bead(r=(radius_nm + 0.1 * i) * nm, ρ=density, εr=eps_r, Φ=phi_sw_pi * np.pi)
            for i in range(num_traps)
        ]
        mtrap = MultiTrap(
            num_traps=num_traps,
            Cartesian_axes_per_trap=axes_per_trap,
            tweezers=tweezers,
            beads=beads,
            gas_kwargs=gas_kwargs,
            cavity_kwargs=cavity_kwargs,
            photon_recoil=photon_recoil,
            **WEB_LAB_MULTITRAP_KWARGS,
        )
        # MultiTrap refuses a modelled motion without a restoring force; a particle is lost along the others as well
        static_unstable_axes = [
            axis for i, axis in enumerate('xyz')
            if any(1 + mtrap.static_cavity_hessians[trap.trap_index][i, i] / (trap.bead.m * trap.Ωj[axis]**2) <= 0
                   for trap in mtrap.traps)
        ]

    if auto_freq and mtrap.dimensions:
        freqs = [float(d.Ω / kHz) for d in mtrap.dimensions.values()]
        lo, hi = min(freqs), max(freqs)
        pad = max(14.0, (hi - lo) * 0.22)
        f_min_kHz = max(2.0, float(np.floor(lo - pad)))
        f_max_kHz = float(np.ceil(hi + pad))

    eigs = mtrap.drift_eigenvalues
    kappa = float(mtrap.cavity.κ)
    mech_eigs = [
        {'re': float(ev.real), 'im': float(ev.imag / kHz)}
        for ev in eigs
        if ev.imag >= -1e-6 and abs(ev.real) < 0.25 * kappa
    ]
    # each mode that oscillates gives a line at |Im λ|, which falls to half its height |Re λ| away from there
    lines = [(ev['im'], abs(ev['re']) / kHz) for ev in mech_eigs if abs(ev['re']) / kHz < ev['im']]
    f_kHz = _resonance_grid(f_min_kHz, f_max_kHz, num_points, lines)
    mtrap.ω_range = f_kHz * kHz

    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    S_hh, S_het = mtrap.homodyne_and_heterodyne_spectra(LAM)
    _, psd_dict = mtrap.all_position_power_spectra(LAM, zpf_scaled=True)
    if 'x1' in mtrap.dimensions and 'y1' in mtrap.dimensions:
        S_x1y1 = mtrap.position_cross_spectrum('x1', 'y1', LAM, zpf_scaled=True).real
    else:
        S_x1y1 = np.zeros_like(f_kHz)

    dim_x1 = mtrap.dimensions['x1']
    dim_y1 = mtrap.dimensions.get('y1')
    Delta = float(mtrap.cavity.Δ)
    Delta_eff = float(mtrap.cavity.Δ_eff)
    # the rotations of the modes that each of the two x1-y1 couplings g alone would cause, tan 2Θ = -2g/(Ωx - Ωy), and
    # that of the x-like mode of the drift matrix (Pontin 2023)
    if dim_y1 is not None:
        dOmega = float(dim_x1.Ω - dim_y1.Ω)
        w_bar = 0.5 * float(dim_x1.Ω + dim_y1.Ω)
        half_k = 0.5 * kappa
        Gx, Gy = complex(dim_x1.G), complex(dim_y1.G)
        c_eff = -1j * (
            -np.conj(Gx) * Gy / (half_k - 1j * (w_bar + Delta_eff))
            + Gx * np.conj(Gy) / (half_k - 1j * (w_bar - Delta_eff))
        )
        g_dyn = float(np.real(c_eff))
        g_cs = float(dim_x1.gxy)
        dyn_angle_deg, cs_angle_deg = (
            float(0.5 * np.arctan2(-2.0 * g * (-1.0 if dOmega < 0 else 1.0), abs(dOmega)) / degrees) for g in (g_dyn, g_cs)
        )
        mode_angle_deg = _x_like_mode_angle(mtrap) / degrees
    else:
        dyn_angle_deg = cs_angle_deg = mode_angle_deg = 0.0

    n_cav = float(abs(mtrap.cavity.αR + 1j * mtrap.cavity.αI) ** 2)

    # steady-state phonon numbers from the Lyapunov equation (as the JS engine; up to 4 traps)
    is_stable = bool(mtrap.is_stable) and not static_unstable_axes
    occupations = None
    if is_stable and len(mtrap.labels) <= 12:
        from levisim.analysis.gaussian_states import mean_phonon_numbers
        from levisim.multiphysics.covariance import steady_state_covariance
        try:
            numbers = mean_phonon_numbers(steady_state_covariance(mtrap))
            occupations = {'cavity': float(numbers[0])}
            occupations.update({label: float(n) for label, n in zip(mtrap.labels, numbers[1:])})
        except ValueError:
            occupations = None

    return {
        'engine': 'python-levisim',
        'f_kHz': f_kHz.tolist(),
        'S_hh': np.asarray(S_hh, dtype=float).tolist(),
        'S_het': np.asarray(S_het, dtype=float).tolist(),
        'S_pos': {label: np.asarray(arr, dtype=float).tolist() for label, arr in psd_dict.items()},
        'S_x1y1_re': np.asarray(S_x1y1, dtype=float).tolist(),
        'eigenvalues': [{'re': float(ev.real), 'im_kHz': float(ev.imag / kHz)} for ev in eigs],
        'mech_eigenvalues': mech_eigs,
        'telemetry': {
            'is_stable': is_stable,
            'static_unstable': bool(static_unstable_axes),
            'static_unstable_axes': static_unstable_axes,
            'max_growth_rate': float(mtrap.max_growth_rate) if not static_unstable_axes else None,
            'kappa_kHz': float(kappa / kHz),
            'delta_kHz': float(Delta / kHz),
            'n_cav': n_cav,
            'gx1_kHz': float(dim_x1.g / kHz),
            'gy1_kHz': float(dim_y1.g / kHz) if dim_y1 is not None else 0.0,
            'gxy1_kHz': float(dim_x1.gxy / kHz),
            'mode_angle_deg': mode_angle_deg,
            'dyn_angle_deg': dyn_angle_deg,
            'cs_angle_deg': cs_angle_deg,
            'dimensions': [
                {
                    'label': dim.label,
                    'omega_kHz': float(dim.Ω / kHz),
                    'g_kHz': float(dim.g / kHz),
                    'gxy_kHz': float(dim.gxy / kHz),
                    'phi_deg': float(dim.φ / degrees),
                }
                for dim in mtrap.dimensions.values()
            ],
            'occupations': occupations,
        },
    }


_RESONANCE_GRID_OFFSETS = (0, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def _resonance_grid(f_min: float, f_max: float, num_points: int, resonances) -> np.ndarray:
    """
    Uniform frequency grid with extra points packed around each (f0, width) resonance, out to
    ±256 widths and then in the same geometric steps to the uniform spacing, so that a line far
    narrower than that spacing is still drawn with its peak and its area; the same construction as
    ``resonanceGrid`` in ``static/shared/frequency_grid.js``
    [same unit as the arguments]
    """
    grid = list(np.linspace(f_min, f_max, max(64, int(round(num_points)))))
    spacing = (f_max - f_min) / (len(grid) - 1)
    for f0, width in resonances:
        if not (f0 > 0 and width > 0):
            continue
        offsets = list(_RESONANCE_GRID_OFFSETS)
        while offsets[-1] * width < spacing:
            offsets += [1.5 * offsets[-1], 2 * offsets[-1]]
        for k in offsets:
            for sign in ((1,) if k == 0 else (-1, 1)):
                f = f0 + sign * k * width
                if f_min < f < f_max:
                    grid.append(f)
    return np.sort(np.asarray(grid, dtype=float))


def _hill_fraction(a: float, q: float, u, μ: float = 0.0):
    """
    Hill's equation with damping, y'' + 2μ y' + (a + 2q cos 2τ) y = f, for a force of the frequency u (in
    units of Ω_rf/2, like β). The rf field mixes frequencies, so that y has the components u + 2n, with
    D_n y_n + q (y_(n-1) + y_(n+1)) = f δ_n0 and D_n = a - (u + 2n)² + 2iμ(u + 2n).

    Returns f/y_0 (complex), Σ_n ``|y_n/y_0|²`` and y_1/y_0, from the two continued fractions of the ratios
    y_n/y_(n∓1); ``hillFraction`` in ``static/paul_trap/paul_physics.js`` is the same
    [·]
    """
    depth = 6 + int(np.ceil((np.max(u) + np.sqrt(abs(a) + 2 * abs(q))) / 2))
    response, total, first = a - u ** 2 + 2j * μ * u, 1.0, 0.0
    for sign in (-1, 1) if q else ():
        ratio, tail = 0.0, 0.0
        for n in range(depth, 0, -1):
            v = u + 2 * sign * n
            ratio = -q / (a - v ** 2 + 2j * μ * v + q * ratio)
            tail = np.abs(ratio) ** 2 * (1 + tail)
        response, total, first = response + q * ratio, total + tail, ratio
    return response, total, first


def compute_paul_spectra(params: dict) -> dict:
    """
    Computes quadrupole Paul trap Mathieu stability, exact Floquet secular frequencies, the displacement
    and the excess micromotion of the static forces, and the PSDs of the motion via ``PaulTrap`` and ``Trap``.

    The physics (Mathieu parameters, stability, secular frequencies, growth rates, gas damping, the gas and
    electrode force noise) is the library's. The spectra are the exact response of Hill's equation to that
    noise, i.e. the secular lines with their natural width and their micromotion sidebands at Ω_rf ± Ω_j,
    plus a line at Ω_rf for the excess micromotion that the stray field (along x) and the weight (along the
    vertical: y in the linear trap, z in the ring trap) drive; it has the area amplitude²/2 and is drawn 3 %
    of Ω_rf wide. An unstable axis has no secular frequency, mean position or stationary spectrum: they are
    None. ``static/paul_trap/paul_physics.js`` draws the same.
    """
    from levisim.core.constants import g as g_earth
    from levisim.core.units import mm
    from levisim.physics.fields.electric import PaulTrap, mathieu_floquet_multiplier
    from levisim.physics.gas import Gas
    from levisim.physics.material import Material
    from levisim.physics.particle import Sphere
    from levisim.physics.trap import Trap

    trap_type = str(params.get('trap_type', 'linear')).lower()
    if trap_type not in ('linear', 'ring'):
        raise ValueError(f'trap_type must be "linear" or "ring", got {trap_type!r}')

    V_rf = _float_param(params, 'V_rf', 120.0, min_value=1.0, max_value=5000.0)
    f_rf_kHz = _float_param(params, 'f_rf_kHz', 20.0, min_value=0.5, max_value=500.0)
    U_dc = _float_param(params, 'U_dc', 4.0, min_value=-500.0, max_value=500.0)
    r0_mm = _float_param(params, 'r0_mm', 1.0, min_value=0.05, max_value=20.0)
    z0_mm = _float_param(params, 'z0_mm', 2.0, min_value=0.05, max_value=50.0)
    kappa_geom = _float_param(params, 'kappa_geom', 0.80, min_value=0.05, max_value=2.0)
    charge_e = int(_float_param(params, 'charge_e', 400, min_value=1, max_value=100_000))
    radius_nm = _float_param(params, 'radius_nm', 75.0, min_value=10.0, max_value=2000.0)
    density = _float_param(params, 'density_kg_m3', 2200.0, min_value=500.0, max_value=20000.0)
    pressure_mbar = _float_param(params, 'pressure_mbar', 1e-5, min_value=1e-11, max_value=10.0)
    temperature_K = _float_param(params, 'temperature_K', 300.0, min_value=1.0, max_value=1000.0)
    E_stray = _float_param(params, 'E_stray_V_m', 0.0, min_value=-1e5, max_value=1e5)
    v_noise = _float_param(params, 'voltage_noise_nV_rtHz', 38.0, min_value=0.0, max_value=1e6)
    num_points = int(_float_param(params, 'num_points', 320, min_value=32, max_value=1500))

    particle = Sphere(r=radius_nm * nm, material=Material('silica', ρ=density), charge=charge_e)
    ω_rf = f_rf_kHz * kHz
    # the electrode voltage noise S_V gives a field noise S_V / r0² along every axis
    noise = dict(voltage_noise_psd=(v_noise * 1e-9) ** 2, noise_distances=r0_mm * mm)
    if trap_type == 'ring':
        paul = PaulTrap.ring(V_rf=V_rf, Ω_rf=ω_rf, r0=r0_mm * mm, U_dc=U_dc, κ_geom=kappa_geom, **noise)
    else:
        paul = PaulTrap.linear(
            V_rf=V_rf, Ω_rf=ω_rf, r0=r0_mm * mm, U_endcap=U_dc, z0=z0_mm * mm, κ_geom=kappa_geom, **noise,
        )
    # (Trap checks its pseudopotential frequencies, which are nan on an anti-confining axis)
    with np.errstate(invalid='ignore'):
        trap = Trap(fields=[paul], bead=particle, gas=Gas(P=pressure_mbar * mbar, T=temperature_K))

    a_arr, q_arr = paul.mathieu_parameters(particle)
    a_list = [float(x) for x in a_arr]
    q_list = [float(x) for x in q_arr]
    stable_axes = [bool(st) for st in paul.stable_axes(particle)]
    β_exact = paul.secular_β(particle, 'exact')

    beta_list = [float(β) if stable else None for β, stable in zip(β_exact, stable_axes)]
    f_sec_kHz = [None if β is None else 0.5 * β * f_rf_kHz for β in beta_list]
    growth_rates = [
        0.0 if stable else float(np.log(max(1.0, mathieu_floquet_multiplier(aj, qj))) * (ω_rf / Hz))
        for aj, qj, stable in zip(a_list, q_list, stable_axes)
    ]

    is_stable = all(stable_axes)
    max_growth_rate = float(max(growth_rates))

    m = float(particle.m)
    Q = float(particle.q)
    Gamma_gas = float(trap.Γth)
    # one-sided force PSD of each axis: gas, 4 m kB T Γth, plus electrode noise, Q² S_V / r0²
    Sf_tot = 2.0 * (np.array([trap.Sth_j[axis] for axis in 'xyz']) + np.diag(paul.noise(particle)))

    # static forces: each pushes the particle off the rf null, where the rf field shakes it
    vertical = 2 if trap_type == 'ring' else 1
    static_force = [Q * E_stray, 0.0, 0.0]
    static_force[vertical] = -m * g_earth
    shift, micromotion = [None] * 3, [None] * 3
    for j in range(3):
        if not stable_axes[j]:
            continue
        response, _, first = _hill_fraction(a_list[j], q_list[j], 0.0)
        shift[j] = float(4 * static_force[j] / (m * ω_rf ** 2) / response.real)
        micromotion[j] = float(abs(2 * first.real * shift[j]))

    # the window starts below the slowest secular line, however slow a weak trap makes it
    stable_f = [f for f in f_sec_kHz if f]
    f_min_kHz = min(0.05, 0.3 * min(stable_f, default=np.inf))
    f_max_kHz = max(f_rf_kHz * 1.35, 2.2 * max(stable_f, default=0.0))
    # uniform grid plus points packed around each secular line and its two micromotion sidebands
    resonances = []
    for f_s in stable_f:
        resonances.append((f_s, Gamma_gas / kHz))
        resonances.append((abs(f_rf_kHz - f_s), Gamma_gas / kHz))
        resonances.append((f_rf_kHz + f_s, Gamma_gas / kHz))
    f_kHz = _resonance_grid(f_min_kHz, f_max_kHz, num_points, resonances)

    # noise at every ω + nΩ_rf moves the particle at ω: S_x(ω) = (S_F/m²)·(4/Ω_rf²)²·Σ|y_n/f|²
    bw = max(2.0 * Gamma_gas, 0.015 * ω_rf)
    psds = []
    for j in range(3):
        if not stable_axes[j]:
            psds.append(None)
            continue
        response, total, _ = _hill_fraction(a_list[j], q_list[j], 2 * f_kHz / f_rf_kHz, Gamma_gas / ω_rf)
        excess = (micromotion[j] ** 2 / bw) / (1.0 + ((f_kHz * kHz - ω_rf) / bw) ** 2)
        psds.append((Sf_tot[j] / m ** 2 * (4 / ω_rf ** 2) ** 2 * total / np.abs(response) ** 2 + excess).tolist())

    def um(x):
        return None if x is None else x * 1e6

    return {
        'engine': 'python-levisim',
        'f_kHz': f_kHz.tolist(),
        'Sxx': psds[0],
        'Syy': psds[1],
        'Szz': psds[2],
        'telemetry': {
            'is_stable': is_stable,
            'stable_axes': stable_axes,
            'max_growth_rate': max_growth_rate,
            'a': a_list,
            'q': q_list,
            'beta': beta_list,
            'fx_kHz': f_sec_kHz[0],
            'fy_kHz': f_sec_kHz[1],
            'fz_kHz': f_sec_kHz[2],
            'f_rf_kHz': float(f_rf_kHz),
            'gamma_gas_Hz': float(Gamma_gas / Hz),
            'mass_fg': float(m * 1e18),
            'x_eq_stray_um': um(shift[0]),
            'x_micromotion_um': um(micromotion[0]),
            'vertical_axis': 'xyz'[vertical],
            'sag_um': um(shift[vertical]),
            'sag_micromotion_um': um(micromotion[vertical]),
        },
    }


def _resolved_spectrum(ω, ω0, Γ, Sff_m2, B):
    """
    One-sided position spectrum [m²/Hz] of a thermal oscillator, averaged over the resolution bandwidth B [Hz] as a
    spectrum analyser does: (1/B) ∫ S df over f ± B/2, with the integral in closed form. However narrow the line is, its
    area stays kB·T/(m·ω0²) and its wings stay as they are; its height levels off at area / B. Sff_m2 is the one-sided
    force spectrum over m².
    """
    if ω0 <= Γ / 2:          # overdamped or not bound: no line
        return Sff_m2 / ((ω0 ** 2 - ω ** 2) ** 2 + (ω * Γ) ** 2)
    ω1 = np.sqrt(ω0 ** 2 - Γ ** 2 / 4)
    half = np.pi * B         # B/2 in rad/s

    # over the band the integral changes by the angle, and the logarithm of the distance, as seen from the poles ±ω1 + iΓ/2
    def angle(a):
        return np.arctan2(Γ * half, a ** 2 - half ** 2 + Γ ** 2 / 4)

    def log(a):
        return np.log1p(4 * a * half / ((a - half) ** 2 + Γ ** 2 / 4)) / 2

    change = (angle(ω - ω1) + angle(ω + ω1)) / 2 - Γ / (4 * ω1) * (log(ω - ω1) - log(ω + ω1))
    return Sff_m2 * change / (2 * np.pi * B * Γ * ω0 ** 2)


def compute_magnetic_spectra(params: dict) -> dict:
    """
    Computes diamagnetic levitation equilibrium, trap stiffness/frequencies, potential well,
    and gas + eddy-current damped PSDs via ``MagneticTrap``.

    ``field_model='quadrupole'`` (default) is the axisymmetric linear quadrupole
    B = (b'x, -2b'y, b'z) + B0 ẑ (``LocalFieldExpansion``). ``field_model='multipole'`` is the
    pole-piece magneto-gravitational trap of Hsu et al., Sci. Rep. 6, 30125 (2016) and Slezak et al.,
    New J. Phys. 20, 063028 (2018): the (2,-2), (3,1) and (4,-4) solid harmonics of ``MultipoleField``
    with reference radius r0 = ``gap_mm``, the quadrupole gradient at the field zero ``b_grad_T_m``
    and the higher coefficients given as ratios ``a3_over_a2``, ``a4_over_a2``.
    """
    from levisim.core.constants import kB
    from levisim.core.units import mm
    from levisim.physics.fields.elements import Gravity
    from levisim.physics.fields.magnetic import EddyCurrentDamping, MagneticTrap
    from levisim.physics.fields.magnetic_sources import LocalFieldExpansion, MultipoleField
    from levisim.physics.gas import Gas
    from levisim.physics.material import Material
    from levisim.physics.materials import BISMUTH, DIAMOND, FUSED_SILICA, PYROLYTIC_GRAPHITE
    from levisim.physics.particle import Sphere
    from levisim.physics.trap import Trap

    mat_table = {
        'graphite': (
            'Pyrolytic Graphite',
            float(PYROLYTIC_GRAPHITE.ρ),
            np.asarray(PYROLYTIC_GRAPHITE.χ_m, dtype=float),
            PYROLYTIC_GRAPHITE.conductivity,
        ),
        'bismuth': (
            'Bismuth',
            float(BISMUTH.ρ),
            float(BISMUTH.χ_m),
            float(BISMUTH.conductivity),
        ),
        'diamond': (
            'Diamond',
            float(DIAMOND.ρ),
            float(DIAMOND.χ_m),
            None,
        ),
        'silica': (
            'Fused Silica',
            float(FUSED_SILICA.ρ),
            float(FUSED_SILICA.χ_m),
            None,
        ),
    }
    mat_key = str(params.get('material', 'graphite')).lower()
    if mat_key not in mat_table:
        raise ValueError(f'Unknown material {mat_key!r}')
    mat_name, rho, chi_m, sigma = mat_table[mat_key]
    if params.get('rho_kg_m3') is not None:
        rho = _float_param(params, 'rho_kg_m3', rho, min_value=100.0, max_value=30_000.0)

    field_model = str(params.get('field_model', 'quadrupole')).lower()
    if field_model not in ('quadrupole', 'multipole'):
        raise ValueError(f'Unknown field_model {field_model!r}')
    multipole = field_model == 'multipole'

    bp = _float_param(params, 'b_grad_T_m', 380.0, min_value=1.0, max_value=50_000.0)
    B0 = _float_param(params, 'B0_T', 0.0, min_value=-20.0, max_value=20.0)
    gap_mm = _float_param(params, 'gap_mm', 1.0, min_value=0.01, max_value=20.0)
    a3_over_a2 = _float_param(params, 'a3_over_a2', 0.0, min_value=-10.0, max_value=10.0)
    a4_over_a2 = _float_param(params, 'a4_over_a2', 0.0, min_value=-10.0, max_value=10.0)
    radius_um = _float_param(params, 'radius_um', 5.0, min_value=0.05, max_value=500.0)
    gravity_g = _float_param(params, 'gravity_g', 1.0, min_value=0.0, max_value=10.0)
    pressure_mbar = _float_param(params, 'pressure_mbar', 1e-4, min_value=1e-12, max_value=10.0)
    temperature_K = _float_param(params, 'temperature_K', 300.0, min_value=1.0, max_value=1000.0)
    shape_corr = bool(params.get('shape_correction', True))
    eddy_on = bool(params.get('eddy_damping', True))
    num_points = int(_float_param(params, 'num_points', 300, min_value=32, max_value=1500))

    mat = Material(mat_name, ρ=rho, χ_m=chi_m, conductivity=sigma)
    particle = Sphere(r=radius_um * μm, material=mat)
    m = float(particle.m)
    g_acc = gravity_g * 9.80665
    d_gap = gap_mm * mm
    weight = m * g_acc
    gas = Gas(P=pressure_mbar * mbar, T=temperature_K)

    if not multipole:
        source = LocalFieldExpansion(B0=(0.0, 0.0, B0), gradient=np.diag([bp, -2.0 * bp, bp]))
        z_null = -B0 / bp
    else:
        # the quadrupole gradient at the field zero is ¼ √(15/π) |a2| / r0
        a2 = -(bp * d_gap) / (np.sqrt(15.0 / np.pi) / 4.0)
        source = MultipoleField({(2, -2): a2, (3, 1): a2 * a3_over_a2, (4, -4): a2 * a4_over_a2}, r0=d_gap)
        z_null = 0.0
    mag_trap = MagneticTrap(source, shape_correction=shape_corr)
    fields = [mag_trap] + ([Gravity(g=g_acc, direction=(0.0, -1.0, 0.0))] if g_acc > 0 else [])
    trap_obj = Trap(fields=fields, bead=particle, gas=gas)

    def at(y):
        return np.array([0.0, float(y), z_null])

    def lift(y):
        return float(mag_trap.force(at(y), 0.0, particle)[1])

    # The field is that between the pole pieces, |y| ≤ d_gap, and by symmetry the equilibrium lies on the vertical line
    # through the field zero: the first point below it where the field carries the weight, found by bisection between
    # two of 801 points. The largest upward force at these points, over the weight, is the levitation margin.
    line = np.linspace(d_gap, -d_gap, 801)
    F_up = np.array([lift(y) for y in line])
    lev_margin = float(max(0.0, F_up.max()) / weight) if weight > 0 else None
    holds = 400 + np.flatnonzero(F_up[400:] >= weight)
    y_eq = 0.0 if weight == 0 else -d_gap       # without an equilibrium, the sphere rests on the lower pole piece
    if holds.size and weight > 0:
        below, above = line[holds[0]], line[holds[0] - 1]
        for _ in range(50):
            y_eq = (below + above) / 2
            below, above = (y_eq, above) if lift(y_eq) >= weight else (below, y_eq)
    r_eq = at(y_eq)
    K = mag_trap.stiffness(r_eq, particle)
    kx, ky, kz = float(K[0, 0]), float(K[1, 1]), float(K[2, 2])
    B_vec = source.B(r_eq)
    B_eq = float(np.linalg.norm(B_vec))
    dB_dy = source.gradB(r_eq)[:, 1]
    grad_eq = float(abs(B_vec @ dB_dy) / B_eq if B_eq > 0 else np.linalg.norm(dB_dy))
    is_lev = bool((holds.size or weight == 0) and kx > 0 and ky > 0 and kz > 0)
    trap_depth_J = 0.0
    if is_lev:
        # the way out is searched in the cube between the pole pieces; in a quadrupole it is along one of the axes
        half = np.array([d_gap, 0.0, d_gap])
        report = trap_obj.magnetic_trap_report(r_guess=r_eq, scan_range=d_gap, bounds=(at(-d_gap) - half, at(d_gap) + half),
                                               trap_depth_method='saddle' if multipole else 'rays')
        lev_margin = report['levitation_margin']
        trap_depth_J = max(0.0, float(report['trap_depth']))

    def potential_of(y):
        return np.array([mag_trap.potential(at(yi), particle) for yi in np.atleast_1d(y)]) + weight * np.atleast_1d(y)

    def field_of(y):
        return np.array([np.linalg.norm(source.B(at(yi))) for yi in np.atleast_1d(y)])

    trap_depth_K = trap_depth_J / kB
    wx = float(np.sqrt(kx / m)) if kx > 0 else 0.0
    wy = float(np.sqrt(ky / m)) if ky > 0 else 0.0
    wz = float(np.sqrt(kz / m)) if kz > 0 else 0.0

    Gamma_gas = float(trap_obj.Γth)
    # one-sided force PSD of each axis: gas, 2 Sth = 4 m kB T Γth, plus the eddy-current noise
    S_F = np.full(3, 2.0 * float(trap_obj.Sth))
    if eddy_on and sigma is not None:
        eddy = EddyCurrentDamping(source, position=r_eq, temperature=temperature_K)
        eddy_rates = eddy.damping_rates(particle)
        Gamma_eddy_x, Gamma_eddy_y, Gamma_eddy_z = (float(eddy_rates[0]), float(eddy_rates[1]), float(eddy_rates[2]))
        S_F += 2.0 * np.diag(eddy.noise(particle))
    else:
        Gamma_eddy_x = Gamma_eddy_y = Gamma_eddy_z = 0.0

    Gx = Gamma_gas + Gamma_eddy_x
    Gy = Gamma_gas + Gamma_eddy_y
    Gz = Gamma_gas + Gamma_eddy_z

    fx_Hz, fy_Hz, fz_Hz = wx / Hz, wy / Hz, wz / Hz
    positive = [f for f in (fx_Hz, fy_Hz, fz_Hz) if f > 0]
    f_low = min(positive) if positive else 1.0
    f_high = max(positive) if positive else 10.0
    # the window opens below the lowest line however low that is (a weak trap has lines well under 1 Hz)
    f_min_Hz = max(1e-3, f_low * 0.15) if multipole else max(1e-3, min(max(0.2, fx_Hz * 0.15), fx_Hz * 0.5))
    f_max_Hz = max(20.0, f_high * 1.85) if multipole else max(20.0, fy_Hz * 1.85)
    resolution_Hz = 0.05     # a line that is narrower is drawn this wide, with its true area
    lines = [(f0, max(Γ / Hz, resolution_Hz)) for f0, Γ in ((fx_Hz, Gx), (fy_Hz, Gy), (fz_Hz, Gz))]
    f_Hz = _resonance_grid(f_min_Hz, f_max_Hz, num_points, lines)
    Sxx, Syy, Szz = (_resolved_spectrum(f_Hz * Hz, ω0, Γ, S_F[j] / m ** 2, resolution_Hz)
                     for j, (ω0, Γ) in enumerate(((wx, Gx), (wy, Gy), (wz, Gz))))

    y_grid = np.linspace(-d_gap, d_gap, 121)
    u_min = float(np.atleast_1d(potential_of(y_eq))[0])
    U_K = (np.atleast_1d(potential_of(y_grid)) - u_min) / kB
    B_T = np.atleast_1d(field_of(y_grid))
    chi_eff = float(mag_trap.body_susceptibility(particle)[0, 0])

    return {
        'engine': 'python-levisim',
        'f_Hz': f_Hz.tolist(),
        'Sxx': Sxx.tolist(),
        'Syy': Syy.tolist(),
        'Szz': Szz.tolist(),
        'potential': {
            'y_mm': (y_grid / mm).tolist(),
            'U_K': U_K.tolist(),
            'B_T': B_T.tolist(),
            'y_eq_mm': float(y_eq / mm),
        },
        'telemetry': {
            'field_model': field_model,
            'is_levitated': bool(is_lev),
            'levitation_margin': None if lev_margin is None else float(lev_margin),
            'y_eq_um': float(y_eq * 1e6),
            'trap_depth_K': float(trap_depth_K),
            'fx_Hz': float(fx_Hz),
            'fy_Hz': float(fy_Hz),
            'fz_Hz': float(fz_Hz),
            'B_eq_T': float(B_eq),
            'grad_eq_T_m': float(grad_eq),
            'gamma_gas_Hz': float(Gamma_gas / Hz),
            'gamma_eddy_y_Hz': float(Gamma_eddy_y / Hz),
            'chi_eff': chi_eff,
            'mass_ng': float(m * 1e12),
            'mass_kg': float(m),
            'material_name': mat_name,
        },
    }


def compute_two_tone_state(params: dict) -> dict:
    """
    Computes the steady state of the two-tone drive and its entanglement (E_N, the PPT symplectic
    eigenvalue ν̃, phonon numbers, purity, Duan ratio) via ``levisim.multiphysics.two_tone``.

    The keys with ``floquet`` describe the exact periodic state, averaged over a period (None where the
    drive is unstable); those without, and the sweep over the drive ratio, the rotating-wave
    approximation (None in the sweep where it is unstable).
    """
    from levisim.analysis.gaussian_states import (
        log_negativity,
        mean_phonon_numbers,
        optimised_duan_criterion,
        partially_transposed_symplectic_eigenvalues,
        phonon_moments,
        purity as gaussian_purity,
    )
    from levisim.multiphysics.two_tone import (
        analytic_log_negativity,
        deplano2025_multitrap,
        quantum_cooperativity,
        two_tone_rwa_steady_state,
        two_tone_steady_state,
    )

    ratio = _float_param(params, 'ratio', 0.45, min_value=0.0, max_value=2.0)
    gamma_scale = _float_param(params, 'gamma_scale', 0.35, min_value=0.01, max_value=10.0)
    coupling_scale = _float_param(params, 'coupling_scale', 1.0, min_value=0.1, max_value=10.0)
    balanced = bool(params.get('balanced', True))
    beat_vis = _float_param(params, 'beat_visibility', 0.0, min_value=0.0, max_value=1.0)
    fixed_power = bool(params.get('fixed_total_power', True))
    rel_phase_deg = _float_param(params, 'relative_phase_deg', 0.0, min_value=-360.0, max_value=360.0)
    ox_kHz = _float_param(params, 'omega_x_kHz', 122.17, min_value=20.0, max_value=500.0)
    oy_kHz = _float_param(params, 'omega_y_kHz', 109.37, min_value=20.0, max_value=500.0)
    kappa_kHz = _float_param(params, 'kappa_kHz', 57.0, min_value=5.0, max_value=500.0)
    num_sweep = int(_float_param(params, 'num_sweep', 64, min_value=8, max_value=200))

    mtrap = deplano2025_multitrap(
        Γ_scale=gamma_scale,
        coupling_scale=coupling_scale,
        balanced=balanced,
        Ωx=ox_kHz * kHz,
        Ωy=oy_kHz * kHz,
        κ=kappa_kHz * kHz,
    )
    C = float(quantum_cooperativity(mtrap, include_lorentzian=True))
    rel_phase = rel_phase_deg * degrees

    def eval_pt(r_val: float, compute_duan: bool = False):
        st, _, Vm = two_tone_rwa_steady_state(
            mtrap, r_val,
            relative_phase=rel_phase,
            beat_visibility=beat_vis,
            fixed_total_power=fixed_power,
        )
        if not st or Vm is None:
            return False, 0.0, 99.0, 999.0, 999.0, 0.0, 99.0
        en = float(log_negativity(Vm))
        nu_t = float(partially_transposed_symplectic_eigenvalues(Vm).min())
        n_ph = mean_phonon_numbers(Vm)
        pur = float(gaussian_purity(Vm))
        duan_val = float(optimised_duan_criterion(Vm)[0]) if compute_duan else 0.0
        return True, en, nu_t, float(n_ph[0]), float(n_ph[1]), pur, duan_val

    stable, en, nu_t, nx, ny, pur, duan_r = eval_pt(ratio, compute_duan=True)

    # Exact Floquet steady state at the operating point (captures counter-rotating ±2ν terms)
    fl_res = two_tone_steady_state(
        mtrap,
        ratio=ratio,
        relative_phase=rel_phase,
        beat_visibility=beat_vis,
        fixed_total_power=fixed_power,
        num_samples=16,
    )
    stable_floquet = bool(fl_res.stable)
    en_floquet = float(fl_res.E_N)

    def duan_ratio(Vm):
        # optimised_duan_criterion in closed form: 16 of its searches would take a second
        occupations, pairs = phonon_moments(Vm)
        n_1, n_2 = np.real(np.diag(occupations))
        return n_1 + n_2 + 1 - np.hypot(n_1 - n_2, 2 * abs(pairs[0, 1]))

    exact = dict.fromkeys(('nu_tilde', 'nx', 'ny', 'purity', 'duan_ratio'))
    if stable_floquet:
        states = fl_res.mechanical_covariances
        exact = {
            'nu_tilde': float(np.mean(fl_res.ν_tildes)),
            'nx': float(fl_res.mean_phonons[0]),
            'ny': float(fl_res.mean_phonons[1]),
            'purity': float(np.mean([gaussian_purity(Vm) for Vm in states])),
            'duan_ratio': float(np.mean([duan_ratio(Vm) for Vm in states])),
        }
    rwa_ent = bool(stable and en > 1e-6)
    fl_ent = bool(stable_floquet and en_floquet > 1e-6)
    rwa_valid = bool(
        stable_floquet == stable
        and rwa_ent == fl_ent
        and abs(en - en_floquet) <= max(0.05, 0.20 * max(en, en_floquet))
    )

    ratios = np.linspace(0.02, 0.94, num_sweep)
    en_rwa, en_an, nu_rwa, nu_an = [], [], [], []
    for rv in ratios:
        s_i, e_i, n_i, *_ = eval_pt(float(rv))
        en_rwa.append(e_i if s_i else None)
        nu_rwa.append(min(3.0, n_i) if s_i else None)
        sq_r = float(np.arctanh(min(0.999, float(rv))))
        e_a = float(analytic_log_negativity(sq_r, C, fixed_total_power=fixed_power))
        n_add = (np.cosh(2.0 * sq_r) if fixed_power else np.cosh(sq_r) ** 2) / max(1e-12, C)
        en_an.append(e_a)
        nu_an.append(float(min(3.0, np.exp(-2.0 * sq_r) + 2.0 * n_add)))

    return {
        'engine': 'python-levisim',
        'sweep': {
            'ratios': ratios.tolist(),
            'E_N_rwa': en_rwa,
            'E_N_analytic': en_an,
            'nu_rwa': nu_rwa,
            'nu_analytic': nu_an,
        },
        'telemetry': {
            'stable': bool(stable),
            'is_entangled': rwa_ent,
            'E_N': en,
            'nu_tilde': nu_t,
            'nx': nx,
            'ny': ny,
            'purity': pur,
            'duan_ratio': duan_r,
            'stable_floquet': stable_floquet,
            'is_entangled_floquet': fl_ent,
            'en_floquet': en_floquet,
            **{f'{key}_floquet': value for key, value in exact.items()},
            'floquet_multiplier': float(fl_res.floquet_multiplier),
            'rwa_valid': rwa_valid,
            'cooperativity': C,
            'threshold_C': float(2.0 + 2.0 * np.sqrt(2.0) if fixed_power else 4.0),
            'squeezing_r': float(np.arctanh(ratio)) if ratio < 1.0 else None,
            'nu_bar_kHz': float(0.5 * (ox_kHz + oy_kHz)),
        },
    }


def compute_dark_focus_state(params: dict) -> dict:
    """
    Computes the optical bottle intensity, the potential of a sphere in it, the equilibrium
    distribution of its coordinates, and the overdamped position PSD of a structured Dark Focus
    Tweezer by delegating to :class:`levisim.physics.DarkFocusTweezer` and
    :class:`levisim.physics.Bead`. ``None`` stands for what does not exist: the expansion
    coefficients of a trap that is a ring, or the push on a sphere that is not trapped.
    """
    from levisim.physics.bead import Bead
    from levisim.physics.dark_focus import DarkFocusTweezer

    power_mW = _float_param(params, 'power_mW', 18.0, min_value=0.5, max_value=500.0)
    wavelength_nm = _float_param(params, 'wavelength_nm', 780.0, min_value=400.0, max_value=1600.0)
    na = _float_param(params, 'na', 0.46, min_value=0.20, max_value=1.30)
    phase_deg = _float_param(params, 'phase_deg', 180.0, min_value=0.0, max_value=360.0)
    gauss_weight = _float_param(params, 'gauss_weight', 0.50, min_value=0.0, max_value=1.0)
    radius_nm = _float_param(params, 'radius_nm', 250.0, min_value=20.0, max_value=1200.0)
    n_particle = _float_param(params, 'n_particle', 1.45, min_value=1.00, max_value=2.50)
    n_medium = _float_param(params, 'n_medium', 1.53, min_value=1.00, max_value=2.00)
    viscosity_mPas = _float_param(params, 'viscosity_mPas', 1.55, min_value=0.05, max_value=50.0)
    temperature_K = _float_param(params, 'temperature_K', 300.0, min_value=50.0, max_value=600.0)
    detection_floor = _float_param(params, 'detection_floor', 1e-17, min_value=1e-24, max_value=1e-12)
    f_min_Hz = _float_param(params, 'f_min_Hz', 1.0, min_value=0.1, max_value=500.0)
    f_max_Hz = _float_param(params, 'f_max_Hz', 300.0, min_value=5.0, max_value=5000.0)
    if f_max_Hz <= f_min_Hz:
        raise ValueError(f'f_max_Hz ({f_max_Hz}) must exceed f_min_Hz ({f_min_Hz})')
    num_freq = int(_float_param(params, 'num_freq', 240, min_value=32, max_value=1000))
    num_grid = int(_float_param(params, 'num_grid', 161, min_value=41, max_value=401))

    dft = DarkFocusTweezer(
        Power=power_mW * mW,
        λ=wavelength_nm * nm,
        NA=na,
        n_medium=n_medium,
        θ=phase_deg * degrees,
        gauss_weight=gauss_weight,
        mie_overlap=True,
    )
    use_malitson = bool(params.get('use_malitson', False))
    if use_malitson:
        bead = Bead(r=radius_nm * nm, λ=wavelength_nm * nm, permittivity_model='Malitson')
    else:
        bead = Bead(r=radius_nm * nm, λ=wavelength_nm * nm, εr=n_particle ** 2)
    res = dft.analyze(
        bead,
        T=temperature_K,
        viscosity=viscosity_mPas * 1e-3,
        detection_floor=detection_floor,
        f_min_Hz=f_min_Hz,
        f_max_Hz=f_max_Hz,
        num_freq=num_freq,
        num_grid=num_grid,
    )

    return {
        'engine': 'python-levisim',
        'f_Hz': res['f_Hz'].tolist(),
        'Sxx': res['Sxx'].tolist(),
        'Szz': res['Szz'].tolist(),
        'Sbg': res['Sbg'].tolist(),
        'x_um': (res['x_m'] * 1e6).tolist(),
        'z_um': (res['z_m'] * 1e6).tolist(),
        'I_x_norm': res['I_x_norm'].tolist(),
        'I_z_norm': res['I_z_norm'].tolist(),
        'V_x_kT': res['V_x_kT'].tolist(),
        'V_z_kT': res['V_z_kT'].tolist(),
        'pdf_x_um': (res['pdf_x_m'] * 1e-6).tolist(),
        'pdf_x_gauss_um': (res['pdf_x_gauss_m'] * 1e-6).tolist(),
        'pdf_z_um': (res['pdf_z_m'] * 1e-6).tolist(),
        'telemetry': {
            'trapped': res['trapped'],
            'status': res['status'],
            'm_ratio': res['m_ratio'],
            'alpha_cm': res['alpha_cm'],
            'w0_um': res['w0'] * 1e6,
            'zR_um': res['zR'] * 1e6,
            'bottle_width_um': res['bottle_width'] * 1e6,
            'bottle_height_um': res['bottle_height'] * 1e6,
            'dark_core_ratio': res['dark_core_ratio'],
            'mean_intensity_ratio': res['mean_intensity_ratio'],
            'rho_eq_um': res['rho_eq_m'] * 1e6,
            'z_eq_um': res['z_eq_m'] * 1e6,
            'barrier_2d_kT': res['barrier_2d_kT'],
            'barrier_rho_kT': res['barrier_rho_kT'],
            'barrier_z_kT': res['barrier_z_kT'],
            'trap_depth_kT': res['trap_depth_kT'],
            'fc_x_Hz': res['fc_x_Hz'],
            'fc_z_Hz': res['fc_z_Hz'],
            'x_rms_nm': res['x_rms'] * 1e9,
            'z_rms_nm': res['z_rms'] * 1e9,
            'kurtosis_x': res['kurtosis_x'],
            'kx_N_m': res['kx_N_m'],
            'kz_N_m': res['kz_N_m'],
            'krz_N_m3': res['krz_N_m3'],
            'kr_N_m3': res['kr_N_m3'],
            'k_eff_x_N_m': res['k_eff_x_N_m'],
            'gamma_Ns_m': res['gamma_Ns_m'],
            'D_um2_s': res['D_m2_s'] * 1e12,
            'rho_bar_um': res['rho_bar_m'] * 1e6,
            'z_bar_um': res['z_bar_m'] * 1e6,
            'scattering_force_N': res['scattering_force_N'],
            'scattering_ratio': res['scattering_ratio'],
        },
    }


def dispatch_request(
    method: str,
    path: str,
    body: bytes = b'',
    *,
    static_dir: Path | None = None,
    three_dir: Path | None = None,
) -> tuple[int, str, bytes, str]:
    """
    Dispatches an HTTP request to static lab assets or JSON physics APIs.

    Returns ``(status_code, content_type, body_bytes, cache_control)``.
    """
    assets = Path(static_dir) if static_dir is not None else STATIC_DIR
    parsed = urllib.parse.urlparse(path)
    route = parsed.path

    def json_resp(status: int, obj: dict) -> tuple[int, str, bytes, str]:
        return status, 'application/json; charset=utf-8', json.dumps(obj, allow_nan=False).encode('utf-8'), 'no-cache'

    if method == 'GET':
        if route == '/api/health':
            return json_resp(200, {'ok': True, 'engine': 'python-levisim', 'labs': ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer']})

        if three_dir is not None and route.startswith('/vendor/three/'):
            rel = route[len('/vendor/three/'):]
            target = (three_dir / rel).resolve()
            if three_dir.resolve() not in target.parents and target != three_dir.resolve():
                return json_resp(403, {'error': 'forbidden'})
            if not target.is_file():
                return json_resp(404, {'error': 'not found'})
            ctype = MIME_OVERRIDES.get(target.suffix.lower()) or mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
            return 200, ctype, target.read_bytes(), 'public, max-age=3600'

        rel_path = route.lstrip('/')
        if not rel_path or rel_path.endswith('/'):
            rel_path = f'{rel_path}index.html'
        target = (assets / rel_path).resolve()
        if assets.resolve() not in target.parents and target != assets.resolve():
            return json_resp(403, {'error': 'forbidden'})
        if target.is_dir():
            target = target / 'index.html'
        if not target.is_file():
            return json_resp(404, {'error': f'not found: {route}'})

        raw = target.read_bytes()
        suffix = target.suffix.lower()
        ctype = MIME_OVERRIDES.get(suffix) or mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
        if suffix == '.html' and three_dir is not None:
            raw = raw.decode('utf-8').replace(THREE_CDN_PREFIX, '/vendor/three/').encode('utf-8')
        cache = 'no-cache'
        return 200, ctype, raw, cache

    if method == 'POST':
        try:
            payload = json.loads(body.decode('utf-8')) if body else {}
            if not isinstance(payload, dict):
                raise ValueError('JSON body must be an object')
        except (ValueError, json.JSONDecodeError) as exc:
            return json_resp(400, {'error': str(exc)})

        try:
            if route == '/api/tweezer/spectra':
                return json_resp(200, compute_tweezer_spectra(payload))
            if route == '/api/tweezer/simulate':
                return json_resp(200, run_tweezer_simulation(payload))
            if route == '/api/cavity/spectra':
                return json_resp(200, compute_cavity_spectra(payload))
            if route == '/api/paul/spectra':
                return json_resp(200, compute_paul_spectra(payload))
            if route == '/api/magnetic/spectra':
                return json_resp(200, compute_magnetic_spectra(payload))
            if route == '/api/two_tone/state':
                return json_resp(200, compute_two_tone_state(payload))
            if route == '/api/dark_focus/state':
                return json_resp(200, compute_dark_focus_state(payload))
            return json_resp(404, {'error': f'unknown endpoint: {route}'})
        except ValueError as exc:
            return json_resp(400, {'error': str(exc)})
        except Exception as exc:
            logger.error('API error on {}: {}', route, exc)
            return json_resp(500, {'error': str(exc)})

    return json_resp(405, {'error': f'method not allowed: {method}'})


MAX_REQUEST_BODY_BYTES = 1_048_576


def _make_handler_class(static_dir: Path, three_dir: Path | None = None):
    """Creates a request handler class serving static lab files and JSON physics APIs."""

    class LevisimWebHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def handle_one_request(self):
            """Answers one request; a page may close the connection before it has read the answer."""
            try:
                super().handle_one_request()
            except ConnectionError as error:
                # a slider that has moved on, or a closed tab, cancels its request: not an error of the server
                logger.debug('levisim-labs {} - request cancelled: {}', self.address_string(), error)
                self.close_connection = True

        def _send_json(self, status: int, payload: dict):
            data = json.dumps(payload, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _respond(self, method: str, body: bytes = b''):
            status, content_type, data, cache = dispatch_request(
                method, self.path, body, static_dir=static_dir, three_dir=three_dir,
            )
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', cache)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._respond('GET')

        def do_POST(self):
            raw_length = self.headers.get('Content-Length', '0')
            try:
                length = int(raw_length)
            except ValueError:
                self._send_json(400, {'error': f'invalid Content-Length: {raw_length!r}'})
                return
            if length < 0:
                self._send_json(400, {'error': f'invalid Content-Length: {length}'})
                return
            if length > MAX_REQUEST_BODY_BYTES:
                self._send_json(413, {'error': f'request body too large (max {MAX_REQUEST_BODY_BYTES} bytes)'})
                return
            raw_body = self.rfile.read(length) if length > 0 else b'{}'
            self._respond('POST', raw_body)

        def log_message(self, format, *args):
            logger.debug('levisim-labs {} - ' + format, self.address_string(), *args)

    return LevisimWebHandler


def create_server(
    host: str = '127.0.0.1',
    port: int = 8765,
    *,
    static_dir: Path | None = None,
    three_dir: Path | None = None,
) -> http.server.ThreadingHTTPServer:
    """
    Creates a threaded HTTP server for the ``levisim`` Three.js web interfaces.

    Parameters
    ----------
    host : str
        Interface to bind (default ``'127.0.0.1'``).
    port : int
        TCP port (``0`` selects an ephemeral port).
    static_dir : Path, optional
        Override directory containing static web assets.
    three_dir : Path, optional
        Optional local directory of the ``three`` npm package so HTML pages can
        load Three.js from ``/vendor/three/`` without internet access.

    Returns
    -------
    http.server.ThreadingHTTPServer
        Ready-to-serve threaded HTTP server instance.
    """
    assets = Path(static_dir) if static_dir is not None else STATIC_DIR
    env_three = os.environ.get('LEVISIM_THREE_DIR')
    resolved_three = Path(three_dir) if three_dir is not None else (Path(env_three) if env_three else None)
    handler_cls = _make_handler_class(assets, resolved_three)
    return http.server.ThreadingHTTPServer((host, port), handler_cls)


def serve(
    host: str = '127.0.0.1',
    port: int = 8765,
    *,
    lab: str = 'tweezer',
    open_browser: bool = True,
    three_dir: Path | None = None,
) -> None:
    """Starts the ``levisim`` Three.js web server and blocks until interrupted."""
    server = create_server(host, port, three_dir=three_dir)
    actual_host, actual_port = server.server_address
    suffix = {
        'tweezer': '/free_space_tweezer/',
        'cavity': '/coherent_scattering_cavity/',
        'paul': '/paul_trap/',
        'magnetic': '/magnetic_trap/',
        'two_tone': '/two_tone_entanglement/',
        'dark_focus': '/dark_focus_tweezer/',
        'home': '/',
    }.get(lab, '/')
    url = f'http://{actual_host}:{actual_port}{suffix}'
    logger.info('Serving levisim interactive web lab at {}', url)
    sys.stdout.write(f'levisim-labs running at {url}\nPress Ctrl+C to stop.\n')
    sys.stdout.flush()
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info('Stopping levisim-labs server')
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for ``levisim-labs``."""
    parser = argparse.ArgumentParser(
        prog='levisim-labs',
        description='Launch the interactive Three.js optical-bench labs backed by levisim.',
    )
    parser.add_argument('--host', default='127.0.0.1', help='Host interface to bind (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8765, help='Port to bind (default: 8765)')
    parser.add_argument('--lab', choices=('tweezer', 'cavity', 'paul', 'magnetic', 'two_tone', 'dark_focus', 'home'), default='home', help='Initial lab page to open')
    parser.add_argument('--no-open', action='store_true', help='Do not open a browser tab automatically')
    parser.add_argument('--three-dir', type=Path, default=None, help='Local path to the `three` package for offline serving')
    args = parser.parse_args(argv)
    serve(
        host=args.host,
        port=args.port,
        lab=args.lab,
        open_browser=not args.no_open,
        three_dir=args.three_dir,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
