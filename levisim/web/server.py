"""
Local HTTP server and JSON API for the interactive ``levisim`` Three.js web labs.

Launch from the command line via::

    levisim-web                          # serves on http://127.0.0.1:8765 and opens browser
    levisim-web --port 8080 --no-open    # serve without opening a browser tab
    python -m levisim.web --lab tweezer  # open directly to the free-space tweezer lab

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

from levisim.core.logger import logger
from levisim.core.units import Hz, cm, degrees, kHz, mbar, mW, nm, μm, μs

__all__ = [
    'STATIC_DIR',
    'THREE_CDN_PREFIX',
    'compute_tweezer_spectra',
    'compute_cavity_spectra',
    'compute_dark_focus_state',
    'run_tweezer_simulation',
    'dispatch_request',
    'create_server',
    'serve',
    'main',
]

STATIC_DIR = Path(__file__).resolve().parent / 'static'
THREE_CDN_PREFIX = 'https://cdn.jsdelivr.net/npm/three@0.187.0/'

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

    # When photon recoil is active, shift harmonic frequencies to z_eq_exact
    if trap.photon_recoil:
        z_eq = float(trap.z_eq_exact)
        omega_eff = trap.Ωj_at_z_eq
        theory = SpectralDensityTheory(
            trap.bead.m,
            omega_eff['x'], omega_eff['y'], omega_eff['z'],
            trap.Γx, trap.Γy, trap.Γz,
            trap.fth, trap.β, trap.ψ,
        )
    else:
        z_eq = 0.0
        omega_eff = trap.Ωj
        theory = trap.theory

    f_kHz = np.linspace(f_min_kHz, f_max_kHz, num_points)
    ω = f_kHz * kHz

    Sxx = theory.Sxx(ω) + detection_floor
    Syy = theory.Syy(ω) + detection_floor
    Szz = theory.Szz(ω) + detection_floor
    Sxx_th = np.abs(theory.χx(ω)) ** 2 * theory.Sth
    Syy_th = np.abs(theory.χy(ω)) ** 2 * theory.Sth
    Cxy = theory.Cxy(ω)
    Qxy = theory.Qxy(ω)

    # Balanced forward-scattered optical detection spectra in shot-noise units (SNU)
    S_opt_x = 1.0 + theory.Sxx(ω) / detection_floor
    S_opt_y = 1.0 + theory.Syy(ω) / detection_floor
    S_opt_z = 1.0 + theory.Szz(ω) / detection_floor

    recoil_rates = trap.photon_recoil_heating_rates
    S_imp_sql_x = float(trap.x_zpf ** 2 / (4.0 * recoil_rates['x'])) if recoil_rates['x'] > 0 else 0.0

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
            'fx_kHz': float(omega_eff['x'] / kHz),
            'fy_kHz': float(omega_eff['y'] / kHz),
            'fz_kHz': float(omega_eff['z'] / kHz),
            'gamma_th_Hz': float(trap.Γth / Hz),
            'gamma_x_kHz': float(trap.Γx / kHz),
            'gamma_y_kHz': float(trap.Γy / kHz),
            'gamma_z_kHz': float(trap.Γz / kHz),
            'T_eff_x_K': float(trap.T_eff['x']),
            'T_eff_y_K': float(trap.T_eff['y']),
            'T_eff_z_K': float(trap.T_eff['z']),
            'coherence_xy': float(theory.γxy),
            'z_eq_nm': float(z_eq / nm),
            'z_eq_linear_nm': float(trap.z_eq / nm),
            'mass_fg': float(trap.bead.m * 1e18),
            'x_zpf_pm': float(trap.x_zpf * 1e12),
            'recoil_x_kHz': float(recoil_rates['x'] / kHz),
            'S_imp_sql_x': S_imp_sql_x,
        },
    }


def run_tweezer_simulation(params: dict) -> dict:
    """
    Runs a short stochastic BAOAB ``FreeSpaceSimulation`` and returns Bartlett spectral estimates.

    Parameters
    ----------
    params : dict
        Free-space trap parameters plus optional ``num_samples``, ``num_segments`` and ``seed``.

    Returns
    -------
    dict
        Estimated frequency bins (kHz) and one-sided ``Sxx``, ``Syy`` and ``Cxy`` arrays.
    """
    from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
    from levisim.simulation import FreeSpaceSimulation

    trap = _build_trap_from_params(params)
    detection_floor = _float_param(params, 'detection_floor', 1e-27, min_value=1e-32, max_value=1e-18)
    num_samples = int(_float_param(params, 'num_samples', 60_000, min_value=4_000, max_value=400_000))
    num_segments = int(_float_param(params, 'num_segments', 12, min_value=2, max_value=80))
    seed = int(_float_param(params, 'seed', 2026, min_value=0, max_value=1_000_000))
    f_min_kHz = _float_param(params, 'f_min_kHz', 10.0, min_value=0.1, max_value=1000.0)
    f_max_kHz = _float_param(params, 'f_max_kHz', 220.0, min_value=1.0, max_value=2000.0)
    if f_max_kHz <= f_min_kHz:
        raise ValueError(f'f_max_kHz ({f_max_kHz}) must exceed f_min_kHz ({f_min_kHz})')

    sim = FreeSpaceSimulation(
        trap=trap,
        num_samples=num_samples,
        Δt=0.2 * μs,
        RK_method='baoab',
        seed=seed,
        detection_floor=detection_floor,
    )
    est_xx = SpectralDensityEstimate(sim, 'xx', num_segments=num_segments, window='hann')
    est_yy = SpectralDensityEstimate(sim, 'yy', num_segments=num_segments, window='hann')
    est_xy = SpectralDensityEstimate(sim, 'xy', num_segments=num_segments, window='hann')

    freq_kHz = np.asarray(est_xx.freq_range, dtype=float) / 1e3
    mask = (freq_kHz >= f_min_kHz) & (freq_kHz <= f_max_kHz)

    return {
        'engine': 'python-levisim-baoab',
        'f_kHz': freq_kHz[mask].tolist(),
        'Sxx': np.real(np.asarray(est_xx.values, dtype=complex))[mask].tolist(),
        'Syy': np.real(np.asarray(est_yy.values, dtype=complex))[mask].tolist(),
        'Cxy': np.real(np.asarray(est_xy.values, dtype=complex))[mask].tolist(),
    }


# The cavity lab's browser engine (cavity_physics.js) implements MultiTrap's linearised model
# with complex tweezer phases in the static cavity drive (static_cavity_phases=True) and without
# static cavity shifts/dispersive coupling. The live spectra use the same model so server and
# browser agree (tests/test_web_cavity.py).
WEB_LAB_MULTITRAP_KWARGS = {
    'static_cavity_shifts': False,
    'static_cavity_phases': True,
    'cavity_dispersive_coupling': False,
    'cavity_envelope': False,
    'cavity_effective_polarisability': False,
    # the lab's traps have two axes by design
    'dropped_axis_warning': False,
}


def compute_cavity_spectra(params: dict) -> dict:
    """
    Computes live coherent-scattering cavity optical and motional spectra via ``MultiTrap``.

    Parameters
    ----------
    params : dict
        Physical or mode-comb cavity parameters: ``mode`` (``'physical'`` or ``'comb'``),
        ``num_traps``, ``delta_kHz``, ``finesse``, ``L_cm``, ``waist_um``, ``theta_hom_deg``,
        ``theta_tw_deg``, ``phi_sw_pi``, ``phi2_deg``, ``power_mW``, ``wavelength_nm``,
        ``radius_nm``, ``pressure_mbar``, ``temperature_K``, ``photon_recoil``, and grid.

    Returns
    -------
    dict
        JSON-serialisable dictionary containing frequency grid (kHz), homodyne spectrum
        ``S_hh`` and heterodyne spectrum ``S_het`` (shot-noise units), hybridised position
        PSDs ``S_pos``, cross-spectrum ``S_x1y1_re``, drift eigenvalues, stability flags,
        and cavity/coupling telemetry.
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
    phi_deg_list = params.get('phi_deg_list')
    theta_deg_list = params.get('theta_deg_list')
    auto_freq = bool(params.get('auto_freq', False))

    pressure_mbar = _float_param(params, 'pressure_mbar', 1e-6, min_value=1e-10, max_value=1.0)
    temperature_K = _float_param(params, 'temperature_K', 300.0, min_value=1.0, max_value=1000.0)

    f_min_kHz = _float_param(params, 'f_min_kHz', 122.0, min_value=1.0, max_value=1500.0)
    f_max_kHz = _float_param(params, 'f_max_kHz', 166.0, min_value=2.0, max_value=2000.0)
    if f_max_kHz <= f_min_kHz:
        raise ValueError(f'f_max_kHz ({f_max_kHz}) must exceed f_min_kHz ({f_min_kHz})')
    num_points = int(_float_param(params, 'num_points', 300, min_value=32, max_value=1500))

    f_kHz = np.linspace(f_min_kHz, f_max_kHz, num_points)
    ω_range = f_kHz * kHz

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
            ω_range=ω_range,
        )
    else:
        theta_tw_deg = _float_param(params, 'theta_tw_deg', 45.0, min_value=0.0, max_value=90.0)
        phi_sw_pi = _float_param(params, 'phi_sw_pi', 0.5, min_value=0.0, max_value=1.0)
        power_mW = _float_param(params, 'power_mW', 485.0, min_value=10.0, max_value=3000.0)
        wavelength_nm = _float_param(params, 'wavelength_nm', 1064.0, min_value=400.0, max_value=2000.0)
        radius_nm = _float_param(params, 'radius_nm', 60.1, min_value=15.0, max_value=200.0)
        photon_recoil = bool(params.get('photon_recoil', True))

        builtin_waists = [
            (0.9276, 1.0679), (0.950, 1.050), (0.975, 1.025), (0.965, 1.015),
            (0.940, 1.020), (0.930, 1.010), (0.915, 1.055), (0.925, 1.045),
        ]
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
            Bead(r=(radius_nm + 0.1 * i) * nm, Φ=phi_sw_pi * np.pi)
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
            ω_range=ω_range,
        )

    if auto_freq and mtrap.dimensions:
        freqs = [float(d.Ω / kHz) for d in mtrap.dimensions.values()]
        lo, hi = min(freqs), max(freqs)
        pad = max(14.0, (hi - lo) * 0.22)
        f_min_kHz = max(2.0, float(np.floor(lo - pad)))
        f_max_kHz = float(np.ceil(hi + pad))
        f_kHz = np.linspace(f_min_kHz, f_max_kHz, num_points)
        mtrap.ω_range = f_kHz * kHz

    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    S_hh, S_het = mtrap.homodyne_and_heterodyne_spectra(LAM)
    _, psd_dict = mtrap.all_position_power_spectra(LAM, zpf_scaled=True)
    if 'x1' in mtrap.dimensions and 'y1' in mtrap.dimensions:
        S_x1y1 = mtrap.position_cross_spectrum('x1', 'y1', LAM, zpf_scaled=True).real
    else:
        S_x1y1 = np.zeros_like(f_kHz)

    eigs = mtrap.drift_eigenvalues
    kappa = float(mtrap.cavity.κ)
    mech_eigs = [
        {'re': float(ev.real), 'im': float(ev.imag / kHz)}
        for ev in eigs
        if ev.imag >= -1e-6 and abs(ev.real) < 0.25 * kappa
    ]

    dim_x1 = mtrap.dimensions['x1']
    dim_y1 = mtrap.dimensions.get('y1')
    Delta = float(mtrap.cavity.Δ)
    if dim_y1 is not None:
        dOmega = float(dim_x1.Ω - dim_y1.Ω)
        g_dyn = 2.0 * float(dim_x1.g * dim_y1.g) * Delta / (Delta ** 2 + 0.25 * kappa ** 2)
        g_cs = float(dim_x1.gxy)
        if abs(dOmega) > 1.0:
            dyn_angle_deg = float(0.5 * np.arctan2(2.0 * g_dyn, dOmega) / degrees)
            cs_angle_deg = float(0.5 * np.arctan2(2.0 * g_cs, dOmega) / degrees)
            mode_angle_deg = float(0.5 * np.arctan2(2.0 * (g_dyn + g_cs), dOmega) / degrees)
        else:
            dyn_angle_deg = cs_angle_deg = mode_angle_deg = 0.0
    else:
        dyn_angle_deg = cs_angle_deg = mode_angle_deg = 0.0

    n_cav = float(abs(mtrap.cavity.αR + 1j * mtrap.cavity.αI) ** 2)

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
            'is_stable': bool(mtrap.is_stable),
            'max_growth_rate': float(mtrap.max_growth_rate),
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
        },
    }


_RESONANCE_GRID_OFFSETS = (0, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def _resonance_grid(f_min: float, f_max: float, num_points: int, resonances) -> np.ndarray:
    """
    Uniform frequency grid with extra points packed around each (f0, width) resonance, so that a
    line far narrower than the grid spacing is still sampled at its peak; the same construction as
    ``resonanceGrid`` in ``static/shared/frequency_grid.js``
    [same unit as the arguments]
    """
    grid = list(np.linspace(f_min, f_max, max(64, int(round(num_points)))))
    for f0, width in resonances:
        if not (f0 > 0 and width > 0):
            continue
        for k in _RESONANCE_GRID_OFFSETS:
            for sign in ((1,) if k == 0 else (-1, 1)):
                f = f0 + sign * k * width
                if f_min < f < f_max:
                    grid.append(f)
    return np.sort(np.asarray(grid, dtype=float))


def compute_paul_spectra(params: dict) -> dict:
    """
    Computes quadrupole Paul trap Mathieu stability, exact Floquet secular frequencies,
    excess micromotion, and secular + micromotion sideband PSDs via ``PaulTrap``.
    """
    from levisim.core.constants import kB, m_air
    from levisim.core.units import mm
    from levisim.physics.fields.electric import (
        PaulTrap,
        mathieu_characteristic_exponent,
        mathieu_first_region_stable,
        mathieu_floquet_multiplier,
    )
    from levisim.physics.particle import Sphere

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

    from levisim.physics.material import Material
    particle = Sphere(r=radius_nm * nm, material=Material('silica', ρ=density), charge=charge_e)
    ω_rf = f_rf_kHz * kHz
    if trap_type == 'ring':
        paul = PaulTrap.ring(V_rf=V_rf, Ω_rf=ω_rf, r0=r0_mm * mm, U_dc=U_dc, κ_geom=kappa_geom)
    else:
        paul = PaulTrap.linear(
            V_rf=V_rf, Ω_rf=ω_rf, r0=r0_mm * mm, U_endcap=U_dc, z0=z0_mm * mm, κ_geom=kappa_geom,
        )

    a_arr, q_arr = paul.mathieu_parameters(particle)
    a_list = [float(x) for x in a_arr]
    q_list = [float(x) for x in q_arr]

    stable_axes = []
    beta_list = []
    omega_sec = []
    growth_rates = []
    for aj, qj in zip(a_list, q_list):
        st = mathieu_first_region_stable(aj, qj)
        stable_axes.append(bool(st))
        if st:
            beta = mathieu_characteristic_exponent(aj, qj)
            beta_list.append(float(beta))
            omega_sec.append(0.5 * beta * ω_rf)
            growth_rates.append(0.0)
        else:
            beta_list.append(None)
            b2 = aj + 0.5 * qj * qj
            omega_sec.append(0.5 * float(np.sqrt(b2)) * ω_rf if b2 > 0 else 0.1 * ω_rf)
            mult = mathieu_floquet_multiplier(aj, qj)
            growth_rates.append(float(np.log(max(1.0, mult)) * (ω_rf / Hz)))

    is_stable = all(stable_axes)
    max_growth_rate = float(max(growth_rates))

    m = float(particle.m)
    Q = float(particle.q)
    r = radius_nm * nm
    Pgas = pressure_mbar * mbar
    vth = 500.0
    Gamma_gas = float((1.0 + np.pi / 8.0) * (1.0 / (density * r)) * ((m_air * vth * Pgas) / (kB * temperature_K)))
    Gamma_eff = max(Gamma_gas, 1.0 * Hz)

    Sv = (v_noise * 1e-9) ** 2
    Sf_tot = 4.0 * m * kB * temperature_K * Gamma_eff + (Q ** 2) * Sv / ((r0_mm * mm) ** 2)

    kx = m * omega_sec[0] ** 2
    x_eq_stray = (Q * E_stray) / kx if kx > 0 else 0.0
    x_mm_amp = 0.5 * abs(q_list[0]) * abs(x_eq_stray)

    f_sec_kHz = [w / kHz for w in omega_sec]
    # the window starts below the slowest secular line, however slow a weak trap makes it
    slowest = min([f for f in f_sec_kHz if f > 0], default=np.inf)
    f_min_kHz = min(0.05, 0.3 * slowest)
    f_max_kHz = max(f_rf_kHz * 1.35, max(f_sec_kHz) * 2.2)
    # uniform grid plus points packed around each secular line and its two micromotion sidebands
    resonances = []
    for f_s in f_sec_kHz:
        if not f_s > 0:
            continue
        resonances.append((f_s, Gamma_eff / kHz))
        resonances.append((abs(f_rf_kHz - f_s), 1.5 * Gamma_eff / kHz))
        resonances.append((f_rf_kHz + f_s, 1.5 * Gamma_eff / kHz))
    f_kHz = _resonance_grid(f_min_kHz, f_max_kHz, num_points, resonances)
    ω = f_kHz * kHz
    floor = 1e-26

    psds = []
    for j in range(3):
        w0 = omega_sec[j]
        qj = q_list[j]
        sec = (Sf_tot / (m * m)) / ((w0 ** 2 - ω ** 2) ** 2 + (ω * Gamma_eff) ** 2)
        sb_w = (0.25 * qj) ** 2
        sb_m = sb_w * (Sf_tot / (m * m)) / ((abs(ω_rf - w0) ** 2 - ω ** 2) ** 2 + (ω * Gamma_eff * 1.5) ** 2)
        sb_p = sb_w * (Sf_tot / (m * m)) / (((ω_rf + w0) ** 2 - ω ** 2) ** 2 + (ω * Gamma_eff * 1.5) ** 2)
        excess = np.zeros_like(ω)
        if j == 0 and x_mm_amp > 0:
            bw = max(Gamma_eff * 2.0, 0.015 * ω_rf)
            excess = (x_mm_amp ** 2 / bw) / (1.0 + ((ω - ω_rf) / bw) ** 2)
        psds.append((sec + sb_m + sb_p + excess + floor).tolist())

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
            'fx_kHz': float(f_sec_kHz[0]),
            'fy_kHz': float(f_sec_kHz[1]),
            'fz_kHz': float(f_sec_kHz[2]),
            'f_rf_kHz': float(f_rf_kHz),
            'gamma_gas_Hz': float(Gamma_gas / Hz),
            'mass_fg': float(m * 1e18),
            'x_eq_stray_um': float(x_eq_stray * 1e6),
            'x_micromotion_um': float(x_mm_amp * 1e6),
        },
    }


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
    from levisim.core.constants import kB, m_air
    from levisim.core.units import mm
    from levisim.physics.fields.magnetic import MagneticTrap
    from levisim.physics.fields.magnetic_sources import LocalFieldExpansion, MultipoleField
    from levisim.physics.material import Material
    from levisim.physics.particle import Sphere

    mat_table = {
        'graphite': ('Pyrolytic Graphite', 2260.0, -4.5e-4, 2.5e5),
        'bismuth':  ('Bismuth',            9780.0, -1.66e-4, 8.6e5),
        'diamond':  ('Diamond',            3515.0, -2.2e-5, 0.0),
        'silica':   ('Fused Silica',       2201.0, -1.128e-5, 0.0),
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

    mat = Material(mat_name, ρ=rho, χ_m=chi_m)
    particle = Sphere(r=radius_um * μm, material=mat)
    m = float(particle.m)
    g_acc = gravity_g * 9.80665
    d_gap = gap_mm * mm
    weight = m * g_acc

    if not multipole:
        source = LocalFieldExpansion(B0=(0.0, 0.0, B0), gradient=np.diag([bp, -2.0 * bp, bp]))
        mag_trap = MagneticTrap(source, shape_correction=shape_corr)
        K = mag_trap.stiffness((0.0, 0.0, 0.0), particle)
        kx, ky, kz = float(K[0, 0]), float(K[1, 1]), float(K[2, 2])
        y_eq = -(m * g_acc) / ky
        lev_margin = (ky * d_gap) / (m * g_acc) if g_acc > 0 else 999.0
        is_lev = abs(y_eq) < d_gap
        clearance = max(0.0, d_gap - abs(y_eq))
        trap_depth_J = (0.5 * ky * clearance ** 2) if is_lev else 0.0
        grad_eq = 2.0 * bp
        B_eq = float(np.hypot(2.0 * bp * y_eq, B0))

        def potential_of(y):
            return 0.5 * ky * y ** 2 + m * g_acc * y

        def field_of(y):
            return np.hypot(2.0 * bp * y, B0)
    else:
        # the quadrupole gradient at the field zero is ¼ √(15/π) |a2| / r0
        a2 = -(bp * d_gap) / (np.sqrt(15.0 / np.pi) / 4.0)
        source = MultipoleField({(2, -2): a2, (3, 1): a2 * a3_over_a2, (4, -4): a2 * a4_over_a2}, r0=d_gap)
        mag_trap = MagneticTrap(source, shape_correction=shape_corr)

        def at(y):
            return np.array([0.0, float(y), 0.0])

        # U is even in x and in z, so the equilibrium is on the vertical axis: Newton's method on
        # F_y(y) = F_magnetic,y - m g = 0 with the exact stiffness, started just below the field zero
        y_eq = -1.0 * μm if g_acc > 0 else 0.0
        converged = g_acc == 0
        for _ in range(80 if g_acc > 0 else 0):
            F_y = float(mag_trap.force(at(y_eq), 0.0, particle)[1]) - weight
            K_yy = float(mag_trap.stiffness(at(y_eq), particle)[1, 1])
            if not K_yy > 0:
                break
            step = F_y / K_yy
            y_eq += step
            if not np.isfinite(y_eq) or abs(y_eq) > 4.0 * d_gap:
                break
            if abs(step) < 1e-15 * d_gap:
                converged = True
                break
        # The expansion describes the field between the pole pieces only. A root beyond the pole
        # distance (the octupole term always supplies one, far outside) is not a trapping point: the
        # particle then rests on the lower pole piece, and the trap is described at that point.
        in_gap = bool(converged and abs(y_eq) < d_gap)
        if not in_gap and g_acc > 0:
            y_eq = -d_gap
        K = mag_trap.stiffness(at(y_eq), particle)
        kx, ky, kz = float(K[0, 0]), float(K[1, 1]), float(K[2, 2])

        def potential_of(y):
            return np.array([mag_trap.potential(at(yi), particle) for yi in np.atleast_1d(y)]) + weight * np.atleast_1d(y)

        def field_of(y):
            return np.array([np.linalg.norm(source.B(at(yi))) for yi in np.atleast_1d(y)])

        B_vec = source.B(at(y_eq))
        B_eq = float(np.linalg.norm(B_vec))
        # ∂|B|/∂y at the equilibrium
        grad_eq = float(abs(B_vec @ source.gradB(at(y_eq))[:, 1]) / B_eq) if B_eq > 0 else bp

        # levitation margin as in magnetic_trap_report: the largest upward magnetic force within ± r0
        # of the equilibrium on the vertical line through it, over the weight. Without an equilibrium
        # in the gap the line runs from the lower pole piece to the field zero, where the force is
        # everywhere short of the weight, so the margin is then below one.
        line = np.linspace(y_eq - d_gap, y_eq + d_gap, 801) if in_gap else np.linspace(-d_gap, 0.0, 801)
        F_up = [float(mag_trap.force(at(y), 0.0, particle)[1]) for y in line]
        lev_margin = float(max(0.0, np.nanmax(F_up)) / weight) if weight > 0 else 999.0
        is_lev = bool(in_gap and kx > 0 and ky > 0 and kz > 0)

        # trap depth: the lowest barrier along the six axis rays from the equilibrium to the pole distance
        trap_depth_J = 0.0
        if is_lev:
            r_eq = at(y_eq)
            U0 = mag_trap.potential(r_eq, particle) + weight * y_eq
            lowest = np.inf
            for e in (np.eye(3)[0], -np.eye(3)[0], np.eye(3)[1], -np.eye(3)[1], np.eye(3)[2], -np.eye(3)[2]):
                barrier = 0.0
                for i in range(1, 65):
                    r = r_eq + (i / 64.0) * d_gap * e
                    barrier = max(barrier, mag_trap.potential(r, particle) + weight * r[1] - U0)
                lowest = min(lowest, barrier)
            trap_depth_J = max(0.0, float(lowest))

    trap_depth_K = trap_depth_J / kB
    wx = float(np.sqrt(kx / m)) if kx > 0 else 0.0
    wy = float(np.sqrt(ky / m)) if ky > 0 else 0.0
    wz = float(np.sqrt(kz / m)) if kz > 0 else 0.0

    r = radius_um * μm
    Pgas = pressure_mbar * mbar
    vth = 500.0
    Gamma_gas = float((1.0 + np.pi / 8.0) * (1.0 / (rho * r)) * ((m_air * vth * Pgas) / (kB * temperature_K)))
    eddy_fac = (sigma * r * r) / (5.0 * rho) if (eddy_on and sigma > 0) else 0.0
    grad_x = grad_eq if multipole else bp
    grad_y = grad_eq if multipole else 2.0 * bp
    Gamma_eddy_x = eddy_fac * grad_x ** 2
    Gamma_eddy_y = eddy_fac * grad_y ** 2
    Gamma_eddy_z = 0.0 if multipole else Gamma_eddy_x
    # the plotted lines are never narrower than 0.05 Hz (see magnetic_physics.js)
    Gx = max(Gamma_gas + Gamma_eddy_x, 0.05 * Hz)
    Gy = max(Gamma_gas + Gamma_eddy_y, 0.05 * Hz)
    Gz = max(Gamma_gas + Gamma_eddy_z, 0.05 * Hz)

    fx_Hz, fy_Hz, fz_Hz = wx / Hz, wy / Hz, wz / Hz
    positive = [f for f in (fx_Hz, fy_Hz, fz_Hz) if f > 0]
    f_low = min(positive) if positive else 1.0
    f_high = max(positive) if positive else 10.0
    # the window opens below the lowest line however low that is (a weak trap has lines well under 1 Hz)
    f_min_Hz = max(1e-3, f_low * 0.15) if multipole else max(1e-3, min(max(0.2, fx_Hz * 0.15), fx_Hz * 0.5))
    f_max_Hz = max(20.0, f_high * 1.85) if multipole else max(20.0, fy_Hz * 1.85)
    f_Hz = _resonance_grid(f_min_Hz, f_max_Hz, num_points, [(fx_Hz, Gx / Hz), (fy_Hz, Gy / Hz), (fz_Hz, Gz / Hz)])
    ω = f_Hz * Hz
    floor = 1e-24

    Sxx = (4.0 * m * kB * temperature_K * Gx / (m * m)) / ((wx ** 2 - ω ** 2) ** 2 + (ω * Gx) ** 2) + floor
    Syy = (4.0 * m * kB * temperature_K * Gy / (m * m)) / ((wy ** 2 - ω ** 2) ** 2 + (ω * Gy) ** 2) + floor
    Szz = (4.0 * m * kB * temperature_K * Gz / (m * m)) / ((wz ** 2 - ω ** 2) ** 2 + (ω * Gz) ** 2) + floor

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
            'levitation_margin': float(lev_margin),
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
    Computes the two-tone coherent-scattering steady-state entanglement (RWA Lyapunov
    covariance, log-negativity E_N, PPT symplectic eigenvalue, cooperativity, and sweep)
    via ``levisim.multiphysics.two_tone``.
    """
    from levisim.analysis.gaussian_states import (
        log_negativity,
        mean_phonon_numbers,
        partially_transposed_symplectic_eigenvalues,
        purity as gaussian_purity,
    )
    from levisim.multiphysics.two_tone import (
        analytic_log_negativity,
        deplano2025_multitrap,
        quantum_cooperativity,
        two_tone_rwa_steady_state,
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

    def eval_pt(r_val: float):
        if r_val >= 0.999:
            return False, 0.0, 99.0, 999.0, 999.0, 0.0, 99.0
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
        duan_p = (Vm[0, 0] + Vm[2, 2] + 2.0 * Vm[0, 2]) + (Vm[1, 1] + Vm[3, 3] - 2.0 * Vm[1, 3])
        duan_m = (Vm[0, 0] + Vm[2, 2] - 2.0 * Vm[0, 2]) + (Vm[1, 1] + Vm[3, 3] + 2.0 * Vm[1, 3])
        return True, en, nu_t, float(n_ph[0]), float(n_ph[1]), pur, float(min(duan_p, duan_m) / 4.0)

    stable, en, nu_t, nx, ny, pur, duan_r = eval_pt(ratio)

    ratios = np.linspace(0.02, 0.94, num_sweep)
    en_rwa, en_an, nu_rwa, nu_an = [], [], [], []
    for rv in ratios:
        s_i, e_i, n_i, *_ = eval_pt(float(rv))
        en_rwa.append(e_i if s_i else 0.0)
        nu_rwa.append(min(3.0, n_i) if s_i else 3.0)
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
            'is_entangled': bool(stable and en > 1e-6),
            'E_N': en,
            'nu_tilde': nu_t,
            'nx': nx,
            'ny': ny,
            'purity': pur,
            'duan_ratio': duan_r,
            'cooperativity': C,
            'threshold_C': float(2.0 + 2.0 * np.sqrt(2.0) if fixed_power else 4.0),
            'squeezing_r': float(np.arctanh(ratio)) if ratio < 1.0 else None,
            'nu_bar_kHz': float(0.5 * (ox_kHz + oy_kHz)),
        },
    }


def compute_dark_focus_state(params: dict) -> dict:
    """
    Computes the optical bottle intensity, nonharmonic potential landscape, equilibrium
    non-Gaussian position PDF, and overdamped position PSD of a structured Dark Focus
    Tweezer (Almeida et al., Phys. Rev. Lett. 131, 163601 (2023); Melo et al.,
    Phys. Rev. Applied 14, 034069 (2020)).

    The beam is a coherent superposition of a Gaussian mode ``(l=0, p=0)`` and a
    Laguerre-Gauss mode ``(l=0, p=1)`` with relative phase ``theta`` (``180 deg`` for a
    dark focus surrounded by a bright barrier in all directions). When the particle
    refractive index is lower than the medium (``n_p < n_m``, ``m < 1``), the
    Clausius-Mossotti factor ``alpha = (m^2 - 1)/(m^2 + 2)`` is negative and the
    gradient force repels the sphere from high intensity into the dark core.
    """
    kB = 1.380649e-23
    c_light = 299792458.0

    power_mW = _float_param(params, 'power_mW', 18.0, min_value=0.5, max_value=500.0)
    wavelength_nm = _float_param(params, 'wavelength_nm', 780.0, min_value=400.0, max_value=1600.0)
    na = _float_param(params, 'na', 0.46, min_value=0.20, max_value=1.30)
    phase_deg = _float_param(params, 'phase_deg', 180.0, min_value=0.0, max_value=360.0)
    gauss_weight = _float_param(params, 'gauss_weight', 0.50, min_value=0.0, max_value=1.0)
    radius_nm = _float_param(params, 'radius_nm', 575.0, min_value=20.0, max_value=1200.0)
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
    if num_grid % 2 == 0:
        num_grid += 1

    lam = wavelength_nm * 1e-9
    R = radius_nm * 1e-9
    P0 = power_mW * 1e-3
    eta = viscosity_mPas * 1e-3
    theta = phase_deg * np.pi / 180.0
    kBT = kB * temperature_K

    # Beam geometry (Almeida et al. 2023, p. 1-2)
    w0 = lam / (np.pi * na)
    zR = n_medium * lam / (np.pi * na * na)
    W_bottle = 2.0 * w0
    H_bottle = 2.0 * zR
    I0 = 2.0 * P0 / (np.pi * w0 * w0)

    # Refractive index ratio and Clausius-Mossotti factor (negative for n_p < n_m)
    m = n_particle / n_medium
    alpha = (m * m - 1.0) / (m * m + 2.0)

    # Finite-size Mie overlap suppression (reduces to 1 in the Rayleigh limit R << w0)
    mie_factor = 1.0 / (1.0 + (R / w0) ** 2) ** 2
    V_scale = -(2.0 * np.pi * n_medium * (R ** 3) / c_light) * alpha * I0 * mie_factor

    wg = float(np.sqrt(max(0.0, gauss_weight)))
    wlg = float(np.sqrt(max(0.0, 1.0 - gauss_weight)))

    def norm_intensity(rho_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        zeta = z_arr / zR
        inv_1pz2 = 1.0 / (1.0 + zeta * zeta)
        xi2 = (rho_arr * rho_arr) / (w0 * w0) * inv_1pz2
        gouy = np.arctan(zeta)
        term_lg = 1.0 - 2.0 * xi2
        interference = wg * wg + (wlg * wlg) * (term_lg * term_lg) + 2.0 * wg * wlg * term_lg * np.cos(theta - 2.0 * gouy)
        return inv_1pz2 * np.exp(-2.0 * xi2) * np.maximum(0.0, interference)

    # Grids for radial (x in um) and axial (z in um) cuts
    x_max = 1.85 * w0
    z_max = 1.85 * zR
    x_m = np.linspace(-x_max, x_max, num_grid)
    z_m = np.linspace(-z_max, z_max, num_grid)
    zeros_arr = np.zeros_like(x_m)

    I_x_norm = norm_intensity(np.abs(x_m), zeros_arr)
    I_z_norm = norm_intensity(zeros_arr, z_m)
    I_origin_norm = float(norm_intensity(np.array([0.0]), np.array([0.0]))[0])

    # Potential relative to origin, in units of kBT
    V_x_kT = V_scale * (I_x_norm - I_origin_norm) / kBT
    V_z_kT = V_scale * (I_z_norm - I_origin_norm) / kBT

    # Find barrier height walking outward from origin (index mid)
    mid = num_grid // 2

    def find_barrier(V_half: np.ndarray, coord_half: np.ndarray) -> tuple[float, float, int]:
        # If potential slopes immediately negative near origin, origin is a local maximum (unstable)
        if len(V_half) > 2 and (V_half[1] < -1e-9 or V_half[2] < -1e-9):
            return 0.0, float(coord_half[0]), 0
        best_val = 0.0
        best_idx = 0
        for idx in range(1, len(V_half)):
            if V_half[idx] < -1e-6:
                break
            if V_half[idx] > best_val:
                best_val = float(V_half[idx])
                best_idx = idx
            elif best_val > 0.5 and V_half[idx] < best_val * 0.995:
                break
        return best_val, float(coord_half[best_idx]), best_idx

    bar_rho_kT, rho_bar_m, rho_bar_idx = find_barrier(V_x_kT[mid:], x_m[mid:])
    bar_z_kT, z_bar_m, z_bar_idx = find_barrier(V_z_kT[mid:], z_m[mid:])
    trap_depth_kT = min(bar_rho_kT, bar_z_kT)
    trapped = bool(trap_depth_kT >= 3.0)

    # Quartic & harmonic polynomial coefficients at origin (Eq. 2 at theta = pi, scaled by effective trap curvature)
    V_abs_J = abs(V_scale)
    kz_poly = 4.0 * V_abs_J / (zR ** 2) if (trapped and alpha < 0) else 0.0
    krz_poly = 4.0 * V_abs_J / ((w0 ** 2) * (zR ** 2)) if (trapped and alpha < 0) else 0.0
    kr_poly = 8.0 * V_abs_J / (w0 ** 4) if (trapped and alpha < 0) else 0.0

    # Stokes drag and thermal diffusion
    gamma0 = 6.0 * np.pi * eta * R
    D_th = kBT / gamma0

    # Equilibrium Boltzmann PDF P(x) and P(z) inside the optical bottle
    pdf_x_um = np.zeros_like(x_m)
    pdf_x_gauss_um = np.zeros_like(x_m)
    pdf_z_um = np.zeros_like(z_m)

    if trapped and rho_bar_idx >= 2 and z_bar_idx >= 2:
        sl_x = slice(mid - rho_bar_idx, mid + rho_bar_idx + 1)
        Vx_in = np.maximum(0.0, V_x_kT[sl_x])
        w_x = np.exp(-np.minimum(Vx_in, 700.0))
        Z_x = float(np.trapezoid(w_x, x_m[sl_x]))
        if Z_x > 0:
            p_x_m = w_x / Z_x
            x_in = x_m[sl_x]
            x2 = float(np.trapezoid((x_in ** 2) * p_x_m, x_in))
            x4 = float(np.trapezoid((x_in ** 4) * p_x_m, x_in))
            x_rms = float(np.sqrt(max(x2, 1e-30)))
            kurtosis_x = float(x4 / (x2 * x2) - 3.0) if x2 > 0 else 0.0
            pdf_x_um[sl_x] = p_x_m * 1e-6  # probability density in um^-1
            pdf_x_gauss_um = (1.0 / (np.sqrt(2.0 * np.pi) * (x_rms * 1e6))) * np.exp(-0.5 * ((x_m * 1e6) / (x_rms * 1e6)) ** 2)
        else:
            x_rms = w0
            kurtosis_x = 0.0

        sl_z = slice(mid - z_bar_idx, mid + z_bar_idx + 1)
        Vz_in = np.maximum(0.0, V_z_kT[sl_z])
        w_z = np.exp(-np.minimum(Vz_in, 700.0))
        Z_z = float(np.trapezoid(w_z, z_m[sl_z]))
        if Z_z > 0:
            p_z_m = w_z / Z_z
            z_in = z_m[sl_z]
            z2 = float(np.trapezoid((z_in ** 2) * p_z_m, z_in))
            z_rms = float(np.sqrt(max(z2, 1e-30)))
            pdf_z_um[sl_z] = p_z_m * 1e-6  # um^-1
        else:
            z_rms = zR

        k_eff_x = kBT / max(x_rms * x_rms, 1e-30)
        k_eff_z = kBT / max(z_rms * z_rms, 1e-30)
        fc_x_Hz = float(k_eff_x / (2.0 * np.pi * gamma0))
        fc_z_Hz = float(k_eff_z / (2.0 * np.pi * gamma0))
    else:
        x_rms = w0
        z_rms = zR
        kurtosis_x = 0.0
        k_eff_x = 0.0
        k_eff_z = 0.0
        fc_x_Hz = 0.0
        fc_z_Hz = 0.0

    # Overdamped Lorentzian PSDs (one-sided, m^2/Hz) on log-spaced frequency grid
    f_Hz = np.geomspace(f_min_Hz, f_max_Hz, num_freq)
    Sxx = D_th / ((np.pi ** 2) * (f_Hz ** 2 + fc_x_Hz ** 2)) + detection_floor
    Szz = D_th / ((np.pi ** 2) * (f_Hz ** 2 + fc_z_Hz ** 2)) + detection_floor
    Sbg = np.full_like(f_Hz, detection_floor)

    # Status message
    if trapped:
        status = 'TRAPPED IN DARK FOCUS'
    elif m >= 1.0:
        status = 'UNSTABLE (n_p >= n_m, ATTRACTIVE)'
    elif gauss_weight < 0.08:
        status = 'TRAP LOST (PURE LG BRIGHT CORE)'
    elif abs(phase_deg - 180.0) > 45.0:
        status = 'DARK CORE OPEN (PHASE DETUNED)'
    else:
        status = 'WEAK BARRIER (< 3 kBT)'

    return {
        'engine': 'python-levisim',
        'f_Hz': f_Hz.tolist(),
        'Sxx': Sxx.tolist(),
        'Szz': Szz.tolist(),
        'Sbg': Sbg.tolist(),
        'x_um': (x_m * 1e6).tolist(),
        'z_um': (z_m * 1e6).tolist(),
        'I_x_norm': I_x_norm.tolist(),
        'I_z_norm': I_z_norm.tolist(),
        'V_x_kT': V_x_kT.tolist(),
        'V_z_kT': V_z_kT.tolist(),
        'pdf_x_um': pdf_x_um.tolist(),
        'pdf_x_gauss_um': pdf_x_gauss_um.tolist(),
        'pdf_z_um': pdf_z_um.tolist(),
        'telemetry': {
            'trapped': trapped,
            'status': status,
            'm_ratio': float(m),
            'alpha_cm': float(alpha),
            'w0_um': float(w0 * 1e6),
            'zR_um': float(zR * 1e6),
            'bottle_width_um': float(W_bottle * 1e6),
            'bottle_height_um': float(H_bottle * 1e6),
            'dark_core_ratio': float(I_origin_norm),
            'barrier_rho_kT': float(bar_rho_kT),
            'barrier_z_kT': float(bar_z_kT),
            'trap_depth_kT': float(trap_depth_kT),
            'fc_x_Hz': float(fc_x_Hz),
            'fc_z_Hz': float(fc_z_Hz),
            'x_rms_nm': float(x_rms * 1e9),
            'z_rms_nm': float(z_rms * 1e9),
            'kurtosis_x': float(kurtosis_x),
            'kz_N_m': float(kz_poly),
            'krz_N_m3': float(krz_poly),
            'kr_N_m3': float(kr_poly),
            'k_eff_x_N_m': float(k_eff_x),
            'gamma_Ns_m': float(gamma0),
            'D_um2_s': float(D_th * 1e12),
            'rho_bar_um': float(rho_bar_m * 1e6),
            'z_bar_um': float(z_bar_m * 1e6),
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
        return status, 'application/json; charset=utf-8', json.dumps(obj).encode('utf-8'), 'no-cache'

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

        def _send_json(self, status: int, payload: dict):
            data = json.dumps(payload).encode('utf-8')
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
            logger.debug('levisim-web {} - ' + format, self.address_string(), *args)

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
    sys.stdout.write(f'levisim-web running at {url}\nPress Ctrl+C to stop.\n')
    sys.stdout.flush()
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info('Stopping levisim-web server')
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for ``levisim-web``."""
    parser = argparse.ArgumentParser(
        prog='levisim-web',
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
