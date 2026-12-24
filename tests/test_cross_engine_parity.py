"""
Unified 4-way cross-engine parity (Geometric Algebra `levisim.ga` & `docs/ga/`, Core Python
`levisim`, Web Labs JS `*_physics.js`, and Fortran `liblevisim_fortran`) plus core physics
invariants (Robertson-Schrödinger uncertainty positivity, Parseval spectrum-vs-covariance
consistency, and direct unit tests for `SpectralDensityTheory` and `Kick`).
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import NODE, node_json
from scipy.constants import hbar, k as kB
from scipy.integrate import trapezoid

from levisim.analysis.gaussian_states import is_physical, symplectic_eigenvalues
from levisim.analysis.spectral_density_theory import SpectralDensityTheory
from levisim.core.units import degrees, kHz, mbar, mm, ms, mW, nm, ns, μm
from levisim.multiphysics.covariance import (
    evolve_covariance,
    mode_index,
    product_state_covariance,
    steady_state_covariance,
)
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import (
    QuadratureSystem,
    lorentzian_filter,
    output_mode_covariance,
)
from levisim.multiphysics.two_tone import (
    deplano2025_multitrap,
    two_tone_rwa_steady_state,
    two_tone_steady_state,
)
from levisim.multiphysics.utils.shelf import (
    DEFAULT_cavity_kwargs,
    DEFAULT_gas_kwargs,
    PHASE_EQUAL_toy_params,
)
from levisim.physics import Bead, Dumbbell, Gas, Kick, Trap, Tweezer
from levisim.physics.dark_focus import DarkFocusTweezer
from levisim.physics.fields.electric import PaulTrap, mathieu_characteristic_exponent
from levisim.physics.fields.magnetic import MagneticTrap
from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
from levisim.physics.focussing_optics import FocussingOptics
from levisim.physics.interactions import Coulomb
from levisim.physics.material import Material
from levisim.physics.materials import FUSED_SILICA
from levisim.physics.particle import Sphere, body_axis_to_quaternion
from levisim.web.server import STATIC_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent
GA_DIR = REPO_ROOT / 'docs' / 'ga'
FORTRAN_PYTHON_DIR = REPO_ROOT / 'fortran' / 'python'
HAS_NUMGA = importlib.util.find_spec('numga') is not None
LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL

requires_ga_docs = pytest.mark.skipif(not (GA_DIR / 'index.html').is_file(), reason='docs/ga not present (sdist/wheel run)')


def _load_ga_data(filename: str) -> dict:
    text = (GA_DIR / 'data' / filename).read_text(encoding='utf-8')
    _, payload = text.split(' = ', 1)
    return json.loads(payload.rstrip(';\n'))


def _decode8(packed: dict) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(packed['b8']), dtype=np.uint8).astype(float)
    return packed['lo'] + raw * (packed['hi'] - packed['lo']) / 255.0


def _try_load_fortran():
    if str(FORTRAN_PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(FORTRAN_PYTHON_DIR))
    try:
        import levisim_fortran as lf
        lf.load_library()
        return lf
    except Exception:
        return None


# ==================================================================================================
# 1. Tier-1 GA Parity (zero `numga`: docs/ga/data/*.js + docs/ga/js/*.js vs Python, Web JS, Fortran)
# ==================================================================================================
@requires_ga_docs
def test_ga_index_script_hashes_match_disk():
    """Every ?v=<8-hex> script tag in docs/ga/index.html matches SHA-256 of its file on disk."""
    html = (GA_DIR / 'index.html').read_text(encoding='utf-8')
    tags = re.findall(r'<script src="((?:js|data)/[a-z]+\.js)\?v=([0-9a-f]{8})"></script>', html)
    # every scene script and data file on disk is loaded, each once
    on_disk = sorted(p.relative_to(GA_DIR).as_posix() for d in ('js', 'data') for p in (GA_DIR / d).glob('*.js'))
    assert sorted(path for path, _ in tags) == on_disk
    for rel_path, expected_hash in tags:
        actual = hashlib.sha256((GA_DIR / rel_path).read_bytes()).hexdigest()[:8]
        assert actual == expected_hash, f'Stale script hash for {rel_path}: {expected_hash} != {actual} (run stamp_scripts.py)'


@requires_ga_docs
def test_ga_browser_scenes_startup_self_checks_pass():
    """All 8 self-checking docs/ga/js/*.js scenes report canvas.dataset.check === 'ok' in Node.js."""
    if NODE is None:
        pytest.skip('node is not installed')
    ga_dir_js = json.dumps(str(GA_DIR))
    out = node_json(f"""
    import fs from 'fs';
    import vm from 'vm';
    import path from 'path';

    const GA_DIR = {ga_dir_js};
    const elements = {{}};
    const noop = () => {{}};
    function makeCtx(canvas) {{
      return new Proxy({{ canvas }}, {{
        get(t, k) {{
          if (k in t) return t[k];
          if (k === 'createImageData') return (w, h) => ({{ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }});
          if (k === 'createLinearGradient' || k === 'createRadialGradient') return () => ({{ addColorStop: noop }});
          if (k === 'measureText') return (s) => ({{ width: 6 * String(s).length }});
          return noop;
        }},
        set(t, k, v) {{ t[k] = v; return true; }},
      }});
    }}
    function makeEl(id) {{
      const el = {{
        id, dataset: {{}}, style: {{}}, value: '0', hidden: false, disabled: false,
        textContent: '', innerHTML: '', width: 320, height: 320,
        clientWidth: 320, clientHeight: 320,
        classList: {{ add: noop, remove: noop, toggle: noop, contains: () => false }},
        addEventListener: noop, setAttribute: noop, getAttribute: () => null,
        querySelector: () => null, querySelectorAll: () => [],
        getBoundingClientRect: () => ({{ left: 0, top: 0, width: 320, height: 320 }}),
      }};
      el.getContext = () => makeCtx(el);
      return el;
    }}
    const sandbox = {{
      console, Math, Array, Object, Number, String, Boolean, JSON, Date, RegExp, Error,
      Float32Array, Float64Array, Uint8Array, Uint8ClampedArray, Uint32Array, Int16Array,
      isFinite, isNaN, parseFloat, parseInt, Infinity, NaN,
      atob: (s) => Buffer.from(s, 'base64').toString('binary'),
      devicePixelRatio: 1,
      matchMedia: () => ({{ matches: false, addEventListener: noop }}),
      requestAnimationFrame: () => 0,
      cancelAnimationFrame: noop,
      addEventListener: noop,
      location: {{ hash: '' }},
      document: {{
        documentElement: {{ dataset: {{}}, style: {{}}, getAttribute: () => null, setAttribute: noop }},
        getElementById: (id) => (elements[id] ||= makeEl(id)),
        querySelector: () => null,
        querySelectorAll: () => [],
        createElement: (tag) => makeEl(tag),
        addEventListener: noop,
        hidden: true,
      }},
    }};
    sandbox.window = sandbox;
    const ctx = vm.createContext(sandbox);
    const files = [
      'data/focus.js', 'data/scatter.js', 'data/noise.js', 'data/array.js', 'data/more.js',
      'js/ga.js', 'js/focus.js', 'js/noise.js', 'js/array.js', 'js/dark.js',
      'js/paul.js', 'js/magnetic.js', 'js/binding.js', 'js/libration.js',
    ];
    for (const rel of files) {{
      vm.runInContext(fs.readFileSync(path.join(GA_DIR, rel), 'utf8'), ctx, {{ filename: rel }});
    }}
    const checked = ['focus', 'noise', 'array', 'dark', 'paul', 'magnetic', 'binding', 'libration'];
    const status = Object.fromEntries(checked.map(name => [name, elements[name + '-canvas'].dataset.check || 'missing']));
    console.log(JSON.stringify(status));
    """)
    for name, status in out.items():
        assert status == 'ok', f'docs/ga/js/{name}.js startup check failed: {status}'


@requires_ga_docs
def test_ga_array_heterodyne_folding_bug1_regression():
    """BUG-1 regression: docs/ga/js/array.js folds S_het(f) = S_aa(Ω_het - f) + S_aa(Ω_het + f) - 1."""
    src = (GA_DIR / 'js' / 'array.js').read_text(encoding='utf-8')
    assert 'Saa(data, state.het - f) + Saa(data, state.het + f) - 1' in src
    assert 'Saa(data, -f - state.het)' not in src

    arr = _load_ga_data('array.js')
    het_lo, het_hi, het_n = arr['het_kHz']
    f_grid = np.linspace(het_lo, het_hi, het_n)
    entry = arr['models']['equal']['1']
    s_aa = 10.0 ** _decode8(entry['log10_Saa'])
    f_bright = entry['modes'][0]['f']  # ~286.7 kHz

    def eval_saa(f_val):
        return float(np.interp(np.clip(f_val, het_lo, het_hi), f_grid, s_aa))

    def s_het(het_kHz, f_val):
        return eval_saa(het_kHz - f_val) + eval_saa(het_kHz + f_val) - 1.0

    # At Ω_het = 100 kHz: anti-Stokes peak at f = |100 - f_b| ≈ 186.7 kHz must be stronger than Stokes at 100 + f_b
    anti_stokes = s_het(100.0, abs(100.0 - f_bright))
    stokes = s_het(100.0, 100.0 + f_bright)
    assert anti_stokes > 2.5 * stokes and anti_stokes > 5.0
    # At Ω_het = 0 kHz: both sidebands fold onto f_bright -> S_aa(+f_b) + S_aa(-f_b) - 1
    assert s_het(0.0, f_bright) == pytest.approx(eval_saa(f_bright) + eval_saa(-f_bright) - 1.0, rel=1e-12)
    assert s_het(0.0, f_bright) > anti_stokes


@requires_ga_docs
def test_ga_paul_conangla_density_bug6_regression():
    """BUG-6 regression: docs/ga/js/paul.js uses FUSED_SILICA density 2201 kg/m³, not 1850."""
    src = (GA_DIR / 'js' / 'paul.js').read_text(encoding='utf-8')
    assert '1850' not in src
    assert '2201' in src


@requires_ga_docs
def test_ga_paul_sign_traps_quartic_scaling_and_export_script():
    """A-19 & A-32 regressions: paul.js E-field/acceleration sign, traps.js dark-focus scaling, export_scenes.py."""
    paul_src = (GA_DIR / 'js' / 'paul.js').read_text(encoding='utf-8')
    assert '-(state.a + c) * p.x' in paul_src
    assert '-(-state.a - c) * p.y' in paul_src
    assert '-(a + 2 * q * Math.cos(2 * t))' in paul_src

    traps_src = (GA_DIR / 'js' / 'traps.js').read_text(encoding='utf-8')
    # the corner frequencies k/(2πγ) of the 250 nm sphere go as the power: averaged over it, the light is harmonic in both directions
    # (√K for the radial one belongs to the quartic well of a point dipole)
    assert 'f0 * (tile.overdamped ? K : Math.sqrt(K))' in traps_src
    sphere = Bead(r=250 * nm, λ=780 * nm, εr=1.45**2)
    once, twice = DarkFocusTweezer(Power=18 * mW).analyze(sphere), DarkFocusTweezer(Power=36 * mW).analyze(sphere)
    for corner in ('fc_x_Hz', 'fc_z_Hz'):
        assert twice[corner] / once[corner] == pytest.approx(2.0, rel=0.06)

    export_src = (REPO_ROOT / 'docs' / 'guide' / 'scripts' / 'ga' / 'export_scenes.py').read_text(encoding='utf-8')
    assert '8.8541878128e-12' not in export_src
    assert 'from levisim.core.constants import ε0' in export_src
    assert 'libration.torque(libration.polarisability(α_perp, α_par, θ), circular_field, k=kλ)' in export_src


@requires_ga_docs
def test_ga_focus_gas_and_axial_ratio_parity():
    """GA_FOCUS gas constant matches Core Python to 1e-12, and axial_ratio fixes BUG-2."""
    focus = _load_ga_data('focus.js')
    bead = Bead(λ=1064 * nm, r=100 * nm)
    rate = float(np.asarray(bead.translational_damping_tensor(Gas(P=1 * mbar, T=300.0)))[0, 0])
    density = bead.m / (4 / 3 * np.pi * bead.r**3)
    k_py = rate / (2 * np.pi) * density * bead.r
    assert focus['gas']['k_Hz_kg_per_m2_mbar'] == pytest.approx(k_py, rel=1e-12, abs=0)

    # BUG-2 regression on exported axial_ratio: NA=0.60, 0.65 are stably trapped (> 1); NA=0.30, 0.40 are < 1
    ratios = dict(zip(focus['trap']['NA'], focus['trap']['axial_ratio']))
    assert ratios[0.3] < 0.5 and ratios[0.4] < 0.8
    assert ratios[0.6] > 1.3 and ratios[0.65] > 1.6 and ratios[0.95] > 4.0

    # Verify Richards-Wolf check values at focus against FocussingOptics
    optics = FocussingOptics(NA=0.77)
    check = focus['check']['NA']['0.77']
    center_idx = 6 * 9 + 4  # middle of 13x9 grid -> (0, 0)
    assert check['Ex_re'][center_idx] == pytest.approx(1.0, abs=1e-6)
    assert check['Hy_re'][center_idx] == pytest.approx(1.0, abs=1e-6)
    assert check['Sz'][center_idx] == pytest.approx(0.5, abs=1e-6)
    assert optics.NA == focus['NA_default']


@requires_ga_docs
def test_ga_more_traps_parity():
    """Exported GA_MORE dark, paul, magnetic, and libration data match Core Python levisim."""
    more = _load_ga_data('more.js')

    # Dark focus (the beam of Almeida 2023 with a sphere of 250 nm)
    dft, dft_bead = DarkFocusTweezer(), Bead(r=250 * nm, λ=780 * nm, εr=1.45**2)
    rho = np.array(more['dark']['check']['rho_over_w0']) * dft.w0
    z = np.array(more['dark']['check']['z_over_zR']) * dft.zR
    R, Z = np.meshgrid(rho, z)
    u_ga = np.array(more['dark']['check']['re']) + 1j * np.array(more['dark']['check']['im'])
    np.testing.assert_allclose(np.abs(u_ga)**2, dft.normalized_intensity(R, Z).ravel(), atol=5e-6)
    np.testing.assert_allclose(more['dark']['check']['mean'], dft.mean_intensity(R, Z, dft_bead).ravel(), atol=1e-6)
    assert more['dark']['potential_scale_kT'] == pytest.approx(float(dft.potential_scale(dft_bead)) / (kB * 300), rel=1e-9, abs=0)
    report = dft.analyze(dft_bead)
    for key in ('krz_N_m3', 'trap_depth_kT', 'fc_x_Hz', 'fc_z_Hz', 'D_m2_s'):
        assert more['four']['dark_report'][key] == pytest.approx(float(report[key]), rel=1e-6, abs=0)

    # Paul trap (Conangla 2020)
    conangla_p = Sphere(r=100 * nm, material=FUSED_SILICA, charge=150, λ=1064 * nm)
    paul = PaulTrap.ring(900, 20 * kHz, r0=1 * mm, axis='x', κ_geom=0.5)
    _, q_c = paul.mathieu_parameters(conangla_p)
    assert more['paul']['conangla']['q'] == pytest.approx(abs(float(q_c[0])), abs=1e-4)
    assert more['paul']['conangla']['rho'] == pytest.approx(float(conangla_p.ρ), abs=1e-6)
    assert more['paul']['conangla']['secular_kHz'] == pytest.approx(
        float(paul.secular_frequencies(conangla_p, order='exact')[0] / kHz), abs=1e-4,
    )
    for a, q, beta_ga in more['paul']['check']:
        assert beta_ga == pytest.approx(mathieu_characteristic_exponent(a, q), abs=1e-6)

    # Diamagnetic levitation (4 materials at 380 T/m)
    for key, entry in more['magnetic']['materials'].items():
        # entry['chi'] is the effective sphere susceptibility χ = χ_m / (1 + χ_m / 3)
        χ_m = entry['chi'] / (1.0 - entry['chi'] / 3.0)
        sphere = Sphere(r=5 * μm, material=Material(entry['name'], ρ=entry['rho'], χ_m=χ_m))
        trap = MagneticTrap(LocalFieldExpansion(gradient=np.diag([380.0, -760.0, 380.0])))
        ω_y = np.sqrt(trap.stiffness((0, 0, 0), sphere)[1, 1] / sphere.m)
        assert entry['f_y_Hz_at_380'] == pytest.approx(ω_y / (2 * np.pi), abs=1e-4), key

    # Libration frequency (van der Laan 2021)
    λ = 1565 * nm
    w0 = λ / (np.pi * 0.7)
    dumbbell = Dumbbell(68 * nm, material=FUSED_SILICA, λ=λ, orientation=body_axis_to_quaternion((0, 1, 0)))
    trap_lib = Trap(tweezer=Tweezer(λ=λ, wx0=w0, wy0=w0, Power=1.05), bead=dumbbell)
    assert more['libration']['f_lib_kHz'] == pytest.approx(max(trap_lib.Ωθ.values()) / kHz, abs=0.02)


@requires_ga_docs
def test_ga_directional_noise_3way_parity():
    """GA_NOISE Cxy & Qxy agree to machine precision with Core Python and Web Labs tweezer_physics.js."""
    noise = _load_ga_data('noise.js')
    trap = Trap()
    theory = trap.theory
    f_kHz = np.array(noise['check']['f_kHz'])
    ω = f_kHz * kHz

    np.testing.assert_allclose(noise['check']['Cxy'], theory.Cxy(ω), rtol=1e-12)
    np.testing.assert_allclose(noise['check']['Qxy'], theory.Qxy(ω), rtol=1e-12)

    if NODE is not None:
        js_mod = json.dumps((STATIC_DIR / 'free_space_tweezer' / 'tweezer_physics.js').as_uri())
        out = node_json(f"""
        import {{ computeTweezerSpectraJS }} from {js_mod};
        const res = computeTweezerSpectraJS({{
          f_min_kHz: {float(f_kHz[0])}, f_max_kHz: {float(f_kHz[-1])}, num_points: 53,
        }});
        console.log(JSON.stringify({{ f: res.f_kHz, Cxy: res.Cxy, Qxy: res.Qxy }}));
        """)
        ω_js = np.array(out['f']) * kHz
        np.testing.assert_allclose(out['Cxy'], theory.Cxy(ω_js), rtol=1e-11)
        np.testing.assert_allclose(out['Qxy'], theory.Qxy(ω_js), rtol=1e-11)


@requires_ga_docs
@pytest.mark.parametrize('N', [4, 8])
def test_ga_array_comb_4way_parity(N):
    """4-way parity for PRR 8 comb (N=4, 8): GA_ARRAY vs Core Python MultiTrap, Web Labs JS, and Fortran."""
    arr = _load_ga_data('array.js')
    entry = arr['models']['equal'][str(N)]
    spacing = arr['spacing_kHz']
    f_het = np.linspace(arr['het_kHz'][0], arr['het_kHz'][1], arr['het_kHz'][2])
    ω_sample = np.array([-300.0, -150.0, 0.0, 150.0, 300.0]) * kHz

    mtrap = MultiTrap(
        num_traps=N, Cartesian_axes_per_trap=2,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(
            Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=spacing * (2 * N - 1) * kHz,
            toy_gx=-40 * kHz, toy_gy=-40 * kHz,
        ),
        ω_range=ω_sample,
    )

    # 1. Core Python eigenvalues vs GA_ARRAY exported bright & dark modes
    drift = mtrap.drift_eigenvalues
    lower = drift[drift.imag < -1e-6 * kHz]
    cavity_idx = int(np.argmin(lower.real))
    mech = np.delete(lower, cavity_idx)
    mech = mech[np.argsort(-mech.imag)]
    ga_f = np.array([m['f'] for m in entry['modes']])
    ga_w = np.array([m['width'] for m in entry['modes']])
    np.testing.assert_allclose(ga_f, -mech.imag / kHz, atol=2e-3)
    np.testing.assert_allclose(ga_w, -2 * mech.real / kHz, atol=2e-3)

    # 2. Core Python LAM heterodyne spectrum vs GA_ARRAY exported log10_Saa
    s_aa_py = np.real(mtrap.heterodyne_spectrum(LAM))
    s_aa_ga = 10.0 ** np.interp(ω_sample / kHz, f_het, _decode8(entry['log10_Saa']))
    # 8-bit log10 quantisation has step ~0.04 in log10 (~10% linear tolerance)
    np.testing.assert_allclose(np.log10(s_aa_ga), np.log10(s_aa_py), atol=0.06)

    # 3. Web Labs cavity_physics.js comb eigenvalues vs Core Python
    if NODE is not None:
        js_mod = json.dumps((STATIC_DIR / 'coherent_scattering_cavity' / 'cavity_physics.js').as_uri())
        out = node_json(f"""
        import {{ computeCavitySpectraJS }} from {js_mod};
        const res = computeCavitySpectraJS({{
          mode: 'comb', num_traps: {N}, axes: 2,
          comb_mid_kHz: 300.0, comb_span_kHz: {spacing * (2 * N - 1):.12f},
          comb_g_kHz: -40.0, phi2_deg: 0.0,
          delta_kHz: -450.0,
          f_min_kHz: 100.0, f_max_kHz: 400.0, num_points: 32,
        }});
        console.log(JSON.stringify({{ eigs: res.eigenvalues }}));
        """)
        js_lower = [e for e in out['eigs'] if e['im_kHz'] < -1e-6]
        cav_idx = int(np.argmin([e['re'] for e in js_lower]))
        js_mech = [e for i, e in enumerate(js_lower) if i != cav_idx]
        js_mech.sort(key=lambda e: -e['im_kHz'])
        js_f = np.array([-e['im_kHz'] for e in js_mech])
        js_w = np.array([-2.0 * e['re'] / kHz for e in js_mech])
        np.testing.assert_allclose(js_f, -mech.imag / kHz, atol=1e-2)
        np.testing.assert_allclose(js_w, -2 * mech.real / kHz, atol=1e-2)

    # 4. Fortran shared library (if built locally / in CI) vs Core Python
    lf = _try_load_fortran()
    if lf is not None:
        f_eigs = lf.cavity_drift_eigenvalues(mtrap)
        f_lower = f_eigs[f_eigs.imag < -1e-6 * kHz]
        f_mech = np.delete(f_lower, int(np.argmin(f_lower.real)))
        f_mech = f_mech[np.argsort(-f_mech.imag)]
        np.testing.assert_allclose(f_mech, mech, rtol=1e-11, atol=1e-9 * kHz)
        f_spec = lf.cavity_spectra(mtrap, method='lam')
        np.testing.assert_allclose(f_spec['heterodyne'], s_aa_py, rtol=1e-12)


# ==================================================================================================
# 2. Tier-2 `numga` Direct 4-Way Parity (runs whenever `levisim[ga]` is installed)
# ==================================================================================================
@pytest.mark.ga
@pytest.mark.skipif(not HAS_NUMGA, reason='numga optional dependency not installed')
def test_ga_numga_4way_array_and_noise_parity():
    """Direct levisim.ga.array_modes & directional_noise match Python, Web JS, and Fortran to ~1e-12."""
    from levisim.ga import array_modes, directional_noise

    ω = np.linspace(-350, 350, 15) * kHz
    mtrap = MultiTrap(
        num_traps=4, Cartesian_axes_per_trap=2,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=(100 / 15) * 7 * kHz, toy_gx=-40 * kHz, toy_gy=-40 * kHz),
        ω_range=ω,
    )
    Ω, Γ, g, Δ, κ = array_modes.from_multitrap(mtrap)
    occ = 1.0 / np.expm1(hbar * Ω / (kB * DEFAULT_gas_kwargs['T']))
    s_ga = array_modes.output_spectrum(Ω, Γ, g, Δ, κ, occ, ω)
    s_py = np.real(mtrap.heterodyne_spectrum(LAM))
    np.testing.assert_allclose(s_ga, s_py, rtol=1e-12)

    lf = _try_load_fortran()
    if lf is not None:
        np.testing.assert_allclose(s_ga, lf.cavity_spectra(mtrap, method='lam')['heterodyne'], rtol=1e-12)

    trap = Trap()
    ω_n = np.linspace(125, 165, 9) * kHz
    S = directional_noise.spectral_map(trap, ω_n)
    np.testing.assert_allclose(np.real(directional_noise.cross_spectrum(S)), trap.theory.Cxy(ω_n), rtol=1e-12)
    np.testing.assert_allclose(directional_noise.circulation(S), trap.theory.Qxy(ω_n), rtol=1e-12)


# ==================================================================================================
# 3. Physics Invariants: Robertson-Schrödinger Positivity & Parseval Consistency
# ==================================================================================================
def _assert_physical_covariance(V, label=''):
    V = np.asarray(V, dtype=float)
    assert V.ndim == 2 and V.shape[0] == V.shape[1] and V.shape[0] % 2 == 0, label
    np.testing.assert_allclose(V, V.T, rtol=0, atol=1e-10 * max(1.0, np.abs(V).max()), err_msg=label)
    assert is_physical(V), f'Robertson-Schrödinger violated for {label}: ν = {symplectic_eigenvalues(V)}'
    assert np.all(symplectic_eigenvalues(V) >= 1.0 - 1e-7), label


def test_robertson_schrodinger_positivity_steady_state_and_evolution():
    """V == V^T and V + i Ω >= 0 (ν_k >= 1) hold for steady_state_covariance and evolve_covariance."""
    systems = [
        ('toy 2x2', MultiTrap(
            num_traps=2, Cartesian_axes_per_trap=2, toy_params=PHASE_EQUAL_toy_params,
            gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        )),
        ('physical 2x2 off-node', MultiTrap(
            num_traps=2, Cartesian_axes_per_trap=2, φn_dict={2: 30 * degrees},
            gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        )),
        ('coulomb pair', MultiTrap(
            num_traps=2, Cartesian_axes_per_trap=1,
            beads=[Sphere(r=70 * nm, charge=50), Sphere(r=70 * nm, charge=50)],
            trap_positions=[(0, 0, 0), (5 * μm, 0, 0)], φn_dict={2: 20 * degrees},
            interactions=[Coulomb()], gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        )),
    ]
    for name, mtrap in systems:
        assert mtrap.is_stable, name
        V_ss = steady_state_covariance(mtrap)
        _assert_physical_covariance(V_ss, f'{name} steady_state')
        V_heated = steady_state_covariance(mtrap, extra_heating={'x1': 1e3})
        _assert_physical_covariance(V_heated, f'{name} extra_heating')

        V0 = product_state_covariance(mtrap, occupations=1.0, cavity=True)
        times = np.linspace(0.0, 2e-4, 5)
        traj = evolve_covariance(mtrap, V0, times, cavity=True)
        for idx, V_t in enumerate(traj):
            _assert_physical_covariance(V_t, f'{name} evolve t[{idx}]')


def test_robertson_schrodinger_positivity_two_tone_and_output_modes():
    """Robertson-Schrödinger positivity holds across RWA/Floquet two-tone states and filtered output modes."""
    mtrap = deplano2025_multitrap()
    stable_rwa, _, V_rwa = two_tone_rwa_steady_state(mtrap, 0.5)
    assert stable_rwa
    _assert_physical_covariance(V_rwa, 'two_tone_rwa_steady_state')
    floq = two_tone_steady_state(mtrap, 0.5, num_samples=4)
    assert floq.stable
    for idx, V_t in enumerate(floq.covariances):
        _assert_physical_covariance(V_t, f'two_tone_steady_state[{idx}]')
    for idx, V_m in enumerate(floq.mechanical_covariances):
        _assert_physical_covariance(V_m, f'two_tone_steady_state_mech[{idx}]')

    # Filtered propagating output modes
    mtrap_out = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=2, toy_params=PHASE_EQUAL_toy_params,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
    )
    sys_q = QuadratureSystem.from_multitrap(mtrap_out)
    V_out = output_mode_covariance(sys_q, 'cavity', lorentzian_filter(150 * kHz, 20 * kHz), panels=600)
    _assert_physical_covariance(V_out, 'output_mode_covariance')


def test_parseval_multitrap_spectrum_matches_steady_state_covariance():
    """Parseval identity: ∫_{-∞}^{∞} S_{q_i q_i}(ω) dω / (2π) == V_{X_i X_i} for coupled MultiTrap."""
    # Broad enough damping so the Lorentzian tails integrate cleanly on a modest grid
    toy = dict(
        Ω_model='custom',
        toy_Ωjn_dict={'x1': 120 * kHz, 'y1': 140 * kHz},
        gjn_dict={'x1': -15 * kHz, 'y1': -12 * kHz},
        use_Γ_formula=False,
        Γjn_dict={'x1': 8 * kHz, 'y1': 10 * kHz},
        T=10.0,
    )
    # Use a dense uniform grid spanning well past both resonances
    ω = np.linspace(-800, 800, 16001) * kHz
    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=2, toy_params=toy,
        cavity_kwargs=dict(DEFAULT_cavity_kwargs, Δ=-200 * kHz, κ=150 * kHz),
        ω_range=ω,
    )
    assert mtrap.is_stable
    V = steady_state_covariance(mtrap)
    for label in mtrap.labels:
        S_qq = np.real(mtrap.position_power_spectrum(label, LAM, zpf_scaled=True))
        integral = trapezoid(S_qq, ω) / (2 * np.pi)
        m = mode_index(mtrap, label)
        # V[2m, 2m] = ⟨X_m^2⟩ with X_m = b_m + b_m†; S_qq(ω) is the two-sided PSD of q_m = b_m + b_m†
        assert integral == pytest.approx(V[2 * m, 2 * m], rel=2e-2), (label, integral, V[2 * m, 2 * m])


# ==================================================================================================
# 4. Direct Unit Tests for SpectralDensityTheory & Kick
# ==================================================================================================
def test_spectral_density_theory_direct_invariants_and_bendat_piersol():
    """Direct unit tests of SpectralDensityTheory: Parseval, one/two-sided, θxy, γxy, Bendat-Piersol."""
    trap = Trap(β=np.sqrt(2.0), ψ=np.pi / 4, Γ_fbx=15 * kHz, Γ_fby=15 * kHz, Γ_fbz=5 * kHz)
    t_one = SpectralDensityTheory(
        trap.bead.m, trap.Ωx, trap.Ωy, trap.Ωz, trap.Γx, trap.Γy, trap.Γz,
        np.sqrt(trap.Sth), trap.β, trap.ψ, one_sided=True, nd=25,
    )
    t_two = SpectralDensityTheory(
        trap.bead.m, trap.Ωx, trap.Ωy, trap.Ωz, trap.Γx, trap.Γy, trap.Γz,
        np.sqrt(trap.Sth), trap.β, trap.ψ, one_sided=False, nd=25,
    )
    f = np.linspace(0.0, 800e3, 80_001)
    ω = 2 * np.pi * f

    # Exact factor of 2 between one-sided and two-sided spectral densities
    np.testing.assert_allclose(t_one.Sxx(ω), 2.0 * t_two.Sxx(ω), rtol=1e-14)
    np.testing.assert_allclose(t_one.Syy(ω), 2.0 * t_two.Syy(ω), rtol=1e-14)
    np.testing.assert_allclose(t_one.Szz(ω), 2.0 * t_two.Szz(ω), rtol=1e-14)
    np.testing.assert_allclose(t_one.Sxy(ω), 2.0 * t_two.Sxy(ω), rtol=1e-14)
    np.testing.assert_allclose(t_one.Cxy(ω), np.real(t_one.Sxy(ω)), rtol=1e-14)
    np.testing.assert_allclose(t_one.Qxy(ω), -np.imag(t_one.Sxy(ω)), rtol=1e-14)
    np.testing.assert_allclose(t_one.θxy(ω), np.angle(t_one.Sxy(ω)), rtol=1e-14)

    # Parseval equipartition integral: ∫_0^∞ S_jj(f) df == kB T_eff,j / (m Ω_j²)
    for axis, S_fn in (('x', t_one.Sxx), ('y', t_one.Syy), ('z', t_one.Szz)):
        var_int = trapezoid(S_fn(ω), f)
        var_eq = kB * trap.T_eff[axis] / (trap.bead.m * trap.Ωj[axis]**2)
        assert var_int == pytest.approx(var_eq, rel=2e-3, abs=0), axis

    # Coherence and Bendat-Piersol standard deviations
    assert 0.0 < t_one.γxy < 1.0
    ω_probe = np.array([trap.Ωx, 0.5 * (trap.Ωx + trap.Ωy), trap.Ωy])
    np.testing.assert_allclose(t_one.σSxx(ω_probe), t_one.Sxx(ω_probe) / 5.0, rtol=1e-14)
    np.testing.assert_allclose(t_one.σSyy(ω_probe), t_one.Syy(ω_probe) / 5.0, rtol=1e-14)
    np.testing.assert_allclose(t_one.σSxy(ω_probe)**2, t_one.Sxx(ω_probe) * t_one.Syy(ω_probe) / 25.0, rtol=1e-14)
    # σCxy² + σQxy² == σSxy² identically
    np.testing.assert_allclose(t_one.σCxy(ω_probe)**2 + t_one.σQxy(ω_probe)**2, t_one.σSxy(ω_probe)**2, rtol=1e-14)


def test_kick_force_element_unit_invariants():
    """Direct unit tests of Kick: active window, gas=None error, exact impulse K*pth, stiffness, info_str."""
    gas = Gas(P=1e-3 * mbar, T=300.0)
    bead = Bead()
    kick = Kick(start=1.0 * ms, duration=200 * ns, K=12.0, θ=30 * degrees)

    assert not kick.is_active(0.999 * ms)
    assert kick.is_active(1.0 * ms)
    assert kick.is_active(1.0 * ms + 100 * ns)
    assert not kick.is_active(1.0 * ms + 200 * ns)

    # Inactive returns zero without needing gas; active without gas raises ValueError
    np.testing.assert_array_equal(kick.force(np.zeros(3), 0.5 * ms, bead), np.zeros(3))
    with pytest.raises(ValueError, match='needs the gas'):
        kick.force(np.zeros(3), 1.0 * ms + 50 * ns, bead, gas=None)

    # Exact impulse ∫ F dt == K * gas.pth * (cos θ, sin θ, 0)
    F = kick.force(np.zeros(3), 1.0 * ms + 50 * ns, bead, gas=gas)
    impulse = F * kick.duration
    expected_impulse = kick.K * gas.pth * np.array([np.cos(kick.θ), np.sin(kick.θ), 0.0])
    np.testing.assert_allclose(impulse, expected_impulse, rtol=1e-14)

    np.testing.assert_array_equal(kick.stiffness(np.zeros(3), bead), np.zeros((3, 3)))
    assert 'Kick(' in kick.info_str and 'Kick(' in repr(kick)
