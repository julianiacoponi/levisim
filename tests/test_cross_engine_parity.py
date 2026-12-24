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
from scipy.constants import epsilon_0 as ε0, g, hbar, k as kB
from scipy.integrate import quad, solve_ivp, trapezoid
from scipy.linalg import expm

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
from levisim.physics.coherent_scattering import cavity_axis
from levisim.physics.dark_focus import DarkFocusTweezer
from levisim.physics.fields.electric import PaulTrap, mathieu_characteristic_exponent
from levisim.physics.fields.magnetic import MagneticTrap
from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
from levisim.physics.focussing_optics import FocussingOptics
from levisim.physics.interactions import Coulomb
from levisim.physics.interactions.optical_binding import dipole_field
from levisim.physics.materials import BISMUTH, DIAMOND, FUSED_SILICA, PYROLYTIC_GRAPHITE
from levisim.physics.particle import Sphere, body_axis_to_quaternion
from levisim.physics.rotation import optical_torque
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


# A page without a browser: the elements that the scenes ask for, which swallow what is drawn on them
GA_SCENE_JS = r"""
import fs from 'fs';
import path from 'path';
import vm from 'vm';
const [dir, name, expressions] = [process.argv[1], process.argv[2], JSON.parse(process.argv[3])];
const noop = () => {}, elements = {};
const image = (w, h) => ({ data: new Uint8ClampedArray(4 * w * h), width: w, height: h });
const context = (canvas) => new Proxy({ canvas }, {
  set: (t, k, v) => { t[k] = v; return true; },
  get: (t, k) => k in t ? t[k]
    : k === 'createImageData' ? image
    : /^create.*Gradient$/.test(String(k)) ? () => ({ addColorStop: noop })
    : k === 'measureText' ? (text) => ({ width: 6 * String(text).length }) : noop,
});
const element = (id) => {
  const el = {
    id, dataset: {}, style: {}, value: '0', hidden: false, disabled: false, textContent: '', innerHTML: '',
    width: 320, height: 320, clientWidth: 320, clientHeight: 320,
    classList: { add: noop, remove: noop, toggle: noop, contains: () => false },
    addEventListener: noop, setAttribute: noop, getAttribute: () => null, appendChild: noop,
    querySelector: () => null, querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 320, height: 320 }),
  };
  el.getContext = () => context(el);
  return el;
};
const page = {
  console, Math, Array, Object, Number, String, Boolean, JSON, Date, RegExp, Error, isFinite, isNaN, parseFloat, parseInt,
  Float32Array, Float64Array, Uint8Array, Uint8ClampedArray, Uint32Array, Int16Array,
  atob: (text) => Buffer.from(text, 'base64').toString('binary'),
  devicePixelRatio: 1, matchMedia: () => ({ matches: false, addEventListener: noop }), location: { hash: '' },
  requestAnimationFrame: () => 0, cancelAnimationFrame: noop, setTimeout: noop, clearTimeout: noop, addEventListener: noop,
  document: {
    documentElement: { dataset: {}, style: {}, getAttribute: () => null, setAttribute: noop }, hidden: true,
    getElementById: (id) => (elements[id] ||= element(id)), createElement: element,
    querySelector: () => null, querySelectorAll: () => [], addEventListener: noop,
  },
};
page.window = page;
vm.createContext(page);
const load = (file, edit = (text) => text) => vm.runInContext(edit(fs.readFileSync(path.join(dir, file), 'utf8')), page, { filename: file });
for (const file of fs.readdirSync(path.join(dir, 'data')).sort()) load('data/' + file);
load('js/ga.js');
// the functions of a scene are private to its file: a door for the test to evaluate expressions among them
load(`js/${name}.js`, (text) => text.replace("'use strict';", "'use strict'; window.within = function (e) { return eval(e); };"));
console.log(JSON.stringify({ check: elements[name + '-canvas'].dataset.check ?? null, values: expressions.map((e) => page.within(e)) }));
"""


def ga_scene(name, *expressions):
    """Loads one scene of docs/ga and evaluates JavaScript expressions inside it: (its self-check, their values)"""
    if NODE is None:
        pytest.skip('node is not installed')
    out = node_json(GA_SCENE_JS, str(GA_DIR), name, json.dumps(expressions))
    return out['check'], out['values']


def js_rows(function, *columns):
    """JavaScript that applies `function` of a[0], a[1], ... to the rows of the columns"""
    return f'{json.dumps(np.transpose(columns).tolist())}.map(function (a) {{ return {function}; }})'


@requires_ga_docs
@pytest.mark.parametrize('name', ['array', 'binding', 'dark', 'focus', 'gravity', 'libration', 'magnetic', 'noise', 'paul'])
def test_ga_scene_self_check_passes(name):
    """Each scene compares its own formulas with the values exported from levisim.ga when the page loads"""
    check, _ = ga_scene(name)
    assert check == 'ok', f'docs/ga/js/{name}.js: {check}'
    assert "dataset.check = 'ok'" not in (GA_DIR / 'js' / f'{name}.js').read_text(encoding='utf-8'), 'a constant is not a check'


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

    # BUG-2 regression on exported axial_ratio: the core's restoring force over its scattering force, where the former is
    # largest on the axis
    assert focus['trap']['NA'][0] == 0.30 and focus['trap']['NA'][-1] == 0.95
    for NA, ratio in zip(focus['trap']['NA'], focus['trap']['axial_ratio']):
        lens = FocussingOptics(NA=NA)
        z = np.linspace(0.0, 1.2 * lens.λ / NA**2, 4001)
        restoring = -np.ravel(lens.F_gradient(np.ravel(lens.I_focus(0.0, 0.0, z)), z, particle=bead))
        peak = int(np.argmax(restoring))
        assert 1 < peak < z.size - 1
        assert ratio == pytest.approx(restoring[peak] / lens.F_scattering(0.0, 0.0, z[peak], particle=bead)[2], rel=1e-3, abs=0)
    if HAS_NUMGA:                                                  # the exported traps are those of the present code
        from levisim.ga import tweezer_focus
        trap = focus['trap']
        for i in (9, 13):
            optics = FocussingOptics(NA=trap['NA'][i])
            np.testing.assert_allclose(trap['f_kHz'][i], tweezer_focus.trap_frequencies(optics, bead) / kHz, rtol=2e-5)
            assert trap['depth_K'][i] == pytest.approx(tweezer_focus.trap_depth(optics, bead) / kB, rel=2e-5, abs=0)
            assert trap['axial_ratio'][i] == pytest.approx(tweezer_focus.axial_force_ratio(optics, bead), rel=3e-5, abs=0)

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
    """Exported GA_MORE dark, paul, and libration data match Core Python levisim."""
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

    # Libration frequency (van der Laan 2021)
    λ = 1565 * nm
    w0 = λ / (np.pi * 0.7)
    dumbbell = Dumbbell(68 * nm, material=FUSED_SILICA, λ=λ, orientation=body_axis_to_quaternion((0, 1, 0)))
    trap_lib = Trap(tweezer=Tweezer(λ=λ, wx0=w0, wy0=w0, Power=1.05), bead=dumbbell)
    assert more['libration']['f_lib_kHz'] == pytest.approx(max(trap_lib.Ωθ.values()) / kHz, abs=0.02)


@requires_ga_docs
def test_ga_magnetic_scene_levitates_the_materials_of_the_library():
    """
    The scene's frequencies, resting point and field there, at any gradient. The c axis of the graphite (body z) points out
    of the page, so that the two motions shown go with the susceptibility along its sheets
    """
    materials = {'graphite': PYROLYTIC_GRAPHITE, 'bismuth': BISMUTH, 'diamond': DIAMOND.replace(χ_m=-2.2e-5), 'silica': FUSED_SILICA}
    gradients = np.array([60.0, 380.0, 1500.0])
    _, rows = ga_scene('magnetic', *(js_rows(f"[numbers(a[0], '{key}').fx, numbers(a[0], '{key}').fy, numbers(a[0], '{key}').sag, restField(a[0], '{key}')]", gradients) for key in materials))
    for (key, material), shown in zip(materials.items(), rows):
        sphere = Sphere(r=5 * μm, material=material)
        for b, (fx, fy, sag, B) in zip(gradients, shown):
            source = LocalFieldExpansion(gradient=np.diag([b, -2 * b, b]))
            trap, rest = MagneticTrap(source), (0.0, -sag * μm, 0.0)
            f = np.sqrt(np.diag(trap.stiffness((0, 0, 0), sphere)) / sphere.m) / (2 * np.pi)
            np.testing.assert_allclose([fx, fy], f[:2], rtol=1e-6, err_msg=key)
            assert trap.force(rest, 0.0, sphere)[1] == pytest.approx(sphere.m * g, rel=1e-6, abs=0), key
            assert B == pytest.approx(np.linalg.norm(source.B(rest)), rel=1e-6, abs=0), key
            if key == 'graphite' and b == 380.0:
                page = (GA_DIR / 'index.html').read_text(encoding='utf-8')
                assert f'graphite at 380 T/m ({f[0]:.3g} and {f[1]:.3g} Hz)' in page and f'it oscillates at {f[2]:.3g} Hz' in page


@requires_ga_docs
def test_ga_libration_scene_torque_is_that_of_the_core():
    """Towards the major axis of the ellipse of the light, and with its spin: E = (cos ε cos ωt, sin ε sin ωt) turns towards +θ, and so does the particle"""
    θ, ε = (angle.ravel() for angle in np.meshgrid(np.linspace(-1.4, 1.4, 7), np.radians([0, 12, -20, 40])))
    _, (torque, slope, spin) = ga_scene(
        'libration', js_rows('torque(a[0], a[1]) / (OMEGA * OMEGA)', θ, ε), js_rows('(potential(a[0] + 1e-5, a[1]) - potential(a[0] - 1e-5, a[1])) / 2e-5', θ, ε), 'SPIN',
    )
    rods, light = np.transpose([np.cos(θ), np.sin(θ), 0 * θ]), np.transpose([np.cos(ε), 1j * np.sin(ε), 0 * ε])
    restoring = [optical_torque(np.outer(n, n), E)[2] / 0.5 for n, E in zip(rods, light)]          # in units of ½ Δα E²
    np.testing.assert_allclose(torque, restoring + spin * np.sin(2 * ε), atol=1e-12)
    np.testing.assert_allclose(slope, -np.array(torque), atol=1e-8)
    assert spin > 0


@requires_ga_docs
def test_ga_binding_scene_forces_for_any_phase_angle_and_power():
    """F = ½ Re(p*·∂E) on each dipole in the core's field of the other, with φ₁ - φ₂ = Δφ and p₂ = ρ p₁, both at an angle χ to the line that joins them"""
    k, h, rows = 2 * np.pi, 1e-5, np.array([[d, Δφ, χ, ρ] for d in (0.6, 2.96) for Δφ in (0.0, 0.9, -2.0) for χ in (np.pi / 2, 1.0, 0.0) for ρ in (1.0, 0.5)])
    _, (forces,) = ga_scene('binding', js_rows('forces(a[0], a[1], a[2], a[3])', *rows.T))

    def coupling(d, χ):                                                                  # lengths in wavelengths, 4πε0 divided out
        p = np.array([np.cos(χ), np.sin(χ), 0.0])
        return 4 * np.pi * ε0 * p @ dipole_field(np.array([d, 0.0, 0.0]), np.zeros(3), p, k)
    slope = np.array([(coupling(d + h, χ) - coupling(d - h, χ)) / (2 * h) for d, _, χ, _ in rows])
    Δφ, ρ = rows[:, 1], rows[:, 3]
    expected = np.transpose([-ρ * np.real(np.exp(-1j * Δφ) * slope), ρ * np.real(np.exp(1j * Δφ) * slope)])      # in units of ½ |p₁|²
    np.testing.assert_allclose(forces, expected, atol=1e-5 * np.max(np.abs(expected)))


@requires_ga_docs
def test_ga_noise_scene_spectra_with_the_sign_of_the_quadrature_part():
    f = np.array([120.0, 134.0, 137.0, 145.0, 155.0, 158.0, 170.0])
    _, (spectra,) = ga_scene('noise', js_rows('spectral(a[0], D.psi_deg * Math.PI / 180, D.beta)', f))
    theory, ω = Trap().theory, f * kHz
    expected = np.transpose([theory.Sxx(ω), theory.Syy(ω), theory.Cxy(ω), -theory.Qxy(ω)])                       # Q_xy = -Im S_xy
    np.testing.assert_allclose(np.array(spectra) * expected[0, 0] / spectra[0][0], expected, rtol=2e-3)


@requires_ga_docs
def test_ga_array_scene_homodyne_spectra_of_the_whole_comb():
    """The spectra that the page solves for eight particles against those exported from MultiTrap; the page's own check compares S_aa and the modes"""
    _, (worst,) = ga_scene('array', """(function () {
      var stored = D.models.equal['8'], mine = solve(stored, [0, 1, 2, 3, 4, 5, 6, 7]).data;
      return ['hom0', 'hom45', 'hom90'].map(function (angle) {
        var packed = stored['log10_' + angle], levisim = packed.b8 === undefined ? GA.decode(packed) : GA.decode8(packed), worst = 0;
        for (var k = 0; k < HOM[2]; k++) worst = Math.max(worst, Math.abs(Math.log(mine[angle][k]) / Math.LN10 - levisim[k]));
        return worst;
      });
    })()""")
    assert max(worst) < 1.2e-3                                                           # decades: the stored values are rounded


@requires_ga_docs
def test_ga_dark_scene_pushes_the_sphere_out_of_the_light():
    _, ((before, after, x),) = ga_scene('dark', """(function () {
      rng.normal = function () { return 0; }; bead.x = 0.35; bead.z = 0.6;
      var before = intensity(Math.abs(bead.x), bead.z);
      for (var n = 0; n < 40; n++) step();
      return [before, intensity(Math.abs(bead.x), bead.z), Math.abs(bead.x)];
    })()""")
    assert after < 0.9 * before and x < 0.35


@requires_ga_docs
def test_ga_focus_scene_frequencies_go_as_the_root_of_the_power():
    _, (weak, strong) = ga_scene('focus', 'trap(0.77, -1)', 'trap(0.77, -1 + Math.log(4) / Math.LN10)')
    np.testing.assert_allclose(np.divide(strong['f'], weak['f']), 2.0, rtol=1e-12)
    np.testing.assert_allclose(np.divide(strong['sigma'], weak['sigma']), 0.5, rtol=1e-12)


@requires_ga_docs
def test_ga_four_traps_scene_draws_the_dark_focus_of_the_core():
    """The energy of the page's sphere across the dark focus, from its centre and in units of the wall"""
    x = np.linspace(0, 1.4, 9)
    _, (drawn,) = ga_scene('traps', js_rows("TILES.filter(function (tile) { return tile.name === 'Dark focus'; })[0].U(a[0])", x))
    beam, _ = DarkFocusTweezer.almeida2023_preset()
    sphere = Bead(r=_load_ga_data('more.js')['dark']['bead_radius_um'] * μm, λ=beam.λ, εr=1.45**2)
    centre, *energy = [beam.potential((across * μm, 0.0, 0.0), sphere) for across in [0.0, *x, *np.arange(0, 3, 0.005)]]
    np.testing.assert_allclose(drawn, (np.array(energy[:9]) - centre) / (max(energy) - centre), rtol=0, atol=1e-3)


@requires_ga_docs
def test_ga_scatter_scene_standing_wave_and_outward_flow():
    _, (wave, outwards) = ga_scene('scatter', """(function () {
      state.theta = 60; state.phi = 0.4; standing();
      return [100, 5000, 7777, 12345].map(function (q) { return [X[q], Y[q], cosU[q], sinU[q]]; });
    })()""", """(function () {                      // the bead at the node: no light in the cavity, the energy of the dipole flows outwards
      state.phi = Math.PI / 2; standing();
      var out = 0, all = 0;
      for (var q = 0; q < N; q++) if (Math.hypot(X[q], Y[q]) > 1 && Math.abs(X[q]) > 0.3) { all++; if (energy.Sx[q] * X[q] + energy.Sy[q] * Y[q] > 0) out++; }
      return out / all;
    })()""")
    x, y, cos_u, sin_u = np.transpose(wave)
    u = 2 * np.pi * np.stack([x, y], axis=-1) @ cavity_axis(np.radians(60))[:2] + 0.4
    np.testing.assert_allclose([cos_u, sin_u], [np.cos(u), np.sin(u)], atol=1e-5)
    assert outwards > 0.98


@requires_ga_docs
def test_ga_paul_scene_gas_damps_the_motion():
    _, ((early, late, damping),) = ga_scene('paul', """(function () {
      rng.normal = function () { return 0; }; state.q = 0.3; state.a = 0; gas.shown = 5; tau = 0; p.x = 0.2; p.y = p.vx = p.vy = 0;
      var early = 0, late = 0;
      for (var n = 0; n < 300; n++) { advance(0.2, true); if (n < 100) early = Math.max(early, Math.abs(p.x)); if (n >= 200) late = Math.max(late, Math.abs(p.x)); }
      return [early, late, GAS];
    })()""")
    assert late / early == pytest.approx(np.exp(-damping * 40 / 2), rel=0.1, abs=0)     # x″ + γx′ + ... = 0 loses e^(-γτ/2)


@requires_ga_docs
def test_ga_cooling_laws_are_the_means_of_the_stationary_states():
    """
    Cold damping and a cavity add G to the damping and leave kT/(1 + G). Parametric feedback damps in proportion to the
    energy E, dE/dt = Γ(1 - E - GE²) + noise, and leaves the mean of exp(-E - GE²/2)
    """
    gains = np.array([0.1, 0.5, 1.0, 9.0, 30.0, 99.0])
    simulate = """(function () {      // the bead that the scenes draw, followed for 60 000 radians
      var mote = new GA.Mote([1], 3, 40), sum = 0, n = 0;
      for (var t = 0; t < 6e4; t += 1) { mote.step(1, 'parametric', 9); if (t > 500) { sum += (mote.x[0] * mote.x[0] + mote.v[0] * mote.v[0]) / 2; n++; } }
      return sum / n;
    })()"""
    _, (cooled, simulated) = ga_scene('traps', js_rows("['cold', 'cavity', 'parametric'].map(function (law) { return GA.cooled(law, a[0]); })", gains), simulate)
    cold, cavity, parametric = np.transpose(cooled)
    np.testing.assert_allclose([cold, cavity], [1 / (1 + gains)] * 2, rtol=1e-12)
    mean = [quad(lambda E: E * np.exp(-E - G * E**2 / 2), 0, 40)[0] / quad(lambda E: np.exp(-E - G * E**2 / 2), 0, 40)[0] for G in gains]
    np.testing.assert_allclose(parametric, mean, rtol=0.032)
    assert simulated == pytest.approx(mean[3], rel=0.05, abs=0)


@requires_ga_docs
def test_ga_gas_damping_from_free_molecules_to_stokes_drag():
    """levisim's free-molecular rate while Kn = λ/r is large (Beresnev et al. 1990 in between), and at small Kn Stokes' 6πηr/m with the viscosity of air"""
    r, P = np.transpose([(50e-9, 1.0), (100e-9, 10.0), (100e-6, 1.0), (100e-6, 10.0), (1e-3, 1013.25)])
    note = "(function () { state.logr = %g; gas.logP = %g; gas.update(); return document.getElementById('magnetic-gas-note').textContent; })()"
    _, (rates, large, small) = ga_scene('magnetic', js_rows('GA.gasRate(a[1], 2201, a[0])', r, P), note % (2, 0), note % (-0.5, 1))
    spheres, gases = [Sphere(r=ri, material=FUSED_SILICA) for ri in r], [Gas(P=Pi * mbar, T=300.0) for Pi in P]
    free = np.array([s.translational_damping_tensor(gas)[0, 0] for s, gas in zip(spheres, gases)]) / (2 * np.pi)
    Kn = np.array([gas.mean_free_path for gas in gases]) / r
    np.testing.assert_allclose(rates, free * Kn / (0.619 + Kn) * (1 + 0.31 * Kn / (0.785 + 1.152 * Kn + Kn**2)), rtol=1e-9)
    np.testing.assert_allclose(rates / free, [1.0, 1.0, 0.575, 0.1005, 1.074e-4], rtol=6e-3)
    assert 2 * np.pi * rates[-1] * spheres[-1].m / (6 * np.pi * r[-1]) == pytest.approx(1.85e-5, rel=0.02, abs=0)          # [Pa s] at 300 K
    # the note under the slider speaks of the sphere's size, not of the pressure alone: 100 μm at 1 mbar, 0.3 μm at 10 mbar
    assert '58% of the free-molecular value' in large and 'free-molecular' not in small


@requires_ga_docs
def test_ga_paul_scene_outside_the_stable_region():
    """The motion grows by exp(πμ) in an rf period, and a drag holds it once it outruns that growth, which no static field allows for long"""
    def largest_factor(a, q, γ):
        flow = solve_ivp(lambda τ, y: np.ravel([y[2:], -(a + 2 * q * np.cos(2 * τ)) * y[:2] - γ * y[2:]]), [0, np.pi], [1, 0, 0, 1], rtol=1e-10, atol=1e-12)
        return np.max(np.abs(np.linalg.eigvals(flow.y[:, -1].reshape(2, 2))))

    a, q, γ = np.transpose([(0, 0.3, 0), (0, 0.95, 0), (0, 1.2, 0), (0.05, 0.95, 0.2), (-0.12, 0.5, 0.55), (0, 0.297, 0.1), (0, 0.95, 0.4)])
    warning = """(function () { state.a = %g; state.q = %g; gas.logP = %g; gas.update(); cool.set('%s', %g); var m = motion(); return m.lost || m.free ? warningText(m) : ''; })()"""
    _, (growth, needed, never, vacuum, cooled, dense, inside, field) = ga_scene(
        'paul', js_rows('growth(a[0], a[1], a[2])', a, q, γ), 'needed(0, 0.95)', 'needed(0.3, 0.3) === Infinity', warning % (0, 0.95, -6, 'none', 0), warning % (0, 0.95, -6, 'cold', 1),
        warning % (0, 0.95, 1, 'none', 0), warning % (0, 0.297, -6, 'none', 0), warning % (0.3, 0.3, 1, 'none', 0))
    np.testing.assert_allclose(np.exp(np.pi * np.array(growth)), [largest_factor(*row) for row in zip(a, q, γ)], rtol=1e-5)
    assert np.exp(np.pi * growth[1]) == pytest.approx(1.822, rel=1e-3, abs=0)
    assert largest_factor(0, 0.95, needed) == pytest.approx(1, rel=1e-4, abs=0) and needed * 20 / 2 == pytest.approx(2.93, rel=2e-3, abs=0) and never
    assert 'grows 1.82-fold in every rf period' in vacuum and 'Γ/2π above 2.93 kHz' in vacuum and 'the gas and the feedback give 54.7 mHz' in cooled
    assert 'would grow' in dense and 'holds the particle' in dense and inside == '' and 'No drag holds the particle there' in field


@requires_ga_docs
def test_ga_gravity_entanglement_parity():
    """The closed form of the gravity scene is levisim.ga's, at any squeezing, with heating, trapped and released"""
    pytest.importorskip('numga')
    from levisim.ga.gravity_entanglement import figure_of_merit, log_negativity
    cases = [(η, ωt, r, n, heating, released) for η, ωt, released in ((0.2, 0.8, False), (0.2, 1.5, True), (1e-3, 1500.0, False), (1e-3, 30.0, True))
             for r in (-12.0, -0.4, 0.4, 12.0) for n, heating in ((0.0, 0.0), (0.05, 1e-9))] + [(1e-20, 1000.0, 0.0, 0.0, 3e-21, True)]
    model = '{ eta: a[0], r: a[2], n: a[3], heating: a[4], released: a[5] }'
    _, (got, (η, m, ω, L)) = ga_scene(
        'gravity', js_rows(f'negativity({model}, a[1]).EN', *zip(*cases)), '(function (s) { return [s.eta, s.m, s.w, s.L]; })(setup({ logR: -3, logW: -2, logX: 0.4 }))')
    expected = [float(log_negativity(η, ωt, r=r, n=n, heating=heating, released=released)) for η, ωt, r, n, heating, released in cases]
    np.testing.assert_allclose(got, expected, rtol=1e-9)
    assert np.count_nonzero(np.array(expected) > 0.1) > 20
    # the sign of r matters to released masses: those that start wide in position, r < 0, feel each other sooner
    assert log_negativity(0.2, 1.5, r=-0.4, released=True) > 1.2 * log_negativity(0.2, 1.5, r=0.4, released=True)
    assert η == pytest.approx(figure_of_merit(m, ω, L), rel=1e-12, abs=0)


@requires_ga_docs
def test_ga_gravity_presets_keep_their_states():
    """
    The papers' states are wide in position, r < 0: the squeezing operator of Krisnanda et al. stretches
    the position for their s = 1.73, and the wave packets of Bose et al. and Weiss et al. are expanded
    """
    html = (GA_DIR / 'index.html').read_text(encoding='utf-8')
    squeezes = [float(r) for r in re.findall(r'data-squeeze="([^"]+)"', html)]
    assert squeezes == [-1.73, 0.0, -17.81, -6.908, 0.0]
    for low, high in re.findall(r'data-bind="gravity-squeeze" min="([^"]+)" max="([^"]+)"', html):
        assert float(low) <= min(squeezes) and float(high) >= max(squeezes)
    bose = "setup({ logR: -6.056, material: 'diamond', logW: 3, logX: 2.7092, r: -17.81, logN: -4, logP: -24, logT: 0, logTau: 0.3979, mode: 'released' })"
    _, (at_first, spread, best) = ga_scene('gravity', 'setup().r', f'{bose}.zpf * Math.exp(17.81)', f'largest({bose}.model(), {bose}.wtMax, 96)')
    assert at_first == squeezes[0]                                                   # the page opens with the first preset
    assert spread == pytest.approx(125e-6, rel=0.02, abs=0)                          # the 125 μm that its note quotes
    assert best == pytest.approx(0.1078, rel=2e-3, abs=0)


@requires_ga_docs
@pytest.mark.parametrize('material, R, ω, r, run, gaps', [
    ('silica', 1e-7, 1e5, 0.0, 10.0, 75.6), ('osmium', 1e-6, 1e5, 0.0, 100.0, 0.748), ('silica', 1e-7, 1e5, 1.73, 10.0, 75.6 * np.exp(1.73)),
    ('silica', 1e-7, 1e5, -4.0, 1e-3, 4.13e-3),
])
def test_ga_gravity_scene_counts_the_free_spreading_of_released_masses(material, R, ω, r, run, gaps):
    """The widest that a mass released from its trap gets in the run, in the warning and in the cut-off of the gas"""
    setting = f"{{ material: '{material}', logR: {np.log10(R)}, logW: {np.log10(ω)}, logX: {np.log10(3)}, r: {r}, logN: -4, logTau: {np.log10(run)}, mode: 'released' }}"
    _, (spread, m, η, λ, cut, warning) = ga_scene('gravity', *(f'setup({setting}).{name}' for name in ('spread', 'm', 'eta', 'wavelength', 'cut')),
                                                  f'(function () {{ run.best = run.bestCold = 1; return warningText(setup({setting})); }})()')
    motion = expm(ω * run * np.array([[0, 1, 0, 0], [η, 0, -η, 0], [0, 0, 0, 1], [-η, 0, η, 0]]))      # of (x_A, p_A, x_B, p_B): free but for gravity
    start = np.diag(np.exp([-2 * r, 2 * r] * 2))
    assert spread == pytest.approx(np.sqrt(hbar / (2 * m * ω) * (motion @ start @ motion.T)[0, 0]), rel=1e-9, abs=0)
    assert spread / R == pytest.approx(gaps, rel=5e-3, abs=0)                         # the gap is R at L = 3R
    assert cut == pytest.approx(1 / (1 + (spread / λ)**2), rel=1e-9, abs=0)
    assert ('not small beside the gap' in warning) == (gaps > 0.1)


@requires_ga_docs
def test_ga_gravity_scene_ends_the_run_of_released_masses_where_they_touch():
    """Two osmium spheres at L = 2.1 R, released at rest, fall onto each other in 4.4 minutes: x'' = -4Gm/x² for their distance x"""
    from levisim.core.constants import G as G_newton
    setting = "{ logR: -1.6587, logW: -1, logX: Math.log(2.1) / Math.LN10, logTau: 7, mode: '%s' }"
    warning = '(function () { run.best = run.bestCold = 1; return warningText(setup(%s)); })()'
    _, (m, R, touch, run, wtMax, EN, text, short, trapped) = ga_scene(
        'gravity', *(f"setup({setting % 'released'}).{name}" for name in ('m', 'R', 'touch', 'tau', 'wtMax')),
        f"(function (u) {{ return largest(u.model(), u.wtMax, 96); }})(setup({setting % 'released'}))", warning % (setting % 'released'),
        warning % (setting % 'released').replace('logTau: 7', 'logTau: 1.5'), f"setup({setting % 'trapped'}).tau")
    fall = solve_ivp(lambda t, y: [y[1], -2 * G_newton * m / y[0]**2], [0, 400], [2.1 * R, 0], events=lambda t, y: y[0] - 2 * R, rtol=1e-10, atol=1e-14)
    assert touch == pytest.approx(fall.t_events[0][0], rel=1e-6, abs=0) and run == touch and wtMax == pytest.approx(0.1 * touch, rel=1e-12, abs=0)
    assert np.isfinite(EN) and 'touch after 4.37 min, where this run ends' in text
    assert short == '' and trapped == pytest.approx(1e7, rel=1e-12, abs=0)


@requires_ga_docs
def test_ga_gravity_scene_casimir_polder_of_dielectrics_and_mirrors():
    """23/(4π) ħc α²/L⁷ for dielectric spheres; 143/(16π) ħc R⁶/L⁷ for perfect mirrors, which answer the magnetic field too"""
    from levisim.core.constants import G as G_newton, c
    from levisim.physics.interactions import Casimir
    R, x = 1e-5, 10.0
    _, (silica, gold, m_silica, m_gold) = ga_scene(
        'gravity', *(f"casimirRatio(setup({{ logR: -5, material: '{name}' }}), {x})" for name in ('silica', 'gold')), *(f"setup({{ logR: -5, material: '{name}' }}).m" for name in ('silica', 'gold')))
    positions = np.array([[0.0, 0.0, 0.0], [x * R, 0.0, 0.0]])
    spheres = [Sphere(r=R, material=FUSED_SILICA) for _ in range(2)]
    core = abs(Casimir(permittivity=3.8, validity_warning_ratio=0).stiffness_blocks(positions, spheres)[0, 1, 0, 0])
    assert silica * 2 * G_newton * m_silica**2 / (x * R)**3 == pytest.approx(core, rel=1e-6, abs=0)
    mirrors = 56 * 143 / (16 * np.pi) * hbar * c * R**6 / (x * R)**9
    assert gold * 2 * G_newton * m_gold**2 / (x * R)**3 == pytest.approx(mirrors, rel=1e-5, abs=0)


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
