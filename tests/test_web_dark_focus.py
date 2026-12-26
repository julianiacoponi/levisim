"""Cross-verification tests for the Dark Focus Tweezer web lab (Almeida et al., PRL 2023)."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import NODE, node_json, run_node
from numpy.testing import assert_allclose

from levisim.core.units import mW, nm
from levisim.core.warnings import LevisimWarning
from levisim.physics import Bead, DarkFocusTweezer
from levisim.web.server import STATIC_DIR, compute_dark_focus_state, dispatch_request

DARK_FOCUS_JS = STATIC_DIR / 'dark_focus_tweezer' / 'dark_focus_physics.js'


def _browser(settings: list) -> list:
    """The browser engine at a list of settings, in one node process"""
    if NODE is None:
        pytest.skip('node not installed')
    script = f"""
    import {{ computeDarkFocusStateJS }} from {json.dumps(str(DARK_FOCUS_JS))};
    console.log(JSON.stringify(JSON.parse(process.argv[1]).map(p => computeDarkFocusStateJS(p))));
    """
    return node_json(script, json.dumps(settings))


def _run_js_dark_focus(params: dict) -> dict:
    return _browser([params])[0]


def _server(params: dict) -> dict:
    """The Python engine; its warning about the radiation pressure is the subject of tests/test_dark_focus.py"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', LevisimWarning)
        return compute_dark_focus_state(params)


def assert_same_state(js: dict, py: dict, rtol=1e-9):
    """Every entry of the two answers agrees: texts and None exactly, numbers to rtol, arrays point by point"""
    assert js.keys() == py.keys() and js['telemetry'].keys() == py['telemetry'].keys()
    for key, value in py['telemetry'].items():
        if value is None or isinstance(value, str | bool):
            assert js['telemetry'][key] == value, key
        else:
            # a position [µm] and the intensity in the dark are 0 but for rounding when the focus is centred
            atol = 1e-12 if key in ('rho_eq_um', 'z_eq_um', 'dark_core_ratio') else 0.0
            assert_allclose(js['telemetry'][key], value, rtol=rtol, atol=atol, err_msg=key)
    for key in py.keys() - {'engine', 'telemetry'}:
        assert_allclose(js[key], py[key], rtol=rtol, atol=1e-12 * np.max(np.abs(py[key])), err_msg=key)


REGIMES = {
    'default': {},
    'sphere of Almeida et al.': {'radius_nm': 575.0},
    'sphere larger than the bottle': {'radius_nm': 700.0},
    'high NA': {'na': 0.80},
    'low power': {'power_mW': 3.0},
    'flat-bottomed well': {'radius_nm': 100.0, 'power_mW': 120.0},
    # away from 180° the dark core moves along the beam, where the sign of the Gouy phase counts
    'phase 150': {'phase_deg': 150.0},
    'phase 210': {'phase_deg': 210.0},
    'phase 120': {'phase_deg': 120.0},
    'phase 75': {'phase_deg': 75.0, 'power_mW': 60.0},
    'phase 60': {'phase_deg': 60.0},
    'phase 30, ring': {'phase_deg': 30.0, 'power_mW': 120.0},
    'phase 145 and weight': {'phase_deg': 145.0, 'gauss_weight': 0.62, 'radius_nm': 310.0, 'n_medium': 1.60},
    'weight 0.6': {'gauss_weight': 0.60},
    'weight 0.85': {'gauss_weight': 0.85},
    'weight 0.3, ring': {'gauss_weight': 0.30, 'radius_nm': 150.0, 'power_mW': 120.0},
    # the open dark cone of the pure LG(0,1) mode, whatever the walls between two points of a grid look like
    'open cone': {'gauss_weight': 0.0, 'power_mW': 120.0},
    'open cone 1.65': {'gauss_weight': 0.0, 'power_mW': 120.0, 'n_medium': 1.65},
    'open cone 1.75': {'gauss_weight': 0.0, 'power_mW': 120.0, 'n_medium': 1.75},
    'high index': {'n_medium': 1.33},
}


@pytest.fixture(scope='module')
def browser_regimes():
    return dict(zip(REGIMES, _browser(list(REGIMES.values())), strict=True))


@pytest.mark.parametrize('regime', REGIMES)
def test_js_dark_focus_matches_python(regime, browser_regimes):
    """JS dark_focus_physics.js matches Python compute_dark_focus_state in every number, across all regimes."""
    js = browser_regimes[regime]
    assert_same_state({**js, 'engine': 'python-levisim'}, _server(REGIMES[regime]))
    trapped = regime not in ('sphere larger than the bottle', 'phase 60', 'weight 0.85', 'high index') and 'cone' not in regime
    assert js['telemetry']['trapped'] is trapped
    assert (js['telemetry']['rho_eq_um'] > 0.1) is ('ring' in regime)


def test_random_settings_agree_between_engines():
    """Ten settings drawn from the ranges of the sliders, for spheres that may fit into the bottle and are pushed by the light"""
    sliders = {'power_mW': (1, 120), 'na': (0.25, 0.80), 'phase_deg': (0, 360), 'gauss_weight': (0, 1), 'radius_nm': (100, 500),
               'n_particle': (1.20, 1.50), 'n_medium': (1.50, 1.75), 'viscosity_mPas': (0.2, 15)}
    rng = np.random.default_rng(5)
    settings = [{name: float(rng.uniform(*ends)) for name, ends in sliders.items()} for _ in range(10)]
    verdicts = set()
    for js, params in zip(_browser(settings), settings, strict=True):
        assert_same_state({**js, 'engine': 'python-levisim'}, _server(params))
        verdicts.add(js['telemetry']['status'])
    assert len(verdicts) >= 3                                          # the draw covers traps as well as reasons to lose them


# A setting in which no parameter has a special value, and one change of each parameter from there
GENERIC = {
    'power_mW': 24.0, 'na': 0.50, 'phase_deg': 165.0, 'gauss_weight': 0.54, 'radius_nm': 400.0, 'n_particle': 1.43, 'n_medium': 1.52,
    'viscosity_mPas': 1.3, 'temperature_K': 290.0, 'detection_floor': 2e-17, 'f_min_Hz': 2.0, 'f_max_Hz': 200.0, 'num_freq': 40, 'num_grid': 81,
}
CHANGES = {
    'power_mW': 30.0, 'na': 0.42, 'phase_deg': 200.0, 'gauss_weight': 0.60, 'radius_nm': 300.0, 'n_particle': 1.40, 'n_medium': 1.55,
    'viscosity_mPas': 2.0, 'temperature_K': 350.0, 'detection_floor': 9e-17, 'f_min_Hz': 3.0, 'f_max_Hz': 250.0, 'num_freq': 50, 'num_grid': 101,
    'wavelength_nm': 852.0, 'use_malitson': True,
}


def test_browser_engine_follows_the_core_in_every_parameter():
    """Each parameter is changed alone; a slider that does nothing, or has a wrong factor or sign, fails"""
    settings = [GENERIC] + [{**GENERIC, name: value} for name, value in CHANGES.items()]
    reference = _server(GENERIC)
    for name, js, params in zip(['none', *CHANGES], _browser(settings), settings, strict=True):
        py = _server(params)
        assert_same_state({**js, 'engine': 'python-levisim'}, py)
        # the change must move the reference, or the comparison would be empty
        moved = [key for key in py.keys() - {'engine', 'telemetry'}
                 if len(py[key]) != len(reference[key]) or not np.allclose(py[key], reference[key], rtol=1e-3, atol=0)]
        assert bool(moved) is (name != 'none'), name


@pytest.mark.parametrize(
    ('power_mW', 'phase_deg', 'trap_depth_kT', 'barrier_z_kT'),
    [
        (18.0, 180.0, 23.63, 67.4),
        (18.0, 150.0, 16.40, 37.7),
        (18.0, 120.0, 9.50, 17.6),
        (18.0, 60.0, 1.14, 1.40),       # a dark pocket 3 µm in front of the focus, too shallow to hold the sphere
        (60.0, 60.0, 3.80, 4.66),
        (3.0, 180.0, 3.94, 11.2),
    ],
)
def test_dark_focus_phase_lesson_agrees_between_engines(power_mW, phase_deg, trap_depth_kT, barrier_z_kT):
    """The numbers of the centring lesson and mission: detuning lowers the barrier, above all along the beam"""
    params = {'power_mW': power_mW, 'phase_deg': phase_deg}
    trapped = trap_depth_kT >= 3
    for compute in (_server, _run_js_dark_focus):
        telemetry = compute(params)['telemetry']
        assert telemetry['trapped'] is trapped
        assert telemetry['status'] == ('TRAPPED IN DARK FOCUS' if trapped else 'WEAK BARRIER (< 3 kBT)')
        assert_allclose(telemetry['trap_depth_kT'], trap_depth_kT, rtol=5e-3)
        assert_allclose(telemetry['barrier_z_kT'], barrier_z_kT, rtol=5e-3)
        # the dark spot lies where the two modes cancel, at z = zR tan((θ - 180°)/2), but for the size of the sphere
        expected = telemetry['zR_um'] * np.tan(np.radians(phase_deg - 180) / 2)
        assert_allclose(telemetry['z_eq_um'], expected, rtol=0.06, atol=1e-12)


def test_status_says_why_nothing_is_trapped():
    """An open core, a closed one with a low wall, a sphere too large and an attracted one are told apart, in both engines"""
    settings = [
        ('TRAPPED IN DARK FOCUS', {'phase_deg': 100.0}),
        ('WEAK BARRIER (< 3 kBT)', {'phase_deg': 60.0}),
        ('WEAK BARRIER (< 3 kBT)', {'phase_deg': 60.0, 'radius_nm': 100.0, 'power_mW': 2.0}),
        ('NO WALL (SPHERE TOO LARGE FOR THE BOTTLE)', {'radius_nm': 700.0}),
        ('NO WALL (SPHERE TOO LARGE FOR THE BOTTLE)', {'radius_nm': 400.0, 'phase_deg': 110.0, 'na': 0.95}),
        # here not even a small sphere is held
        ('DARK CORE OPEN (PHASE DETUNED)', {'phase_deg': 20.0, 'gauss_weight': 0.96}),
        ('DARK CORE OPEN (MODES UNBALANCED)', {'gauss_weight': 0.94, 'radius_nm': 700.0}),
        ('TRAP LOST (PURE LG BRIGHT CORE)', {'gauss_weight': 0.05}),
        ('UNSTABLE (n_p >= n_m, ATTRACTIVE)', {'n_medium': 1.33}),
    ]
    for (status, params), js in zip(settings, _browser([params for _, params in settings]), strict=True):
        for telemetry in (_server(params)['telemetry'], js['telemetry']):
            assert telemetry['status'] == status, params
            assert telemetry['trapped'] is (status == 'TRAPPED IN DARK FOCUS')


def test_dark_focus_physics_properties():
    """Verifies Almeida et al. (PRL 2023) physical signatures: dark core, NA scaling, non-Gaussian kurtosis, sign flip."""
    tel = _server({'power_mW': 18.0, 'na': 0.46, 'phase_deg': 180.0, 'gauss_weight': 0.5})['telemetry']
    assert tel['trapped'] is True
    assert tel['dark_core_ratio'] == pytest.approx(0.0, abs=1e-12)
    assert tel['alpha_cm'] < 0.0
    # Bottle width W = 2 w0 ≈ 1.08 um at NA = 0.46, λ = 780 nm (paper p. 3: 1.0–1.1 um)
    assert 1.0 <= tel['bottle_width_um'] <= 1.15
    # The light over a sphere of half the waist is harmonic: the distribution is Gaussian. A smaller sphere feels the flat
    # bottom of the ρ⁴ well, and its excess kurtosis goes towards the -0.644 of a pure ρ⁴ potential
    assert abs(tel['kurtosis_x']) < 0.02
    small = _server({'radius_nm': 100.0, 'power_mW': 120.0})['telemetry']
    assert -0.50 < small['kurtosis_x'] < -0.35

    # NA scaling: doubling NA halves bottle width W and quarters height H
    dft_2na = _server({'power_mW': 18.0, 'na': 0.92, 'phase_deg': 180.0, 'gauss_weight': 0.5})
    assert dft_2na['telemetry']['bottle_width_um'] == pytest.approx(tel['bottle_width_um'] / 2.0, rel=1e-6)
    assert dft_2na['telemetry']['bottle_height_um'] == pytest.approx(tel['bottle_height_um'] / 4.0, rel=1e-6)

    # Pure LG01 mode loses the trap (paper p. 3)
    pure_lg = _server({'gauss_weight': 0.0})
    assert pure_lg['telemetry']['trapped'] is False

    # High-index particle (n_p > n_m) is not trapped at the dark focus
    water = _server({'n_particle': 1.45, 'n_medium': 1.33})
    assert water['telemetry']['trapped'] is False
    assert water['telemetry']['alpha_cm'] > 0.0


def test_plotted_lines_go_through_the_trap_and_are_labelled_so():
    """At 150° the trap lies 0.5 µm in front of the focus: the light and the energy across it are those at its own height"""
    state, dft = _run_js_dark_focus({'phase_deg': 150.0}), DarkFocusTweezer(θ=np.radians(150))
    bead, trap = Bead(r=250 * nm, λ=780 * nm, εr=1.45**2), state['telemetry']['z_eq_um'] * 1e-6
    x, z = np.array(state['x_um']) * 1e-6, np.array(state['z_um']) * 1e-6
    assert_allclose(trap, -0.506e-6, rtol=2e-3)
    assert_allclose(state['I_x_norm'], dft.normalized_intensity(np.abs(x), trap), rtol=1e-6)
    assert_allclose(state['I_z_norm'], dft.normalized_intensity(0.0, z), rtol=1e-6)
    lowest = dft.potential([0.0, 0.0, trap], bead)
    kT = 1.380649e-23 * 300.0
    assert_allclose(state['V_x_kT'], [(dft.potential([v, 0.0, trap], bead) - lowest) / kT for v in x], rtol=1e-6, atol=1e-6)
    app = (STATIC_DIR / 'dark_focus_tweezer' / 'app.js').read_text(encoding='utf-8')
    for label in ('I(x, z_{eq})', 'I(ρ_{eq}, z)', 'V(x, z_{eq})', 'V(ρ_{eq}, z)'):
        assert label in app


def test_dark_focus_dispatch_routes_and_js_syntax():
    status, _, body, _ = dispatch_request('GET', '/api/health')
    assert status == 200
    assert 'dark_focus_tweezer' in json.loads(body.decode('utf-8'))['labs']

    status, ctype, _, _ = dispatch_request('GET', '/dark_focus_tweezer/')
    assert status == 200 and 'text/html' in ctype

    status, _, body, _ = dispatch_request(
        'POST',
        '/api/dark_focus/state',
        json.dumps({'power_mW': 18.0, 'na': 0.46, 'phase_deg': 180.0}).encode('utf-8'),
    )
    assert status == 200
    data = json.loads(body.decode('utf-8'))
    assert data['engine'] == 'python-levisim'
    assert data['telemetry']['trapped'] is True

    if NODE is not None:
        for path in sorted((STATIC_DIR / 'dark_focus_tweezer').glob('*.js')):
            run_node('--check', path)


# From the bench camera, ray-casts the monitor, the sticker and the warning sign (and the room,
# which must hide none of the experiment), and lists any optics that the monitor's body cuts through
_BENCH_VIEW_PROBE = r"""
const visible = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };
const within = (o, g) => { for (let p = o; p; p = p.parent) if (p === g) return true; return false; };
const solid = [];
app.scene.traverse(o => {
  if (!o.isMesh || !visible(o)) return;
  const ms = Array.isArray(o.material) ? o.material : [o.material];
  if (ms.some(m => m.isShaderMaterial) || ms.every(m => m.transparent && (m.opacity < 0.5 || m.blending === THREE.AdditiveBlending))) return;
  solid.push(o);
});
const faces = (g) => { const out = []; g.traverse(o => { if (o.isMesh && o.material && o.material.map && o.geometry.type === 'PlaneGeometry') out.push(o); }); return out; };
const targets = { monitor: [app.monitor.group, [app.monitor.screenMesh]], sticker: [app.benchSticker, faces(app.benchSticker)], sign: [app.warningSign, faces(app.warningSign)] };
const room = app.backdrop.userData.surroundings;
const roomMeshes = solid.filter(o => within(o, room));
const rc = new THREE.Raycaster();
out.views = []; out.clashes = [];
for (const [aspect, zoom] of [[1.4, 1], [1.78, 1], [2.2, 1], [1.4, 0.7]]) {
  const cam = new THREE.PerspectiveCamera(app.camera.fov, aspect, 0.1, 100); cam.zoom = zoom;
  cam.position.set(...bookmarks.bench.pos); cam.lookAt(new THREE.Vector3(...bookmarks.bench.target));
  cam.updateMatrixWorld(); cam.updateProjectionMatrix();
  const fr = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  const view = { aspect, zoom };
  for (const [name, [group, meshes]] of Object.entries(targets)) {
    let n = 0, seen = 0; const hiddenBy = [];
    for (const mesh of meshes) {
      mesh.geometry.computeBoundingBox(); const b = mesh.geometry.boundingBox;
      for (let i = 0; i <= 10; i++) for (let j = 0; j <= 6; j++) {
        const p = new THREE.Vector3(b.min.x + (b.max.x - b.min.x) * (0.04 + 0.092 * i), b.min.y + (b.max.y - b.min.y) * (0.04 + 0.92 * j / 6), b.max.z + 0.002).applyMatrix4(mesh.matrixWorld);
        n++; if (!fr.containsPoint(p)) continue;
        const dir = p.clone().sub(cam.position); const dist = dir.length(); rc.set(cam.position, dir.normalize()); rc.far = dist - 0.01;
        const hit = rc.intersectObjects(solid, false).find(h => !within(h.object, group));
        if (hit) hiddenBy.push(hit.object.geometry.type); else seen++;
      }
    }
    view[name] = { n, seen, hiddenBy: hiddenBy.slice(0, 5) };
  }
  let rays = 0, blocked = 0; const v = new THREE.Vector3();
  for (const o of solid) {
    if (within(o, app.backdrop)) continue;
    const P = o.geometry.attributes.position; const step = Math.max(1, Math.floor(P.count / 20));
    for (let i = 0; i < P.count; i += step) {
      const p = v.fromBufferAttribute(P, i).applyMatrix4(o.matrixWorld).clone(); if (!fr.containsPoint(p)) continue;
      const dir = p.clone().sub(cam.position); const dist = dir.length(); rc.set(cam.position, dir.normalize()); rc.far = dist - 0.01; rays++;
      if (rc.intersectObjects(roomMeshes, false).length) blocked++;
    }
  }
  view.room = { rays, blocked };
  out.views.push(view);
}
// the monitor's body must not cut through any optics (its own cable, which plugs into it, aside)
const monBox = new THREE.Box3().setFromObject(app.monitor.group).expandByScalar(-0.02);
for (const o of solid) {
  if (within(o, app.monitor.group) || within(o, app.backdrop) || within(o, app.table)) continue;
  // cables (their tubes and the plugs on their ends) plug into the monitor; see test_web_cables.py
  let cable = false; for (let p = o; p; p = p.parent) if (p.userData.cable) cable = true;
  if (cable || o.geometry.type === 'TubeGeometry') continue;
  if (new THREE.Box3().setFromObject(o).intersectsBox(monBox)) out.clashes.push(o.geometry.type);
}
"""


def test_dark_focus_bench_view_shows_monitor_sign_and_sticker():
    """From the bench camera the monitor, the warning sign and the sticker are in view and unhidden
    by the dark-focus optics (CCD mode monitor, SLM, cuvette, laser), the monitor cuts through no
    optics, and the furnished room hides none of the experiment"""
    import web_scene_harness as harness
    if not harness.available():
        pytest.skip('node or the three package not available')
    out = harness.run('dark_focus_tweezer', _BENCH_VIEW_PROBE)
    assert len(out['views']) == 4
    for view in out['views']:
        for name in ('monitor', 'sticker', 'sign'):
            target = view[name]
            assert target['n'] >= 77, (name, view['aspect'])
            assert target['seen'] == target['n'], (name, view['aspect'], view['zoom'], target['hiddenBy'])
        assert view['room']['rays'] > 1000 and view['room']['blocked'] == 0, view
    assert out['clashes'] == []


def test_js_dark_focus_coefficients_are_derivatives_of_the_potential():
    """k_x, k_z and k_ρz of the browser engine against finite differences of V(ρ, z) from the core (k_ρ: tests/test_trap_corrections.py)"""
    dft = DarkFocusTweezer(Power=18.0 * mW, λ=780.0 * nm, NA=0.46, n_medium=1.53, gauss_weight=0.45)
    bead = Bead(r=320.0 * nm, λ=780.0 * nm, εr=1.45 ** 2)
    js = _run_js_dark_focus({'radius_nm': 320.0, 'gauss_weight': 0.45})['telemetry']

    # V(rho, z) ≈ (k_x/2) rho^2 + (k_z/2) z^2 - k_rz rho^2 z^2 + (k_r/4) rho^4 (Almeida 2023 Eq. 2 with the harmonic radial term)
    # Using even symmetry in rho and z: [V(h,h) - V(h,0) - V(0,h) + V(0,0)] / h^4 = -k_rz
    h = 3e-9
    v_pp, v_p0, v_0p, v_00 = (dft.potential((x, 0.0, z), bead) for x, z in ((h, h), (h, 0.0), (0.0, h), (0.0, 0.0)))
    assert js['krz_N_m3'] == pytest.approx(-(v_pp - v_p0 - v_0p + v_00) / h ** 4, rel=1e-3)
    assert js['kx_N_m'] == pytest.approx(2 * (v_p0 - v_00) / h ** 2, rel=1e-3, abs=0)
    assert js['kz_N_m'] == pytest.approx(2 * (v_0p - v_00) / h ** 2, rel=1e-3, abs=0)


def test_js_dark_focus_off_center_symmetry_quartic_and_malitson():
    """Verifies A-03 JS (2D min & ±z symmetry), A-17 (general quartic coeffs), and A-38 (Malitson)."""
    # A-03 JS: exact z -> -z reflection symmetry for 175° vs 185°, trapped at 150° & gw=0.30
    t175, t185, t150, tgw30 = (state['telemetry'] for state in _browser([
        {'phase_deg': 175.0}, {'phase_deg': 185.0}, {'phase_deg': 150.0}, {'gauss_weight': 0.30, 'radius_nm': 150.0, 'power_mW': 120.0},
    ]))
    assert t175['trapped'] is True and t185['trapped'] is True
    assert t175['z_eq_um'] == pytest.approx(-t185['z_eq_um'], rel=1e-9, abs=0)
    assert t175['barrier_rho_kT'] == pytest.approx(t185['barrier_rho_kT'], rel=1e-9)
    assert t175['barrier_z_kT'] == pytest.approx(t185['barrier_z_kT'], rel=1e-9)
    assert t150['trapped'] is True and t150['z_eq_um'] < -0.3
    # a ring around the axis, which has no expansion about a point on the axis
    assert tgw30['trapped'] is True and tgw30['rho_eq_um'] > 0.1 and tgw30['kr_N_m3'] is None

    # A-17: general (theta, gauss_weight) quartic coefficients match DarkFocusTweezer.quartic_coefficients
    js_gw70 = _run_js_dark_focus({'gauss_weight': 0.70})['telemetry']
    dft = DarkFocusTweezer(Power=18.0 * mW, λ=780.0 * nm, NA=0.46, n_medium=1.53, gauss_weight=0.70)
    kz_py, krz_py, kr_py = dft.quartic_coefficients(Bead(r=250.0 * nm, λ=780.0 * nm, εr=1.45 ** 2))
    assert js_gw70['kz_N_m'] == pytest.approx(kz_py, rel=1e-9, abs=0)
    assert js_gw70['krz_N_m3'] == pytest.approx(krz_py, rel=1e-9)
    assert js_gw70['kr_N_m3'] == pytest.approx(kr_py, rel=1e-9)

    # A-38: Malitson silica dispersion matches Python at 532 nm
    mal_params = {'wavelength_nm': 532.0, 'use_malitson': True}
    py_mal = _server(mal_params)['telemetry']
    js_mal = _run_js_dark_focus(mal_params)['telemetry']
    assert js_mal['m_ratio'] == pytest.approx(py_mal['m_ratio'], rel=1e-9)
    assert js_mal['trap_depth_kT'] == pytest.approx(py_mal['trap_depth_kT'], rel=1e-9)


# --------------------------------------------------------------------------------------------------
# The dark focus of the geometric-algebra pages (docs/ga/js/dark.js)
# --------------------------------------------------------------------------------------------------
GA_PAGES = Path(__file__).parents[1] / 'docs' / 'ga'

# The scene runs without a page: everything of the browser and of ga.js that it touches is one object that can be called, constructed
# and read, and answers with itself; only what the scene registers is kept
GA_SCENE_JS = """
import fs from 'fs';
import vm from 'vm';
const [folder, settings] = process.argv.slice(1), scenes = {};
const anything = new Proxy(function () {}, {
  get: (t, key) => (key === Symbol.toPrimitive ? () => 0 : anything), set: () => true, apply: () => anything, construct: () => anything,
});
const GA = new Proxy({ register: (name, scene) => { scenes[name] = scene; } }, { get: (t, key) => (key in t ? t[key] : anything) });
const page = vm.createContext({ GA, document: anything, Math, Float64Array, Float32Array });
page.window = page;
for (const file of ['data/more.js', 'js/dark.js']) vm.runInContext(fs.readFileSync(`${folder}/${file}`, 'utf8'), page);
console.log(JSON.stringify(JSON.parse(settings).map(([degrees, weight, stride]) =>
  scenes.dark.pockets(degrees * Math.PI / 180, weight, stride))));
"""


@pytest.mark.filterwarnings('ignore:the force of DarkFocusTweezer leaves out radiation pressure')      # so does the page
@pytest.mark.skipif(not (GA_PAGES / 'index.html').is_file(), reason='docs/ga not present (sdist/wheel run)')
def test_geometric_algebra_page_finds_the_traps_of_the_core():
    """
    The page searches the averaged light on a map of its own: its deepest pocket, on the axis or on a ring, is the trap of
    `DarkFocusTweezer.analyze`, and its lowest way out is the escape barrier
    """
    if NODE is None:
        pytest.skip('node not installed')
    dft, bead = DarkFocusTweezer(), Bead(r=250 * nm, λ=780 * nm, εr=1.45**2)
    scale = dft.potential_scale(bead) / (1.380649e-23 * 300.0)
    settings = [(180, 0.5), (150, 0.5), (240, 0.5), (165, 0.35), (180, 0.7), (180, 0.3), (180, 0.2), (0, 0.3)]
    # the fine map of the read-outs and the coarse one of the charts; relative tolerance for a wall above and below 3 k_BT
    for stride, tolerance, tolerance_low in ((1, 0.005, 0.02), (2, 0.025, 0.08)):
        pages = node_json(GA_SCENE_JS, str(GA_PAGES), json.dumps([(*pair, stride) for pair in settings]))
        for (degrees, weight), page in zip(settings, pages, strict=True):
            report = DarkFocusTweezer(θ=np.radians(degrees), gauss_weight=weight).analyze(bead)
            here, other = (page['ring'], page['axis']) if report['rho_eq_m'] > 0 else (page['axis'], page['ring'])
            assert_allclose(here['depth'] * scale, report['trap_depth_kT'], rtol=tolerance if report['trap_depth_kT'] > 3 else tolerance_low)
            assert other['depth'] < 0.05 * here['depth']
            assert abs(here['r'] - report['rho_eq_m'] * 1e6) < 0.03 * stride and abs(here['z'] - report['z_eq_m'] * 1e6) < 0.05 * stride
            if report['rho_eq_m'] == 0:
                assert_allclose(here['side'] * scale, report['barrier_rho_kT'], rtol=tolerance)
                assert_allclose(here['along'] * scale, report['barrier_z_kT'], rtol=tolerance)
