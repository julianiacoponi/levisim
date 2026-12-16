"""Cross-verification tests for the Dark Focus Tweezer web lab (Almeida et al., PRL 2023)."""

import json

import numpy as np
import pytest
from conftest import NODE, node_json, run_node

from levisim.web.server import STATIC_DIR, compute_dark_focus_state, dispatch_request

DARK_FOCUS_JS = STATIC_DIR / 'dark_focus_tweezer' / 'dark_focus_physics.js'


def _run_js_dark_focus(params: dict) -> dict:
    script = f"""
    import {{ computeDarkFocusStateJS }} from {json.dumps(str(DARK_FOCUS_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computeDarkFocusStateJS(params)));
    """
    return node_json(script, json.dumps(params))


@pytest.mark.parametrize(
    'params',
    [
        # Almeida 2023 baseline (trapped in dark focus, quartic non-Gaussian PDF)
        {'power_mW': 18.0, 'na': 0.46, 'phase_deg': 180.0, 'gauss_weight': 0.50, 'n_particle': 1.45, 'n_medium': 1.53},
        # High-NA tight bottle
        {'power_mW': 18.0, 'na': 0.80, 'phase_deg': 180.0, 'gauss_weight': 0.50, 'n_particle': 1.45, 'n_medium': 1.53},
        # Phase-detuned (partial dark focus)
        {'power_mW': 18.0, 'na': 0.46, 'phase_deg': 150.0, 'gauss_weight': 0.50, 'n_particle': 1.45, 'n_medium': 1.53},
        # Pure LG01 mode (trap lost: bright center repels low-index sphere)
        {'power_mW': 18.0, 'na': 0.46, 'phase_deg': 180.0, 'gauss_weight': 0.0, 'n_particle': 1.45, 'n_medium': 1.53},
        # High-index silica in water (m > 1: attractive force, dark core is unstable maximum)
        {'power_mW': 18.0, 'na': 0.46, 'phase_deg': 180.0, 'gauss_weight': 0.50, 'n_particle': 1.45, 'n_medium': 1.33},
    ],
)
def test_js_dark_focus_matches_python(params):
    """JS dark_focus_physics.js matches Python compute_dark_focus_state across all regimes."""
    if NODE is None:
        pytest.skip('node not installed')
    py_res = compute_dark_focus_state(params)
    js_res = _run_js_dark_focus(params)

    assert js_res['telemetry']['trapped'] == py_res['telemetry']['trapped']
    assert js_res['telemetry']['status'] == py_res['telemetry']['status']
    for key in (
        'm_ratio', 'alpha_cm', 'w0_um', 'zR_um', 'bottle_width_um', 'bottle_height_um',
        'dark_core_ratio', 'barrier_rho_kT', 'barrier_z_kT', 'trap_depth_kT',
        'fc_x_Hz', 'fc_z_Hz', 'x_rms_nm', 'z_rms_nm', 'kurtosis_x', 'kr_N_m3',
    ):
        assert js_res['telemetry'][key] == pytest.approx(py_res['telemetry'][key], rel=1e-6, abs=1e-9), key

    for arr_key in ('f_Hz', 'Sxx', 'Szz', 'x_um', 'z_um', 'I_x_norm', 'I_z_norm', 'V_x_kT', 'V_z_kT', 'pdf_x_um', 'pdf_x_gauss_um'):
        assert np.allclose(js_res[arr_key], py_res[arr_key], rtol=1e-5, atol=1e-12), arr_key


def test_dark_focus_physics_properties():
    """Verifies Almeida et al. (PRL 2023) physical signatures: dark core, NA scaling, non-Gaussian kurtosis, sign flip."""
    dft = compute_dark_focus_state({'power_mW': 18.0, 'na': 0.46, 'phase_deg': 180.0, 'gauss_weight': 0.5})
    tel = dft['telemetry']
    assert tel['trapped'] is True
    assert tel['dark_core_ratio'] == pytest.approx(0.0, abs=1e-12)
    assert tel['alpha_cm'] < 0.0
    # Bottle width W = 2 w0 ≈ 1.08 um at NA = 0.46, λ = 780 nm (paper p. 3: 1.0–1.1 um)
    assert 1.0 <= tel['bottle_width_um'] <= 1.15
    # Quartic radial potential yields platykurtic (sub-Gaussian) excess kurtosis ≈ -0.81
    assert -0.90 < tel['kurtosis_x'] < -0.65
    # Corner frequency in the experimental ballpark (~13.4 Hz)
    assert 8.0 < tel['fc_x_Hz'] < 22.0

    # NA scaling: doubling NA halves bottle width W and quarters height H
    dft_2na = compute_dark_focus_state({'power_mW': 18.0, 'na': 0.92, 'phase_deg': 180.0, 'gauss_weight': 0.5})
    assert dft_2na['telemetry']['bottle_width_um'] == pytest.approx(tel['bottle_width_um'] / 2.0, rel=1e-6)
    assert dft_2na['telemetry']['bottle_height_um'] == pytest.approx(tel['bottle_height_um'] / 4.0, rel=1e-6)

    # Pure LG01 mode loses the trap (paper p. 3)
    pure_lg = compute_dark_focus_state({'gauss_weight': 0.0})
    assert pure_lg['telemetry']['trapped'] is False

    # High-index particle (n_p > n_m) is not trapped at the dark focus
    water = compute_dark_focus_state({'n_particle': 1.45, 'n_medium': 1.33})
    assert water['telemetry']['trapped'] is False
    assert water['telemetry']['alpha_cm'] > 0.0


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


def test_js_dark_focus_krz_matches_2d_finite_difference():
    """JS quartic cross-coupling k_rho_z uses factor 8.0, matching 2D mixed finite differences of V(rho, z)."""
    if NODE is None:
        pytest.skip('node not installed')
    from levisim.core.units import mW, nm
    from levisim.physics.bead import Bead
    from levisim.physics.dark_focus import DarkFocusTweezer

    params = {'power_mW': 18.0, 'wavelength_nm': 780.0, 'na': 0.46, 'phase_deg': 180.0,
              'gauss_weight': 0.50, 'radius_nm': 575.0, 'n_particle': 1.45, 'n_medium': 1.53}
    js_res = _run_js_dark_focus(params)
    dft = DarkFocusTweezer(Power=18.0 * mW, λ=780.0 * nm, NA=0.46, n_medium=1.53,
                           θ=np.pi, gauss_weight=0.50, mie_overlap=True)
    bead = Bead(r=575.0 * nm, λ=780.0 * nm, εr=1.45 ** 2)

    # V(rho, z) ≈ (k_z/2) z^2 - k_rz rho^2 z^2 + (k_r/4) rho^4 (Almeida 2023 Eq. 2)
    # Using even symmetry in rho and z: [V(h,h) - V(h,0) - V(0,h) + V(0,0)] / h^4 = -k_rz
    h = 1e-8
    v_pp = dft.potential((h, 0.0, h), bead)
    v_p0 = dft.potential((h, 0.0, 0.0), bead)
    v_0p = dft.potential((0.0, 0.0, h), bead)
    v_00 = dft.potential((0.0, 0.0, 0.0), bead)
    krz_fd = -(v_pp - v_p0 - v_0p + v_00) / (h ** 4)
    assert js_res['telemetry']['krz_N_m3'] == pytest.approx(krz_fd, rel=1e-3)
