"""
Tests for the coherent-scattering cavity Three.js web interface and backend API.

Verifies that:
  - the standalone JavaScript LAM + complex Hessenberg QR engine (`cavity_physics.js`)
    agrees with Python `MultiTrap(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)`
    across 1x2 (Pontin 2023 node & cancellation point), 2x2 (Quickstart stable & unstable),
    and 8x2 (Iacoponi 2026 equal-spacing mechanical mode comb);
  - linear stability (`is_stable`, `max_growth_rate`) matches `MultiTrap.drift_eigenvalues`;
  - the `/api/cavity/spectra` HTTP dispatch route validates inputs and returns exact spectra.
"""

import json

import numpy as np
import pytest
from conftest import NODE, node_json
from web_engine_parity import assert_engines_agree_in_every_control

from levisim.core.units import kHz
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs
from levisim.web.server import STATIC_DIR, compute_cavity_spectra, dispatch_request

CAVITY_JS = STATIC_DIR / 'coherent_scattering_cavity' / 'cavity_physics.js'


def _run_js_cavity(params: dict) -> dict:
    """Evaluates `computeCavitySpectraJS(params)` in Node.js and returns parsed JSON."""
    script = (
        f"import {{ computeCavitySpectraJS }} from {json.dumps(CAVITY_JS.as_uri())};\n"
        f"const out = computeCavitySpectraJS({json.dumps(params)});\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    return node_json(script)


@pytest.mark.parametrize(
    'case_name, params',
    [
        (
            'quickstart_2x2_stable',
            dict(mode='physical', num_traps=2, delta_kHz=-450.0, phi_sw_pi=0.5, phi2_deg=30.0, num_points=64),
        ),
        (
            'quickstart_2x2_unstable',
            dict(mode='physical', num_traps=2, delta_kHz=-450.0, phi_sw_pi=0.5, phi2_deg=90.0, num_points=64),
        ),
        (
            'prr5_node',
            dict(mode='physical', num_traps=1, delta_kHz=-450.0, phi_sw_pi=0.5, phi2_deg=0.0, num_points=64),
        ),
        (
            'prr5_cancellation',
            dict(mode='physical', num_traps=1, delta_kHz=-450.0, phi_sw_pi=0.247, phi2_deg=0.0, num_points=64),
        ),
        (
            'prr5_antinode_side',
            dict(mode='physical', num_traps=1, delta_kHz=-450.0, phi_sw_pi=0.15, phi2_deg=0.0, num_points=64),
        ),
        (
            'prr8_8bead_comb',
            dict(
                mode='comb', num_traps=8, delta_kHz=-450.0, phi2_deg=0.0,
                comb_mid_kHz=300.0, comb_span_kHz=100.0, comb_g_kHz=-40.0,
                f_min_kHz=120.0, f_max_kHz=380.0, num_points=48,
            ),
        ),
    ],
)
def test_js_cavity_physics_matches_python_multitrap(case_name, params):
    """Browser LAM + QR eigenvalue engine matches Python `MultiTrap` across all regimes."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    py = compute_cavity_spectra(params)
    js = _run_js_cavity(params)

    # (the points around each line follow the eigenvalues, which the two engines give to about 1e-10)
    np.testing.assert_allclose(js['f_kHz'], py['f_kHz'], rtol=1e-9, atol=0)
    assert np.allclose(js['S_hh'], py['S_hh'], rtol=1e-5, atol=1e-12), f'{case_name}: S_hh mismatch'
    assert np.allclose(js['S_het'], py['S_het'], rtol=1e-5, atol=1e-12), f'{case_name}: S_het mismatch'

    for label, py_psd in py['S_pos'].items():
        assert np.allclose(js['S_pos'][label], py_psd, rtol=1e-5, atol=1e-12), (
            f'{case_name}: position PSD mismatch for {label}'
        )

    csd_scale = max(1.0, float(np.max(np.abs(py['S_x1y1_re']))))
    assert np.allclose(js['S_x1y1_re'], py['S_x1y1_re'], rtol=1e-5, atol=1e-7 * csd_scale), (
        f'{case_name}: Re S_x1y1 mismatch'
    )

    assert js['telemetry']['is_stable'] is py['telemetry']['is_stable'], f'{case_name}: stability flag mismatch'
    assert np.isclose(
        js['telemetry']['max_growth_rate'],
        py['telemetry']['max_growth_rate'],
        rtol=1e-4,
        atol=1e-1,
    ), f'{case_name}: max_growth_rate mismatch'

    for tkey in ('kappa_kHz', 'n_cav', 'gx1_kHz', 'gy1_kHz', 'gxy1_kHz'):
        assert np.isclose(js['telemetry'][tkey], py['telemetry'][tkey], rtol=1e-5, atol=1e-8), (
            f'{case_name}: telemetry mismatch in {tkey}'
        )


def test_quickstart_phase_stability_transition():
    """Quickstart 2x2 is linearly stable at φ2=30° and unstable (+2678 /s) at φ2=90°."""
    stable = compute_cavity_spectra({'num_traps': 2, 'phi2_deg': 30.0, 'num_points': 40})
    unstable = compute_cavity_spectra({'num_traps': 2, 'phi2_deg': 90.0, 'num_points': 40})

    assert stable['telemetry']['is_stable'] is True
    assert stable['telemetry']['max_growth_rate'] < 0.0

    assert unstable['telemetry']['is_stable'] is False
    assert unstable['telemetry']['max_growth_rate'] == pytest.approx(2678.0, rel=0.05)


def test_prr5_cross_spectrum_flips_sign_across_cancellation_point():
    """Re S_x1y1 flips sign between node side (Φ=0.35π) and antinode side (Φ=0.15π) of Φc."""
    node_side = compute_cavity_spectra({'num_traps': 1, 'phi_sw_pi': 0.35, 'f_min_kHz': 130, 'f_max_kHz': 160, 'num_points': 120})
    anti_side = compute_cavity_spectra({'num_traps': 1, 'phi_sw_pi': 0.15, 'f_min_kHz': 130, 'f_max_kHz': 160, 'num_points': 120})

    # Dominant peak near y1 (~135 kHz) flips sign across the Pontin 2023 cancellation point Φc ≈ 0.247π
    def peak(spectra):
        near_y1 = np.abs(np.asarray(spectra['f_kHz']) - 135.0) < 2.5
        cross = np.asarray(spectra['S_x1y1_re'])[near_y1]
        return cross[np.argmax(np.abs(cross))]

    assert peak(node_side) * peak(anti_side) < 0.0


def test_cavity_dispatch_routes_and_validation(tmp_path):
    """HTTP router exposes coherent_scattering_cavity lab and validates POST payloads."""
    fake_three = tmp_path / 'three'
    (fake_three / 'build').mkdir(parents=True)
    (fake_three / 'build' / 'three.module.js').write_text('// stub\n', encoding='utf-8')

    status, _, body, _ = dispatch_request('GET', '/api/health')
    assert status == 200
    assert 'coherent_scattering_cavity' in json.loads(body.decode('utf-8'))['labs']

    status, ctype, body, _ = dispatch_request('GET', '/coherent_scattering_cavity/', three_dir=fake_three)
    assert status == 200 and 'text/html' in ctype
    assert '/vendor/three/build/three.module.js' in body.decode('utf-8')

    status, _, body, _ = dispatch_request(
        'POST', '/api/cavity/spectra',
        json.dumps({'num_traps': 2, 'phi2_deg': 30.0, 'num_points': 40}).encode('utf-8'),
    )
    assert status == 200
    payload = json.loads(body.decode('utf-8'))
    assert payload['engine'] == 'python-levisim'
    assert payload['telemetry']['is_stable'] is True
    assert len(payload['S_hh']) == len(payload['f_kHz']) > 64    # equidistant points, and more around the lines

    status, _, _, _ = dispatch_request(
        'POST', '/api/cavity/spectra',
        json.dumps({'mode': 'invalid'}).encode('utf-8'),
    )
    assert status == 400


@pytest.mark.parametrize(
    'params',
    [
        {'num_traps': 2, 'axes_per_trap': 1, 'phi_deg_list': [0.0, 40.0], 'theta_deg_list': [35.0, 60.0], 'num_points': 40},
        {'num_traps': 1, 'axes_per_trap': 3, 'phi_sw_pi': 0.35, 'theta_deg_list': [45.0], 'auto_freq': True, 'num_points': 50},
        {'num_traps': 2, 'axes_per_trap': 2, 'power_mW': 900.0, 'phi_deg_list': [15.0, 55.0], 'theta_deg_list': [30.0, 65.0], 'auto_freq': True, 'num_points': 40},
    ],
)
def test_js_cavity_1d_3d_per_tweezer_and_auto_freq_match_python(params):
    """JS cavity_physics.js matches Python MultiTrap for 1D, 3D, per-tweezer phi/theta, and auto_freq."""
    if NODE is None:
        pytest.skip('node not installed')
    py_res = compute_cavity_spectra(params)
    js_res = _run_js_cavity(params)

    assert np.allclose(js_res['f_kHz'], py_res['f_kHz'], rtol=1e-6, atol=1e-6)
    assert np.allclose(js_res['S_hh'], py_res['S_hh'], rtol=2e-3, atol=1e-5)
    assert np.allclose(js_res['S_het'], py_res['S_het'], rtol=2e-3, atol=1e-5)
    assert js_res['telemetry']['is_stable'] == py_res['telemetry']['is_stable']
    for key in ('gx1_kHz', 'gy1_kHz', 'gxy1_kHz'):    # g_y1 is 0 with one axis per particle: there is no motion y1
        assert js_res['telemetry'][key] == pytest.approx(py_res['telemetry'][key], rel=1e-9, abs=1e-15), key
    assert set(js_res['S_pos'].keys()) == set(py_res['S_pos'].keys())
    if params.get('axes_per_trap') == 3:
        assert 'z1' in js_res['S_pos']
        assert np.allclose(js_res['S_pos']['z1'], py_res['S_pos']['z1'], rtol=3e-3, atol=1e-6)
    if params.get('power_mW') == 900.0:
        # Auto frequency tracking shifts x-axis above the default 165 kHz window
        assert max(js_res['f_kHz']) > 190.0


def test_cavity_gas_damping_scales_with_temperature_and_matches_js():
    """Gas damping scales as T^{-1/2} (via vth = sqrt(8 kB T / (pi m_air))) and JS matches Python."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    # Verify JS and Python agree at non-300 K temperatures
    for T in (100.0, 400.0):
        params = {'mode': 'comb', 'num_traps': 1, 'temperature_K': T, 'pressure_mbar': 1e-2, 'num_points': 48}
        py = compute_cavity_spectra(params)
        js = _run_js_cavity(params)
        assert np.allclose(js['S_hh'], py['S_hh'], rtol=1e-5, atol=1e-12)
        assert np.allclose(js['S_pos']['x1'], py['S_pos']['x1'], rtol=1e-5, atol=1e-12)

    # Verify linewidth Γ scales as T^{-1/2} (not T^{-1} as with hardcoded vth=500)
    # Using comb mode with g=0 isolates pure mechanical gas damping: Re(λ) = -Γ/2
    low_T = compute_cavity_spectra({'mode': 'comb', 'num_traps': 1, 'comb_g_kHz': 0.0, 'temperature_K': 100.0, 'pressure_mbar': 1e-2, 'num_points': 32})
    high_T = compute_cavity_spectra({'mode': 'comb', 'num_traps': 1, 'comb_g_kHz': 0.0, 'temperature_K': 400.0, 'pressure_mbar': 1e-2, 'num_points': 32})
    gamma_100 = -2.0 * low_T['mech_eigenvalues'][0]['re']
    gamma_400 = -2.0 * high_T['mech_eigenvalues'][0]['re']
    # T quadruples -> Γ halves (ratio = 2.0, NOT 4.0)
    assert gamma_100 / gamma_400 == pytest.approx(2.0, rel=1e-6)


def test_cavity_two_off_node_traps_phase_180_cancel_destructively():
    """Complex tweezer phase factors e^{i φ_n} make two off-node traps at φ2=180° cancel destructively."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    common = dict(mode='physical', num_traps=2, delta_kHz=-450.0, phi_sw_pi=0.25, num_points=48)
    in_phase_py = compute_cavity_spectra({**common, 'phi2_deg': 0.0})
    anti_phase_py = compute_cavity_spectra({**common, 'phi2_deg': 180.0})
    anti_phase_js = _run_js_cavity({**common, 'phi2_deg': 180.0})

    # Destructive interference at φ2=180° suppresses n_cav by > 100x relative to φ2=0°
    assert anti_phase_py['telemetry']['n_cav'] < 1e-2 * in_phase_py['telemetry']['n_cav']
    assert anti_phase_js['telemetry']['n_cav'] == pytest.approx(anti_phase_py['telemetry']['n_cav'], rel=1e-5)
    assert np.allclose(anti_phase_js['S_hh'], anti_phase_py['S_hh'], rtol=1e-5, atol=1e-12)


def test_cavity_js_photon_recoil_nonzero_at_zero_gas_pressure():
    """Photon recoil diffusion remains finite and non-zero in cavity_physics.js at pressure_mbar=0."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    base = dict(mode='physical', num_traps=1, delta_kHz=-450.0, phi_sw_pi=0.5, pressure_mbar=0.0, num_points=48)
    with_rec = _run_js_cavity({**base, 'photon_recoil': True})
    no_rec = _run_js_cavity({**base, 'photon_recoil': False})

    assert np.all(np.isfinite(with_rec['S_hh']))
    assert np.all(np.isfinite(with_rec['S_pos']['x1']))
    assert max(with_rec['S_pos']['x1']) > max(no_rec['S_pos']['x1'])


def test_focus_arrows_have_labels_and_twist_arcs():
    """The mode-orientation arrows at the focus carry floating labels, and two arcs (with their
    true angles) mark the dynamic and static twists of the mode axis from the tweezer's x axis"""
    import web_scene_harness as harness
    if not harness.available():
        pytest.skip('node or the three package not available')
    out = harness.run('coherent_scattering_cavity', r"""
    const tel = { dyn_angle_deg: -1.14, cs_angle_deg: -4.36, mode_angle_deg: -5.5, is_stable: true };
    const turn = (t) => { app.vecDyn.rotation.y = 3 * t.dyn_angle_deg * Math.PI / 180; app.vecCs.rotation.y = 3 * t.cs_angle_deg * Math.PI / 180;
      app.vecNet.rotation.y = 3 * t.mode_angle_deg * Math.PI / 180; app._layoutModeLabels(0, t); };
    turn(tel);
    out.tips = Object.fromEntries(Object.entries(app.modeLabels).map(([k, l]) => [k, l.userData.text]));
    out.arcText = Object.fromEntries(Object.entries(app.modeArcLabels).map(([k, l]) => [k, l.userData.text]));
    out.arcVisible = Object.fromEntries(Object.entries(app.modeArcs).map(([k, a]) => [k, a.visible]));
    out.inGroup = [...Object.values(app.modeLabels), ...Object.values(app.modeArcs)].every(o => o.parent === app.modeVecGroup);
    // at the node there is no static twist, and its arc hides
    turn({ ...tel, cs_angle_deg: 0 });
    out.csAtNode = app.modeArcs.cs.visible;
    // the labels keep apart seen from above (in the plane of the arrows)
    turn(tel);
    const ls = [...Object.values(app.modeLabels), ...Object.values(app.modeArcLabels)].map(l => l.position);
    let gap = Infinity;
    for (let i = 0; i < ls.length; i++) for (let j = i + 1; j < ls.length; j++) gap = Math.min(gap, Math.hypot(ls[i].x - ls[j].x, ls[i].z - ls[j].z));
    out.minGap = gap;
    """)
    assert out['inGroup']
    assert out['tips']['net'] == 'mode axis' and out['tips']['dyn'].startswith('Θ_dyn') and out['tips']['cs'].startswith('Θ_CS')
    assert out['arcText'] == {'dyn': 'Θ_dyn = −1.14°', 'cs': 'Θ_CS = −4.36°'}
    assert out['arcVisible'] == {'dyn': True, 'cs': True} and out['csAtNode'] is False
    assert out['minGap'] >= 0.15, out['minGap']


def test_top_lens_fades_from_above_and_angles_follow_the_number_of_traps():
    import web_scene_harness as harness
    if not harness.available():
        pytest.skip('node or the three package not available')
    out = harness.run('coherent_scattering_cavity', r"""
    app._rebuildParticleArray(1);
    const look = (pos, tgt) => { app.camera.position.set(...pos); app.camera.lookAt(new THREE.Vector3(...tgt)); app.camera.updateMatrixWorld(); return app._fadeTopLens(); };
    out.bench = look([0.69, 9.94, 22.4], [0.4, 1.75, -0.8]);
    out.benchVisible = app.firstTopLens.visible;
    out.above = look([-1.63, 6.48, 1.4], [-1.65, 1.88, 0.85]);
    out.aboveVisible = app.firstTopLens.visible;
    // shared materials are not touched: the other tweezers' lenses stay opaque
    out.sharedOpacity = app.mats.anodized ? app.mats.anodized.opacity : 1;
    out.places = typeof app.flyToTrapTop === 'function';
    """)
    assert out['bench'] == 1 and out['benchVisible']
    assert out['above'] < 0.1 and not out['aboveVisible']
    assert out['sharedOpacity'] == 1 and out['places']
    app = (STATIC_DIR / 'coherent_scattering_cavity' / 'cavity_scene.js').read_text(encoding='utf-8')
    assert 'this.setShowModeVectors(params.num_traps === 1);' in app
    js = (STATIC_DIR / 'coherent_scattering_cavity' / 'app.js').read_text(encoding='utf-8')
    assert "label: 'Above the first trap'" in js and 'onModeVectorsDefault' in js


def test_js_cavity_matches_core_v1_multitrap_defaults():
    """JS cavity_physics.js matches core levisim 1.0 MultiTrap defaults (static shifts, dispersive, envelope, eff pol)."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    from levisim.core.units import cm, degrees, kHz, mbar, mW, nm, μm
    from levisim.multiphysics.enums import QuantumLinearTheoryMethod
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.physics.bead import Bead
    from levisim.physics.tweezer import Tweezer

    # 2x3 off-node system with non-zero tweezer phase: exercises ALL 1.0 defaults simultaneously
    params = dict(
        mode='physical', num_traps=2, axes_per_trap=3, delta_kHz=-450.0,
        phi_sw_pi=0.25, phi2_deg=30.0, power_mW=485.0, radius_nm=60.1,
        f_min_kHz=20.0, f_max_kHz=175.0, num_points=64,
    )
    js = _run_js_cavity(params)
    f_kHz = np.asarray(js['f_kHz'])
    tweezers = [
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=0.0),
        Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.950 * μm, wy0=1.050 * μm, θ=45.0 * degrees, φ=30.0 * degrees),
    ]
    beads = [Bead(r=60.1 * nm, Φ=0.25 * np.pi), Bead(r=60.2 * nm, Φ=0.25 * np.pi)]
    # Core 1.0 MultiTrap with NO legacy flag overrides
    mtrap = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, tweezers=tweezers, beads=beads,
        gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
        cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
        photon_recoil=True, ω_range=f_kHz * kHz,
    )
    LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
    S_hh, S_het = mtrap.homodyne_and_heterodyne_spectra(LAM)
    _, psd_dict = mtrap.all_position_power_spectra(LAM, zpf_scaled=True)

    assert np.allclose(js['S_hh'], S_hh, rtol=1e-5, atol=1e-12)
    assert np.allclose(js['S_het'], S_het, rtol=1e-5, atol=1e-12)
    for label, arr in psd_dict.items():
        assert np.allclose(js['S_pos'][label], arr, rtol=1e-5, atol=1e-12), label
    assert js['telemetry']['is_stable'] is bool(mtrap.is_stable)
    assert js['telemetry']['max_growth_rate'] == pytest.approx(float(mtrap.max_growth_rate), rel=1e-5, abs=1e-3)
    for d_js, d_py in zip(js['telemetry']['dimensions'], mtrap.dimensions.values()):
        assert d_js['omega_kHz'] == pytest.approx(float(d_py.Ω / kHz), rel=1e-6)
        assert d_js['g_kHz'] == pytest.approx(float(d_py.g / kHz), rel=1e-6)
        assert d_js['gxy_kHz'] == pytest.approx(float(d_py.gxy / kHz), rel=1e-6)


def test_pontin_mode_angle_matches_drift_eigenvector_and_cancels():
    """Pontin 2023 mode_angle_deg rotates across Φ and cancels near Φ_c ≈ 0.247π, matching drift eigenvectors."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    from levisim.core.units import cm, degrees, kHz, mbar, mW, nm, μm
    from levisim.multiphysics.multitrap import MultiTrap
    from levisim.physics.bead import Bead
    from levisim.physics.tweezer import Tweezer

    angles_py = {}
    for phi_pi in (0.5, 0.35, 0.247, 0.15):
        params = dict(mode='physical', num_traps=1, delta_kHz=-450.0, phi_sw_pi=phi_pi, num_points=32)
        py = compute_cavity_spectra(params)
        js = _run_js_cavity(params)
        for key in ('mode_angle_deg', 'dyn_angle_deg', 'cs_angle_deg'):
            assert js['telemetry'][key] == pytest.approx(py['telemetry'][key], rel=1e-5, abs=1e-4)

        # Independently check against the true drift-matrix physical eigenvector
        tw = Tweezer(Power=485.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm, θ=45.0 * degrees, φ=0.0)
        b = Bead(r=60.1 * nm, Φ=phi_pi * np.pi)
        mt = MultiTrap(
            num_traps=1, Cartesian_axes_per_trap=2, tweezers=[tw], beads=[b],
            gas_kwargs=dict(P=1e-6 * mbar, T=300.0),
            cavity_kwargs=dict(Δ=-450.0 * kHz, L=0.96 * cm, w=61.0 * μm, Finesse=40_000.0, θhom=45.0 * degrees),
            photon_recoil=True, dropped_axis_warning=False,
        )
        vals, vecs = np.linalg.eig(mt.drift_matrix)
        mech = [(v.imag, vecs[:, i]) for i, v in enumerate(vals) if v.imag > 50 * kHz and abs(v.real) < 0.25 * mt.cavity.κ]
        mech.sort(key=lambda t: -t[0])
        vx = mech[0][1]
        dx, dy = mt.dimensions['x1'], mt.dimensions['y1']
        eig_deg = float(np.degrees(np.arctan(np.real(((vx[4] + vx[5]) * dy.zpf) / ((vx[2] + vx[3]) * dx.zpf)))))
        assert py['telemetry']['mode_angle_deg'] == pytest.approx(eig_deg, abs=0.1)
        angles_py[phi_pi] = py['telemetry']['mode_angle_deg']

    # Rotates monotonically from negative at node through ~0 at Φ_c ≈ 0.247π to positive near antinode
    assert angles_py[0.5] < -4.0
    assert abs(angles_py[0.247]) < 0.2
    assert angles_py[0.15] > 2.0


@pytest.mark.parametrize('waists_um, phi_sw_pi', [([1.02, 0.95], 0.37), ([1.02, 0.95], 0.2), ([0.95, 1.02], 0.37), ([0.95, 1.02], 0.2)])
def test_mode_tilt_is_the_direction_of_the_motion_in_the_spectra(waists_um, phi_sw_pi):
    """
    The tilt is that of the x-like mode, whether Ω_x is above Ω_y or below. On the line of that mode the particle moves
    along (x, y) ∝ (S_xx, S_xy), which gives the same angle without the drift matrix.
    """
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    # a small bead, whose lines are much narrower than their distance
    params = dict(num_traps=1, radius_nm=35.0, finesse=70e3, pressure_mbar=1e-9, theta_tw_deg=50.0, delta_kHz=-450.0,
                  tweezer_waists_um=waists_um, phi_sw_pi=phi_sw_pi, auto_freq=True)
    py = compute_cavity_spectra(params)
    Ωx, Ωy = (mode['omega_kHz'] for mode in py['telemetry']['dimensions'])
    assert (Ωx < Ωy) == (waists_um[0] > waists_um[1])
    line = np.argmax(py['S_pos']['x1'])
    # (the spectra are in units of the zero-point fluctuations, which are ∝ 1/√Ω)
    y_over_x = py['S_x1y1_re'][line] / py['S_pos']['x1'][line] * np.sqrt(Ωx / Ωy)
    for engine in (py, _run_js_cavity(params)):
        assert engine['telemetry']['mode_angle_deg'] == pytest.approx(np.degrees(np.arctan(y_over_x)), rel=0.01)


def test_without_coupling_the_modes_are_not_turned():
    """At the node the static cavity field is zero and turns nothing, also for Ω_x < Ω_y; the couplings of the drift
    matrix and the two partial angles are the same in both engines"""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    params = dict(num_traps=1, tweezer_waists_um=[1.02, 0.95], phi_sw_pi=0.5)
    py, js = compute_cavity_spectra(params)['telemetry'], _run_js_cavity(params)['telemetry']
    for telemetry in (py, js):
        assert abs(telemetry['cs_angle_deg']) < 1e-9
        assert 0 < telemetry['dyn_angle_deg'] < 45
    assert js['dyn_angle_deg'] == pytest.approx(py['dyn_angle_deg'], rel=1e-9)


@pytest.mark.parametrize('params, spectrum', [
    ({}, 'S_hh'),                                        # the page as it opens
    ({'theta_tw_deg': 5.0}, 'S_hh'),                     # x and y are hidden from the cavity: weak damping
    ({'theta_tw_deg': 5.0}, 'x1'),
    ({'axes_per_trap': 3, 'auto_freq': True}, 'z1'),     # z is damped by the gas alone
])
def test_narrow_lines_are_drawn_to_their_full_height(params, spectrum):
    """Both engines put points on every line, so that the highest point of a curve is the top of the line"""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    def height(result):
        return max(result[spectrum] if spectrum in result else result['S_pos'][spectrum])

    py, js = compute_cavity_spectra(params), _run_js_cavity(params)
    # the same spectrum on 1500 equidistant points across each line that the page shows
    tops = []
    for mode in py['mech_eigenvalues']:
        f0, half_width = mode['im'], abs(mode['re']) / (2e3 * np.pi)
        if py['f_kHz'][0] < f0 < py['f_kHz'][-1]:
            window = dict(auto_freq=False, f_min_kHz=f0 - 3 * half_width, f_max_kHz=f0 + 3 * half_width, num_points=1500)
            tops.append(height(compute_cavity_spectra({**params, **window})))
    assert height(py) == pytest.approx(max(tops), rel=0.01)
    assert height(js) == pytest.approx(max(tops), rel=0.01)


def test_telemetry_without_spectra_is_the_same():
    """The maps and missions ask for the telemetry alone, which skips the spectra and changes no number"""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    params = {'num_traps': 2, 'phi_sw_pi': 0.3}
    fast = _run_js_cavity({**params, 'telemetry_only': True})
    assert fast['f_kHz'] == [] and fast['S_hh'] == []
    assert fast['telemetry'] == _run_js_cavity(params)['telemetry']


def test_js_cavity_3d_comb_mode_matches_python_multitrap():
    """JS 3D comb mode spaces x,y across [Ω_mid ± Ω_span/2] and sets Ω_z = Ω_x / 10."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    params = dict(
        mode='comb', num_traps=2, axes_per_trap=3, delta_kHz=-450.0, phi2_deg=45.0,
        comb_mid_kHz=300.0, comb_span_kHz=100.0, comb_g_kHz=-40.0,
        f_min_kHz=20.0, f_max_kHz=400.0, num_points=64,
    )
    py = compute_cavity_spectra(params)
    js = _run_js_cavity(params)

    assert np.allclose(js['S_hh'], py['S_hh'], rtol=1e-5, atol=1e-12)
    for label, arr in py['S_pos'].items():
        assert np.allclose(js['S_pos'][label], arr, rtol=1e-5, atol=1e-12), label
    dims = {d['label']: d['omega_kHz'] for d in js['telemetry']['dimensions']}
    assert dims['z1'] == pytest.approx(dims['x1'] / 10.0, rel=1e-12)
    assert dims['z2'] == pytest.approx(dims['x2'] / 10.0, rel=1e-12)


def test_js_cavity_follows_the_core_in_every_control():
    """
    One change at a time from a generic setting: two stable traps of three motions, off the node, homodyne angle 25° (at 45°
    exchanging the two quadratures would go unnoticed). They become unstable at a phase of 65°. Then a mode comb.
    """
    setting = dict(
        num_traps=2, axes_per_trap=3, delta_kHz=-380, finesse=33e3, L_cm=1.1, waist_um=52, theta_hom_deg=25, theta_tw_deg=50, phi_sw_pi=0.42,
        phi2_deg=12, power_mW=430, radius_nm=65, pressure_mbar=2e-3, temperature_K=250, f_min_kHz=20, f_max_kHz=190, num_points=64,
    )
    changes = [
        dict(theta_hom_deg=117), dict(theta_hom_deg=0), dict(L_cm=0.8), dict(finesse=52e3), dict(waist_um=70), dict(delta_kHz=-600),
        dict(theta_tw_deg=62), dict(phi_sw_pi=0.55), dict(phi2_deg=65), dict(phi2_deg=140), dict(power_mW=350), dict(radius_nm=48), dict(density=2300),
        dict(eps_r=2.1), dict(wavelength_nm=1550), dict(pressure_mbar=2e-2), dict(temperature_K=90),
        dict(photon_recoil=False, pressure_mbar=1e-4), dict(num_traps=3), dict(axes_per_trap=2), dict(tweezer_waists_um=[0.8, 1.1]),
        dict(phi_deg_list=[20, 75]), dict(theta_deg_list=[20, 55]),
        dict(mode='comb', comb_mid_kHz=260, comb_span_kHz=70, comb_g_kHz=-25, f_min_kHz=200, f_max_kHz=320),
    ]
    # the points beside a line sit at multiples of its width: 0.106 Hz without recoil at 1e-4 mbar, which the browser finds to 2e-8 (a
    # few 1e-12 of the largest eigenvalue), so that the spectra are compared at frequencies that differ by as much
    assert_engines_agree_in_every_control(CAVITY_JS, 'computeCavitySpectraJS', compute_cavity_spectra, setting, changes, rtol=1e-6)


def test_comb_modes_agree_with_the_core():
    """Every mode of a comb of eight (4 traps, 2 axes), from the browser and from MultiTrap: frequency and width to 1e-6 kHz"""
    mtrap = MultiTrap(
        num_traps=4, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=dict(Ω_model='equal spacing', Ω_mid=300 * kHz, Ω_span=70 * kHz, toy_gx=-40 * kHz, toy_gy=-40 * kHz),
    )
    comb = dict(mode='comb', num_traps=4, comb_mid_kHz=300, comb_span_kHz=70, comb_g_kHz=-40, phi2_deg=0, delta_kHz=-450)
    modes = np.array([λ['re'] + 1j * λ['im_kHz'] * kHz for λ in _run_js_cavity(comb)['eigenvalues']])
    np.testing.assert_allclose(np.sort_complex(-1j * modes), np.sort_complex(-1j * mtrap.drift_eigenvalues), rtol=0, atol=1e-6 * kHz)


def test_cavity_api_rejects_null_in_numeric_lists_with_400():
    """Non-finite or null entries in phi_deg_list / theta_deg_list return HTTP 400 instead of 500."""
    for payload in (
        {'phi_deg_list': [None]},
        {'theta_deg_list': [45.0, None]},
        {'phi_deg_list': 'not-a-list'},
        {'mode': 'comb', 'phi_deg_list': [0.0, None]},
    ):
        status, _, body, _ = dispatch_request('POST', '/api/cavity/spectra', json.dumps(payload).encode('utf-8'))
        assert status == 400, (payload, status, body)


def test_cavity_app_1d_cross_guard_axes_sync_and_light_eigen_palette():
    """Regression coverage for B-14 and B-16 in coherent_scattering_cavity/app.js."""
    src = (STATIC_DIR / 'coherent_scattering_cavity' / 'app.js').read_text(encoding='utf-8')
    # B-16: only plot cross-spectrum when both x1 and y1 exist, and sync #val-axes in syncSlidersFromState
    assert "posLabels.includes('x1') && posLabels.includes('y1')" in src
    assert "set('sel-axes'" in src and "'val-axes'" in src
    # B-14: eigen damped modes use theme colorIndex: 2 instead of hardcoded low-contrast #34d399
    assert "color: '#34d399'" not in src
    assert "label: 'damped modes', colorIndex: 2" in src
    assert "colorLight: '#dc2626'" in src


def test_js_cavity_uhv_lyapunov_dark_modes_and_static_instability():
    """Bartels-Stewart Lyapunov stays accurate at UHV with uncoupled/dark modes; static instability is flagged."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    # A-11: UHV 3D node & theta=90 uncoupled/dark modes match Python (no NaN, no 81x underflow)
    for params in (
        {'axes_per_trap': 3, 'phi_sw_pi': 0.5, 'pressure_mbar': 1e-10, 'num_points': 32},
        {'theta_tw_deg': 90.0, 'phi_sw_pi': 0.5, 'pressure_mbar': 1e-10, 'num_points': 32},
    ):
        py_res = compute_cavity_spectra(params)
        js_res = _run_js_cavity(params)
        py_occ = py_res['telemetry']['occupations']
        js_occ = js_res['telemetry']['occupations']
        assert py_occ is not None and js_occ is not None
        for label, py_val in py_occ.items():
            assert np.isfinite(js_occ[label]), (params, label, js_occ[label])
            assert js_occ[label] == pytest.approx(py_val, rel=5e-4, abs=1e-4), (params, label)

    # A-29: static cavity instability (1 + K_jj/(m Ω_tw^2) <= 0) is cleanly flagged
    unst = _run_js_cavity({
        'delta_kHz': 200.0, 'phi_sw_pi': 0.1, 'power_mW': 2000.0,
        'finesse': 200000.0, 'radius_nm': 150.0, 'num_points': 32,
    })
    assert unst['telemetry']['static_unstable'] is True
    assert unst['telemetry']['is_stable'] is False
    assert unst['telemetry']['occupations'] is None


@pytest.mark.parametrize('params, axis, modelled', [
    ({'phi2_deg': 90.0, 'delta_kHz': -50.0, 'phi_sw_pi': 0.10}, 'z', False),
    ({'phi2_deg': 90.0, 'delta_kHz': -50.0, 'phi_sw_pi': 0.10, 'axes_per_trap': 3}, 'z', True),
    ({'phi2_deg': 0.0, 'delta_kHz': 150.0, 'phi_sw_pi': 0.10, 'axes_per_trap': 3}, 'z', True),
])
def test_both_engines_name_the_axis_along_which_the_cavity_field_empties_a_trap(params, axis, modelled):
    """
    The static cavity field can outweigh the tweezer along an axis. The particle is then lost, whether or not the model
    has that axis: no steady state, no phonon numbers, and no growth rate, which the oscillator model does not give.
    """
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    # MultiTrap refuses the system as soon as the axis is modelled
    with pytest.raises(ValueError, match=f'make {axis}1 statically unstable'):
        compute_cavity_spectra({**params, 'axes_per_trap': 3})
    js = _run_js_cavity(params)
    engines = [js] if modelled else [js, compute_cavity_spectra(params)]
    for telemetry in (engine['telemetry'] for engine in engines):
        assert telemetry['is_stable'] is False and telemetry['static_unstable'] is True
        assert telemetry['static_unstable_axes'] == [axis]
        assert telemetry['max_growth_rate'] is None and telemetry['occupations'] is None
    assert len(js['f_kHz']) == len(js['S_hh']) == (0 if modelled else len(engines[-1]['f_kHz']))
