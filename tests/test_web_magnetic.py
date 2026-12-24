"""Cross-verification tests for the Diamagnetic Magnetic Trap web lab and Python MagneticTrap API."""

import json
import re

import numpy as np
import pytest
import web_scene_harness
from conftest import NODE, node_json
from scipy.integrate import quad, trapezoid
from web_engine_parity import assert_engines_agree_in_every_control

from levisim.core.constants import kB
from levisim.web.server import STATIC_DIR, compute_magnetic_spectra, dispatch_request

MAGNETIC_JS = STATIC_DIR / 'magnetic_trap' / 'magnetic_physics.js'

# the gradient of the quadrupole term at the field zero is ¼ √(15/π) |a2| / r0
_QUAD = np.sqrt(15.0 / np.pi) / 4.0


def _pole_piece_trap(a2, a3, a4, r0_um):
    return {'field_model': 'multipole', 'b_grad_T_m': _QUAD * abs(a2) / (r0_um * 1e-6), 'gap_mm': r0_um * 1e-3,
            'a3_over_a2': a3 / a2, 'a4_over_a2': a4 / a2}


# Slezak et al., New J. Phys. 20, 063028 (2018): silica, diameter 1.54 μm, (59.6, 96.9, 7.01) Hz; the
# coefficients are the fit of notebooks/papers/magnetic/2018_slezak_..._njp.ipynb
SLEZAK_2018 = {'material': 'silica', **_pole_piece_trap(-0.79363, 0.007238, 0.22319, 75.0), 'radius_um': 0.77,
               'rho_kg_m3': 2200.0, 'temperature_K': 295.0, 'shape_correction': False,
               'pressure_mbar': 1.33322e-4, 'num_points': 64}
# Hsu et al., Sci. Rep. 6, 30125 (2016): published a2, a3, a4 at y0 = 75 μm, 28 pg nanodiamond cluster
HSU_2016 = {'material': 'diamond', **_pole_piece_trap(-1.3, 0.018, 0.72, 75.0), 'radius_um': 1.24,
            'temperature_K': 295.0, 'shape_correction': False, 'pressure_mbar': 7e-8, 'num_points': 64}


def _run_js_magnetic(params: dict) -> dict:
    script = f"""
    import {{ computeMagneticSpectraJS }} from {json.dumps(str(MAGNETIC_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computeMagneticSpectraJS(params)));
    """
    return node_json(script, json.dumps(params))


def _psd_close(js_res: dict, py_res: dict, axis: str) -> bool:
    """
    Compares a PSD of the two engines point by point. A line that is much narrower than the resolution of 0.05 Hz is
    drawn as a box of that width; on its two edges the PSD changes within the true width of the line (10⁻⁸ Hz in
    ultra-high vacuum), so that the last digits of the frequency count there.
    """
    js, py = (np.array(res[f'S{axis}{axis}']) for res in (js_res, py_res))
    on_edge = np.isclose(np.abs(np.array(py_res['f_Hz']) - py_res['telemetry'][f'f{axis}_Hz']), 0.025, rtol=1e-9, atol=0)
    return bool(np.allclose(js[~on_edge], py[~on_edge], rtol=1e-10, atol=0) and np.allclose(js[on_edge], py[on_edge], rtol=1e-5, atol=0))


@pytest.mark.parametrize(
    'params',
    [
        {'material': 'graphite', 'b_grad_T_m': 380.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64},
        {'material': 'silica', 'b_grad_T_m': 1450.0, 'gap_mm': 0.6, 'radius_um': 3.0, 'num_points': 64},
        {'material': 'bismuth', 'b_grad_T_m': 800.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64},
        {'material': 'graphite', 'b_grad_T_m': 90.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64},
        SLEZAK_2018,
        {**SLEZAK_2018, 'gravity_g': 0.4, 'shape_correction': True, 'pressure_mbar': 2.7e-10},
        HSU_2016,
        {**HSU_2016, 'material': 'bismuth', 'radius_um': 3.0, 'gap_mm': 0.2, 'b_grad_T_m': 3000.0},
    ],
)
def test_js_magnetic_matches_python_magnetic_trap(params):
    """JS magnetic_physics.js matches Python MagneticTrap stiffness, frequencies, y_eq, depth, and PSDs."""
    if NODE is None:
        pytest.skip('node not installed')
    py_res = compute_magnetic_spectra(params)
    js_res = _run_js_magnetic(params)

    assert js_res['telemetry']['is_levitated'] == py_res['telemetry']['is_levitated']
    # both engines use the CODATA 2022 μ0 of levisim.core.constants
    assert js_res['telemetry']['fx_Hz'] == pytest.approx(py_res['telemetry']['fx_Hz'], rel=1e-12)
    assert js_res['telemetry']['fy_Hz'] == pytest.approx(py_res['telemetry']['fy_Hz'], rel=1e-12)
    assert js_res['telemetry']['fz_Hz'] == pytest.approx(py_res['telemetry']['fz_Hz'], rel=1e-12)
    assert js_res['telemetry']['levitation_margin'] == pytest.approx(py_res['telemetry']['levitation_margin'], rel=1e-12, abs=0)
    assert js_res['telemetry']['B_eq_T'] == pytest.approx(py_res['telemetry']['B_eq_T'], rel=1e-12, abs=1e-15)
    assert len(js_res['f_Hz']) == len(py_res['f_Hz'])
    assert np.allclose(js_res['f_Hz'], py_res['f_Hz'], rtol=1e-9)
    assert _psd_close(js_res, py_res, 'z')
    assert np.allclose(js_res['potential']['B_T'], py_res['potential']['B_T'], rtol=1e-12, atol=1e-15)
    assert js_res['telemetry']['y_eq_um'] == pytest.approx(py_res['telemetry']['y_eq_um'], rel=1e-12)
    # rel=1e-6 accounts for magnetic_trap_report._ray_depth's 400-point trapezoid O(h^2) ~ 1.8e-7 vs exact U(r)
    assert js_res['telemetry']['trap_depth_K'] == pytest.approx(py_res['telemetry']['trap_depth_K'], rel=1e-6, abs=1e-12)
    assert js_res['telemetry']['chi_eff'] == pytest.approx(py_res['telemetry']['chi_eff'], rel=1e-12, abs=0)
    assert _psd_close(js_res, py_res, 'x')
    assert _psd_close(js_res, py_res, 'y')
    assert np.allclose(js_res['potential']['U_K'], py_res['potential']['U_K'], rtol=1e-10, atol=1e-3)


def test_magnetic_dispatch_routes():
    status, _, body, _ = dispatch_request('GET', '/api/health')
    assert status == 200
    assert 'magnetic_trap' in json.loads(body.decode('utf-8'))['labs']

    status, ctype, _, _ = dispatch_request('GET', '/magnetic_trap/')
    assert status == 200 and 'text/html' in ctype

    status, _, body, _ = dispatch_request('POST', '/api/magnetic/spectra', json.dumps({'material': 'graphite', 'b_grad_T_m': 380.0, 'num_points': 48}).encode('utf-8'))
    assert status == 200
    data = json.loads(body.decode('utf-8'))
    assert data['engine'] == 'python-levisim'
    assert data['telemetry']['is_levitated'] is True


def test_slezak_2018_preset_gives_the_measured_frequencies():
    """The pole-piece model with the notebook's fit returns Slezak et al.'s (59.6, 96.9, 7.01) Hz."""
    tel = compute_magnetic_spectra(SLEZAK_2018)['telemetry']
    assert tel['field_model'] == 'multipole' and tel['is_levitated'] is True
    assert (tel['fx_Hz'], tel['fy_Hz'], tel['fz_Hz']) == pytest.approx((59.6, 96.9, 7.01), rel=2e-5)
    # the numbers of the notebook's report for the same field
    assert tel['y_eq_um'] == pytest.approx(-46.6918, abs=2e-3)
    assert tel['B_eq_T'] == pytest.approx(0.3032, abs=1e-4)
    assert tel['grad_eq_T_m'] == pytest.approx(7928, rel=1e-3)
    assert tel['levitation_margin'] == pytest.approx(11.03, abs=0.01)
    assert tel['trap_depth_K'] == pytest.approx(1675, rel=2e-3)
    # the frequencies of a magneto-gravitational trap do not depend on the particle size (Hsu Eq. (7))
    bigger = compute_magnetic_spectra({**SLEZAK_2018, 'radius_um': 2.0})['telemetry']
    assert bigger['fy_Hz'] == pytest.approx(tel['fy_Hz'], rel=1e-9)


@pytest.mark.parametrize('gradient_T_m', [30.0, 300.0, 3000.0])
def test_pole_piece_trap_too_weak_to_levitate_is_described_at_the_pole_piece(gradient_T_m):
    """Below the gradient that holds the weight in the gap, the particle rests on the lower pole piece"""
    params = {**SLEZAK_2018, 'b_grad_T_m': gradient_T_m}
    spectra = compute_magnetic_spectra(params)
    tel = spectra['telemetry']
    assert tel['is_levitated'] is False and tel['trap_depth_K'] == 0.0
    # not the root that the octupole term supplies far outside the pole pieces
    assert tel['y_eq_um'] == pytest.approx(-75.0)
    assert 0.0 < tel['levitation_margin'] < 1.0
    assert max(tel['fx_Hz'], tel['fy_Hz'], tel['fz_Hz']) < 100.0
    assert np.all(np.isfinite(spectra['Sxx'])) and np.all(np.isfinite(spectra['Syy']))
    if NODE is not None:
        js = _run_js_magnetic(params)['telemetry']
        for key in ('levitation_margin', 'y_eq_um', 'fx_Hz', 'fy_Hz', 'fz_Hz'):
            assert js[key] == pytest.approx(tel[key], rel=1e-6)
        assert js['is_levitated'] is False


def _levitation_problems(settings: list) -> list:
    """What the page says about the particle at each of the settings: null, or {state, cause, advice}"""
    return node_json(f"""
    import {{ computeMagneticSpectraJS as run, levitationProblem as why, DEFAULT_MAGNETIC_PARAMS as D }} from {json.dumps(str(MAGNETIC_JS))};
    console.log(JSON.stringify(JSON.parse(process.argv[1]).map(p => why({{ ...D, ...p }}, run(p).telemetry))));
    """, json.dumps(settings))


def test_dropped_sphere_rests_on_the_pole_piece_in_the_quadrupole_model():
    """At 90 T/m the weight of graphite is balanced only 9.8 mm below the centre: the sphere rests on the pole piece at -1 mm"""
    params = {'material': 'graphite', 'b_grad_T_m': 90.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64}
    results = [compute_magnetic_spectra(params)] + ([_run_js_magnetic(params)] if NODE is not None else [])
    for res in results:
        tel = res['telemetry']
        assert tel['is_levitated'] is False and tel['trap_depth_K'] == 0
        assert tel['y_eq_um'] == pytest.approx(-1000.0, rel=1e-12, abs=0)
        assert tel['B_eq_T'] == pytest.approx(2 * 90.0 * 1e-3, rel=1e-12, abs=0)
        assert res['potential']['U_K'][0] == pytest.approx(0.0, abs=1e-3)     # energies are counted from there


@pytest.mark.skipif(NODE is None, reason='node not installed')
def test_without_weight_there_is_no_margin_and_no_gravity_escape():
    """The quadrupole still holds the sphere at its field zero; the pole-piece field is flat along z there"""
    settings = [{'material': 'graphite', 'gravity_g': 0.0, 'num_points': 64}, {**SLEZAK_2018, 'gravity_g': 0.0}]
    quadrupole, pole_pieces = _levitation_problems(settings)
    for p in settings:
        assert compute_magnetic_spectra(p)['telemetry']['levitation_margin'] is None
        assert _run_js_magnetic(p)['telemetry']['levitation_margin'] is None
    assert quadrupole is None
    assert pole_pieces['state'] == 'OPEN ALONG z' and 'GRAVITY ESCAPE' not in pole_pieces['cause']
    # the advice helps: a little gravity moves the sphere to where the field confines z
    assert _levitation_problems([{**SLEZAK_2018, 'gravity_g': 0.05}]) == [None]


@pytest.mark.skipif(NODE is None, reason='node not installed')
def test_sign_does_not_advise_a_lighter_particle():
    """Force and weight both go as the volume: only the gradient and |χ|/ρ change the margin"""
    weak = {**SLEZAK_2018, 'b_grad_T_m': 3000.0}
    margins = [_run_js_magnetic({**weak, 'radius_um': r})['telemetry']['levitation_margin'] for r in (0.1, 0.77, 5.0)]
    assert margins == pytest.approx([margins[0]] * 3, rel=1e-9, abs=0) and margins[0] < 1
    graphite = {**weak, 'material': 'graphite', 'rho_kg_m3': None}
    problem, stronger, other_material = _levitation_problems([weak, {**weak, 'b_grad_T_m': 4000.0}, graphite])
    assert problem['state'] == 'DROPPED' and 'LIGHTEN' not in problem['advice']
    assert 'GRADIENT' in problem['advice'] and '|χ|/ρ' in problem['advice']
    assert stronger is None and other_material is None


@pytest.mark.skipif(NODE is None, reason='node not installed')
@pytest.mark.parametrize('radius_um, gradient_T_m, touches', [(30.0, SLEZAK_2018['b_grad_T_m'], True), (10.0, 4000.0, True), (0.77, 4000.0, False)])
def test_sphere_that_reaches_the_pole_piece_does_not_float(radius_um, gradient_T_m, touches):
    params = {**SLEZAK_2018, 'radius_um': radius_um, 'b_grad_T_m': gradient_T_m}
    tel = compute_magnetic_spectra(params)['telemetry']
    assert tel['is_levitated'] is True                              # the forces balance ...
    assert (tel['y_eq_um'] - radius_um < -75.0) is touches          # ... but the sphere has a size
    problem = _levitation_problems([params])[0]
    assert (problem is not None) is touches
    if touches:
        assert problem['state'] == 'TOUCHES THE POLE'


@pytest.mark.skipif(not web_scene_harness.available(), reason='node and three are not installed')
def test_magnetic_sign_names_the_reason():
    states = web_scene_harness.run('magnetic_trap', """
    const { computeMagneticSpectraJS, DEFAULT_MAGNETIC_PARAMS } = await import(new URL('./magnetic_physics.js', SCENE_URL));
    const trap = { ...DEFAULT_MAGNETIC_PARAMS, ...""" + json.dumps(SLEZAK_2018) + """ };
    out.signs = [{}, { gravity_g: 0 }, { b_grad_T_m: 3000 }, { radius_um: 30 }].map((change) => {
      const params = { ...trap, ...change };
      app.syncVisuals(params, computeMagneticSpectraJS(params).telemetry);
      app._animate();
      return app.warningSign.userData.state();
    });
    """)['signs']
    assert [s['active'] for s in states] == [False, True, True, True]
    assert [s['subtitle'].split(' ')[0] for s in states[1:]] == ['NO', 'GRAVITY', 'SPHERE']
    assert states[0]['subtitle'].startswith('Levitated')


def test_hsu_2016_preset_matches_the_published_trap():
    """Published coefficients give (104, 130, 9.6) Hz and y_eq = -19 μm within their two-figure rounding."""
    res = compute_magnetic_spectra(HSU_2016)
    tel = res['telemetry']
    assert (tel['fx_Hz'], tel['fy_Hz'], tel['fz_Hz']) == pytest.approx((104.0, 130.0, 9.6), rel=0.025)
    assert tel['y_eq_um'] == pytest.approx(-19.0, abs=0.2)
    assert tel['B_eq_T'] == pytest.approx(0.2, abs=0.02)
    assert tel['mass_kg'] == pytest.approx(28e-15, rel=0.01, abs=0)   # the paper's 28 pg


def test_narrow_lines_are_sampled_at_their_peak():
    """In ultra-high vacuum the three lines are far narrower than the uniform grid, yet reach full height."""
    res = compute_magnetic_spectra({**SLEZAK_2018, 'pressure_mbar': 2.7e-10, 'num_points': 300})
    f = np.array(res['f_Hz'])
    for key, f0 in (('Sxx', res['telemetry']['fx_Hz']), ('Syy', res['telemetry']['fy_Hz']), ('Szz', res['telemetry']['fz_Hz'])):
        S = np.array(res[key])
        assert abs(f[np.argmax(S)] - f0) < 0.02          # the maximum sits on the line (display width 0.05 Hz)
        assert S.max() / np.median(S) > 1e4


@pytest.mark.parametrize('params', [SLEZAK_2018, {**SLEZAK_2018, 'pressure_mbar': 2.7e-10}, HSU_2016, {'material': 'graphite', 'num_points': 64}])
def test_area_of_every_line_is_the_thermal_variance(params):
    """However narrow the line and however low the pressure, ∫ S df = kB T / (m Ω²), also under the drawn points"""
    for res in [compute_magnetic_spectra(params)] + ([_run_js_magnetic(params)] if NODE is not None else []):
        tel = res['telemetry']
        for axis in 'xyz':
            variance = kB * params.get('temperature_K', 300.0) / (tel['mass_kg'] * (2 * np.pi * tel[f'f{axis}_Hz']) ** 2)
            assert trapezoid(res[f'S{axis}{axis}'], res['f_Hz']) == pytest.approx(variance, rel=0.02, abs=0), axis


def test_spectra_are_averages_over_the_resolution_bandwidth():
    """Against quadrature of the thermal spectrum over f ± 0.025 Hz, on the line, on its flanks and in both wings"""
    res = compute_magnetic_spectra(SLEZAK_2018)
    tel, f = res['telemetry'], np.array(res['f_Hz'])
    Γ = 2 * np.pi * tel['gamma_gas_Hz']
    for axis in 'xyz':
        ω0 = 2 * np.pi * tel[f'f{axis}_Hz']
        S = lambda f: 4 * kB * 295.0 * Γ / tel['mass_kg'] / ((ω0**2 - (2 * np.pi * f)**2)**2 + (2 * np.pi * f * Γ)**2)
        for distance in (-5.0, -0.1, -0.03, 0.0, 0.0125, 0.05, 0.5, 40.0):
            i = np.argmin(np.abs(f - (tel[f'f{axis}_Hz'] + distance)))
            average = quad(S, f[i] - 0.025, f[i] + 0.025, points=[np.clip(tel[f'f{axis}_Hz'], f[i] - 0.025, f[i] + 0.025)], epsabs=0, epsrel=1e-11)[0] / 0.05
            assert res[f'S{axis}{axis}'][i] == pytest.approx(average, rel=1e-9, abs=0), (axis, distance)


def test_material_menu_shows_the_susceptibilities_of_the_library():
    """Both values of graphite, with the one that holds the weight (x and y) first"""
    from levisim.physics.materials import BISMUTH, FUSED_SILICA, PYROLYTIC_GRAPHITE

    html = (STATIC_DIR / 'magnetic_trap' / 'index.html').read_text(encoding='utf-8').translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻', '0123456789-'))
    menu = {name: [float(x.replace('×10', 'e')) for x in re.findall(r'-[\d.]+×10-\d', text)]
            for name, text in re.findall(r'<option value="(graphite|bismuth|diamond|silica)"[^>]*>(.*?)</option>', html)}
    assert menu['graphite'] == list(np.diag(PYROLYTIC_GRAPHITE.χ_m)[1:])
    assert menu['bismuth'] == [BISMUTH.χ_m]
    assert menu['silica'] == pytest.approx([FUSED_SILICA.χ_m], rel=5e-3, abs=0)
    assert menu['diamond'] == [-2.2e-5]


def test_magnetic_lab_presets_cite_their_papers():
    app = (STATIC_DIR / 'magnetic_trap' / 'app.js').read_text(encoding='utf-8')
    assert "ref: 'Slezak 2018'" in app and "ref: 'Hsu 2016'" in app
    assert 'multipoleField(-0.79363, 0.007238, 0.22319, 75.0)' in app
    assert 'multipoleField(-1.3, 0.018, 0.72, 75.0)' in app
    assert 'doi:10.1088/1367-2630/aacac1' in app and 'doi:10.1038/srep30125' in app
    assert "params: { ...PRESETS.slezak_thermal.params }" in app   # the lab opens on the paper's trap


def test_magnetic_matches_core_eddy_gas_materials_b0_and_6ray_depth():
    """JS and server.py agree with core EddyCurrentDamping, Gas, materials.py, B0 shift, 6-ray depth, and unclamped Sth."""
    if NODE is None:
        pytest.skip('node not installed')
    from levisim.core.constants import m_air
    from levisim.core.units import Hz, mbar, mm, μm
    from levisim.physics.fields.elements import Gravity
    from levisim.physics.fields.magnetic import EddyCurrentDamping, MagneticTrap
    from levisim.physics.fields.magnetic_sources import LocalFieldExpansion
    from levisim.physics.gas import Gas
    from levisim.physics.materials import BISMUTH, PYROLYTIC_GRAPHITE
    from levisim.physics.particle import Sphere
    from levisim.physics.trap import Trap

    # 1. Bismuth quadrupole: exact EddyCurrentDamping (1/(10*rho)), Gas.vth at 77 K, BISMUTH constants, 6-ray depth
    params = {'material': 'bismuth', 'b_grad_T_m': 800.0, 'gap_mm': 1.0, 'radius_um': 5.0,
              'pressure_mbar': 1e-4, 'temperature_K': 77.0, 'num_points': 64}
    py_res = compute_magnetic_spectra(params)
    js_res = _run_js_magnetic(params)

    src = LocalFieldExpansion(B0=(0.0, 0.0, 0.0), gradient=np.diag([800.0, -1600.0, 800.0]))
    p = Sphere(r=5.0 * μm, material=BISMUTH)
    eddy_core = EddyCurrentDamping(src, position=(0.0, 0.0, 0.0)).damping_rates(p)
    assert py_res['telemetry']['gamma_eddy_y_Hz'] == pytest.approx(float(eddy_core[1] / Hz), rel=1e-9, abs=0)
    assert js_res['telemetry']['gamma_eddy_y_Hz'] == pytest.approx(float(eddy_core[1] / Hz), rel=1e-9, abs=0)

    vth_77 = Gas(P=1e-4 * mbar, T=77.0).vth
    gamma_gas_core = (1.0 + np.pi / 8.0) * (1.0 / (BISMUTH.ρ * 5.0 * μm)) * ((m_air * vth_77 * (1e-4 * mbar)) / (kB * 77.0)) / Hz
    assert py_res['telemetry']['gamma_gas_Hz'] == pytest.approx(gamma_gas_core, rel=1e-9, abs=0)
    assert js_res['telemetry']['gamma_gas_Hz'] == pytest.approx(gamma_gas_core, rel=1e-9, abs=0)

    # 6-ray depth matches core magnetic_trap_report (horizontal kx limits escape, not vertical ky)
    trap_core = Trap(fields=[MagneticTrap(src, shape_correction=True), Gravity(g=9.80665, direction=(0, -1, 0))], bead=p)
    rep_core = trap_core.magnetic_trap_report(scan_range=1.0 * mm, trap_depth_method='rays')
    assert py_res['telemetry']['trap_depth_K'] == pytest.approx(rep_core['trap_depth'] / kB, rel=1e-9)
    assert js_res['telemetry']['trap_depth_K'] == pytest.approx(rep_core['trap_depth'] / kB, rel=1e-6)

    # 2. Quadrupole with B0_T=0.5, g=0 shifts equilibrium to z_eq = -B0/b' where B_eq = 0
    b0_params = {'material': 'graphite', 'b_grad_T_m': 100.0, 'B0_T': 0.5, 'gravity_g': 0.0, 'num_points': 64}
    py_b0 = compute_magnetic_spectra(b0_params)
    js_b0 = _run_js_magnetic(b0_params)
    assert py_b0['telemetry']['B_eq_T'] == pytest.approx(0.0, abs=1e-12)
    assert js_b0['telemetry']['B_eq_T'] == pytest.approx(0.0, abs=1e-12)
    assert py_b0['telemetry']['mass_kg'] == pytest.approx(float(PYROLYTIC_GRAPHITE.ρ * (4.0 / 3.0) * np.pi * (5.0 * μm) ** 3), rel=1e-9, abs=0)

    # 3. In high vacuum the wings of a line fall with the pressure (the thermal force is not clamped), its top does not
    high, low = (compute_magnetic_spectra({**SLEZAK_2018, 'pressure_mbar': P, 'num_points': 64}) for P in (1e-6, 1e-7))
    wing = np.abs(np.array(high['f_Hz']) - high['telemetry']['fy_Hz']) > 1.0
    S_high, S_low = np.array(high['Syy']), np.array(low['Syy'])
    np.testing.assert_allclose(S_high[wing] / S_low[wing], 10.0, rtol=1e-6)
    assert S_high.max() == pytest.approx(S_low.max(), rel=5e-3, abs=0)


def test_server_magnetic_damping_comes_from_the_library(monkeypatch):
    """The server takes the gas damping and the force noise from Trap (and EddyCurrentDamping) rather
    than from a copy of their formulas, so that JS-vs-server parity tests the library."""
    from levisim.physics.trap import Trap

    params = {'material': 'silica', 'b_grad_T_m': 1450.0, 'gap_mm': 0.6, 'radius_um': 3.0, 'num_points': 64}
    base = compute_magnetic_spectra(params)
    monkeypatch.setattr(Trap, 'Γth', property(lambda self: 2.0 * base['telemetry']['gamma_gas_Hz'] * 2 * np.pi))
    monkeypatch.setattr(Trap, 'Sth', property(lambda self: 0.0))
    res = compute_magnetic_spectra(params)
    assert res['telemetry']['gamma_gas_Hz'] == pytest.approx(2.0 * base['telemetry']['gamma_gas_Hz'], rel=1e-12, abs=0)
    assert max(res['Szz']) == 0.0   # no force noise left


def test_magnetic_strong_a3_3d_saddle_and_anisotropic_graphite():
    """Multipole trap depth finds off-axis 3D saddles (A-16) and graphite uses tensor χ_m (A-31)."""
    if NODE is None:
        pytest.skip('node not installed')

    # A-31: Pyrolytic graphite quadrupole reflects anisotropic χ_m = diag(-8.5e-5, -8.5e-5, -4.5e-4)
    pg_params = {'material': 'graphite', 'b_grad_T_m': 380.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64}
    py_pg = compute_magnetic_spectra(pg_params)
    js_pg = _run_js_magnetic(pg_params)
    assert py_pg['telemetry']['fz_Hz'] / py_pg['telemetry']['fx_Hz'] == pytest.approx(np.sqrt(450.0 / 85.0), rel=1e-3)
    assert js_pg['telemetry']['fz_Hz'] == pytest.approx(py_pg['telemetry']['fz_Hz'], rel=1e-12)

    # A-16: Strong-a3 multipole finds the ~3e7 K off-axis saddle (not the >2e8 K 6-ray overestimate)
    a3_params = {
        'material': 'graphite', 'field_model': 'multipole', 'b_grad_T_m': 10_000.0,
        'gap_mm': 0.075, 'a3_over_a2': -0.5, 'a4_over_a2': -0.3, 'radius_um': 5.0, 'num_points': 64,
    }
    py_a3 = compute_magnetic_spectra(a3_params)
    js_a3 = _run_js_magnetic(a3_params)
    assert py_a3['telemetry']['is_levitated'] is True and js_a3['telemetry']['is_levitated'] is True
    assert py_a3['telemetry']['trap_depth_K'] < 5e7
    assert js_a3['telemetry']['trap_depth_K'] == pytest.approx(py_a3['telemetry']['trap_depth_K'], rel=5e-2)


@pytest.mark.skipif(NODE is None, reason='node not installed')
def test_js_magnetic_follows_the_core_in_every_control():
    """One change at a time from a generic quadrupole trap, and a pole-piece trap with strong higher multipoles"""
    trap = dict(material='bismuth', b_grad_T_m=500, gap_mm=0.8, radius_um=60, gravity_g=0.8, pressure_mbar=3e-4, temperature_K=280, num_points=40)
    changes = [dict(eddy_damping=False), dict(shape_correction=False), dict(rho_kg_m3=7000), dict(material='graphite'), dict(b_grad_T_m=700),
               dict(gap_mm=1.1), dict(radius_um=40), dict(gravity_g=1.3), dict(pressure_mbar=3e-2), dict(temperature_K=150),
               dict(field_model='multipole', b_grad_T_m=11_000, gap_mm=0.075, a3_over_a2=-0.5, a4_over_a2=-0.3, radius_um=4)]
    assert_engines_agree_in_every_control(MAGNETIC_JS, 'computeMagneticSpectraJS', compute_magnetic_spectra, trap, changes, rtol=1e-8)


def test_magnetic_quadrupole_gradient_read_out():
    """|B| of the quadrupole grows by 2b' per metre along y, the direction of the sag"""
    params = {'material': 'graphite', 'b_grad_T_m': 310.0, 'num_points': 64}
    for res in [compute_magnetic_spectra(params)] + ([_run_js_magnetic(params)] if NODE is not None else []):
        assert res['telemetry']['grad_eq_T_m'] == pytest.approx(620.0, rel=1e-12, abs=0)
