"""Cross-verification tests for the Quadrupole Paul Trap web lab and Python PaulTrap API."""

import json

import numpy as np
import pytest
from conftest import NODE, node_json

from levisim.web.server import STATIC_DIR, compute_paul_spectra, dispatch_request

PAUL_JS = STATIC_DIR / 'paul_trap' / 'paul_physics.js'


def _run_js_paul(params: dict) -> dict:
    script = f"""
    import {{ computePaulSpectraJS }} from {json.dumps(str(PAUL_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computePaulSpectraJS(params)));
    """
    return node_json(script, json.dumps(params))


@pytest.mark.parametrize(
    'params',
    [
        {'trap_type': 'linear', 'V_rf': 350.0, 'f_rf_kHz': 15.0, 'U_dc': 12.0, 'charge_e': 400, 'num_points': 64},
        {'trap_type': 'linear', 'V_rf': 920.0, 'f_rf_kHz': 15.0, 'U_dc': 5.0, 'charge_e': 400, 'num_points': 64},
        {'trap_type': 'ring', 'V_rf': 220.0, 'f_rf_kHz': 18.0, 'U_dc': 0.0, 'charge_e': 400, 'num_points': 64},
        {'trap_type': 'linear', 'V_rf': 400.0, 'f_rf_kHz': 15.0, 'U_dc': 12.0, 'E_stray_V_m': 150.0, 'num_points': 64},
    ],
)
def test_js_paul_matches_python_paul_trap(params):
    """JS paul_physics.js matches Python PaulTrap Mathieu (a, q), Floquet stability, frequencies, and PSDs."""
    if NODE is None:
        pytest.skip('node not installed')
    py_res = compute_paul_spectra(params)
    js_res = _run_js_paul(params)

    assert js_res['telemetry']['is_stable'] == py_res['telemetry']['is_stable']
    assert js_res['telemetry']['stable_axes'] == py_res['telemetry']['stable_axes']
    assert np.allclose(js_res['telemetry']['a'], py_res['telemetry']['a'], rtol=1e-9, atol=1e-12)
    assert np.allclose(js_res['telemetry']['q'], py_res['telemetry']['q'], rtol=1e-9, atol=1e-12)
    assert js_res['telemetry']['fx_kHz'] == pytest.approx(py_res['telemetry']['fx_kHz'], rel=1e-6)
    assert js_res['telemetry']['fy_kHz'] == pytest.approx(py_res['telemetry']['fy_kHz'], rel=1e-6)
    assert js_res['telemetry']['fz_kHz'] == pytest.approx(py_res['telemetry']['fz_kHz'], rel=1e-6)
    assert js_res['telemetry']['max_growth_rate'] == pytest.approx(py_res['telemetry']['max_growth_rate'], rel=1e-5, abs=1e-6)
    assert np.allclose(js_res['Sxx'], py_res['Sxx'], rtol=1e-3, atol=1e-30)
    assert np.allclose(js_res['Syy'], py_res['Syy'], rtol=1e-3, atol=1e-30)
    assert np.allclose(js_res['Szz'], py_res['Szz'], rtol=1e-3, atol=1e-30)


def test_paul_dispatch_routes():
    status, _, body, _ = dispatch_request('GET', '/api/health')
    assert status == 200
    assert 'paul_trap' in json.loads(body.decode('utf-8'))['labs']

    status, ctype, _, _ = dispatch_request('GET', '/paul_trap/')
    assert status == 200 and 'text/html' in ctype

    status, _, body, _ = dispatch_request('POST', '/api/paul/spectra', json.dumps({'V_rf': 120.0, 'f_rf_kHz': 20.0, 'U_dc': 4.0, 'num_points': 48}).encode('utf-8'))
    assert status == 200
    data = json.loads(body.decode('utf-8'))
    assert data['engine'] == 'python-levisim'
    assert data['telemetry']['is_stable'] is True


def test_paul_spectra_keep_every_secular_line_in_the_window_and_resolved():
    """A weak trap's slow secular line stays inside the frequency window and is sampled at its peak."""
    res = compute_paul_spectra({'trap_type': 'linear', 'V_rf': 20.0, 'f_rf_kHz': 60.0, 'U_dc': 0.2, 'charge_e': 50,
                                'pressure_mbar': 1e-7, 'num_points': 200})
    f = np.array(res['f_kHz'])
    tel = res['telemetry']
    for key, f0 in (('Sxx', tel['fx_kHz']), ('Syy', tel['fy_kHz']), ('Szz', tel['fz_kHz'])):
        if not f0 > 0:
            continue
        assert f[0] < f0 < f[-1]
        low = f < 0.5 * tel['f_rf_kHz']
        peak = f[low][np.argmax(np.array(res[key])[low])]
        assert abs(peak - f0) < 1e-3 * f0
    assert np.all(np.diff(f) >= 0) and len(f) > 200


def test_paul_micromotion_sidebands_exact_weight_and_width():
    """Intrinsic micromotion sidebands at Ω_rf ± Ω_j match exact asymmetric Hill Floquet weights."""
    if NODE is None:
        pytest.skip('node not installed')
    params = {'trap_type': 'linear', 'V_rf': 120.0, 'f_rf_kHz': 20.0, 'U_dc': 4.0,
              'charge_e': 400, 'pressure_mbar': 1e-2, 'num_points': 320}
    py_res = compute_paul_spectra(params)
    js_res = _run_js_paul(params)

    def _hill_weights(a_val, q_val, beta_val):
        def _branch(sign):
            r_cf = 0.0
            for k_idx in range(8, 0, -1):
                r_cf = q_val / ((beta_val + 2.0 * sign * k_idx) ** 2 - a_val - q_val * r_cf)
            return r_cf * r_cf
        return _branch(-1), _branch(+1)

    for res in (py_res, js_res):
        f = np.asarray(res['f_kHz'])
        Sxx = np.asarray(res['Sxx'])
        fx = res['telemetry']['fx_kHz']
        frf = res['telemetry']['f_rf_kHz']
        ax = res['telemetry']['a'][0]
        qx = res['telemetry']['q'][0]
        bx = res['telemetry']['beta'][0]
        floor = 1e-26
        peak_sec = Sxx[int(np.argmin(np.abs(f - fx)))] - floor
        peak_minus = Sxx[int(np.argmin(np.abs(f - (frf - fx))))] - floor
        peak_plus = Sxx[int(np.argmin(np.abs(f - (frf + fx))))] - floor
        w_minus, w_plus = _hill_weights(ax, qx, bx)
        assert w_minus > (0.25 * qx) ** 2 > w_plus
        assert peak_minus / peak_sec == pytest.approx(w_minus, rel=2e-2)
        assert peak_plus / peak_sec == pytest.approx(w_plus, rel=2e-2)


def test_paul_gas_damping_uses_exact_vth_and_uhv_noise_unclamped():
    """Paul trap uses exact Gas.vth (T^{-1/2} scaling) and decouples 1 Hz display clamp from thermal force PSD."""
    if NODE is None:
        pytest.skip('node not installed')
    from levisim.core.constants import kB, m_air
    from levisim.core.units import Hz, mbar, nm
    from levisim.physics.gas import Gas

    for T in (300.0, 77.0):
        params = {'pressure_mbar': 1e-4, 'temperature_K': T, 'radius_nm': 75.0, 'density_kg_m3': 2200.0, 'num_points': 64}
        py_res = compute_paul_spectra(params)
        js_res = _run_js_paul(params)
        vth_core = Gas(P=1e-4 * mbar, T=T).vth
        expected_gamma_Hz = (1.0 + np.pi / 8.0) * (1.0 / (2200.0 * 75.0 * nm)) * ((m_air * vth_core * (1e-4 * mbar)) / (kB * T)) / Hz
        assert py_res['telemetry']['gamma_gas_Hz'] == pytest.approx(expected_gamma_Hz, rel=1e-9)
        assert js_res['telemetry']['gamma_gas_Hz'] == pytest.approx(expected_gamma_Hz, rel=1e-9)

    # At 1e-9 mbar, true thermal force noise is far below 38 nV/rtHz electrode noise; must NOT be swamped by 1 Hz clamp
    uhv_0v = compute_paul_spectra({'pressure_mbar': 1e-9, 'voltage_noise_nV_rtHz': 0.0, 'num_points': 120})
    uhv_38v = compute_paul_spectra({'pressure_mbar': 1e-9, 'voltage_noise_nV_rtHz': 38.0, 'num_points': 120})
    # Off-resonance peak height should be noticeably raised by 38 nV/rtHz electrode noise
    assert max(uhv_38v['Sxx']) > 1.5 * max(uhv_0v['Sxx'])


def test_js_mathieu_boundaries_second_region_and_dc_branch():
    """JS Mathieu functions give exact b1(0)=1, reject 2nd-region (1.5, 0.5), and handle pure DC q=0."""
    if NODE is None:
        pytest.skip('node not installed')
    script = f"""
    import {{
      mathieuFirstRegionStable,
      mathieuCharacteristicExponent,
      mathieuStabilityBoundaries,
    }} from {json.dumps(str(PAUL_JS))};
    const b = mathieuStabilityBoundaries(90);
    console.log(JSON.stringify({{
      a0_0: b.a0[0],
      b1_0: b.b1[0],
      second_region: mathieuFirstRegionStable(1.5, 0.5),
      dc_stable_2: mathieuFirstRegionStable(2.0, 0.0),
      dc_stable_neg: mathieuFirstRegionStable(-0.1, 0.0),
      dc_beta_625: mathieuCharacteristicExponent(6.25, 0.0),
    }}));
    """
    out = node_json(script)
    assert out['a0_0'] == pytest.approx(0.0, abs=1e-12)
    assert out['b1_0'] == pytest.approx(1.0, abs=1e-12)
    assert out['second_region'] is False
    assert out['dc_stable_2'] is True
    assert out['dc_stable_neg'] is False
    assert out['dc_beta_625'] == pytest.approx(2.5, rel=1e-12)


def test_server_paul_spectra_come_from_the_library(monkeypatch):
    """The server takes stability, secular frequencies, gas damping and force noise from PaulTrap and
    Trap rather than from a copy of their formulas, so that JS-vs-server parity tests the library."""
    from levisim.physics.fields.electric import PaulTrap
    from levisim.physics.trap import Trap

    base = compute_paul_spectra({'num_points': 64})
    assert base['telemetry']['is_stable']
    monkeypatch.setattr(PaulTrap, 'stable_axes', lambda self, particle, extra_stiffness=None: (False, True, True))
    monkeypatch.setattr(Trap, 'Γth', property(lambda self: 123.0))
    monkeypatch.setattr(PaulTrap, 'noise', lambda self, particle: np.zeros((3, 3)))
    res = compute_paul_spectra({'num_points': 64})
    assert res['telemetry']['stable_axes'] == [False, True, True] and not res['telemetry']['is_stable']
    assert res['telemetry']['gamma_gas_Hz'] == pytest.approx(123.0 / (2 * np.pi), rel=1e-12)


def test_js_mathieu_stability_and_beta_in_every_region_match_python():
    """#168: JS stability (|Δ| ≤ 2), region index and unfolded β equal electric.py's, first region to deep hybrid"""
    if NODE is None:
        pytest.skip('node not installed')
    from levisim.physics.fields.electric import (
        mathieu_characteristic_exponent,
        mathieu_first_region_stable,
        mathieu_stability_band,
        mathieu_stable,
    )
    points = [(0.0, 0.3), (0.1, -0.6), (2.016, 0.3), (1.521, 0.3), (1.5, 0.5), (6.25, 0.1), (9.5, -2.0),
              (1.0, 0.5), (-0.2, 0.3), (1e4, 0.3), (2.5e5, 0.1), (6.25, 0.0)]
    script = f"""
    import {{
      mathieuStable, mathieuStabilityBand, mathieuCharacteristicExponent, mathieuFirstRegionStable,
    }} from {json.dumps(str(PAUL_JS))};
    const points = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(points.map(([a, q]) => [
      mathieuStable(a, q), mathieuStabilityBand(a, q), mathieuCharacteristicExponent(a, q), mathieuFirstRegionStable(a, q),
    ])));
    """
    for (a, q), (stable, band, β, first) in zip(points, node_json(script, json.dumps(points))):
        assert stable == mathieu_stable(a, q)
        assert band == mathieu_stability_band(a, q)
        assert first == mathieu_first_region_stable(a, q)
        β_py = mathieu_characteristic_exponent(a, q)
        if stable:
            assert β == pytest.approx(β_py, rel=1e-6)
        else:
            assert β is None and np.isnan(β_py)


def test_paul_static_susceptibility_and_asymmetric_sidebands_near_boundary():
    """At large q (~0.85), stray-field shift uses exact Hill χ(0) (not m ω_sec²) and sidebands are asymmetric."""
    if NODE is None:
        pytest.skip('node not installed')
    params = {
        'trap_type': 'linear', 'V_rf': 510.0, 'f_rf_kHz': 20.0, 'U_dc': 4.0,
        'charge_e': 400, 'E_stray_V_m': 100.0, 'num_points': 120,
    }
    py_res = compute_paul_spectra(params)
    js_res = _run_js_paul(params)
    assert py_res['telemetry']['is_stable'] is True
    assert py_res['telemetry']['q'][0] > 0.80
    assert js_res['telemetry']['x_eq_stray_um'] == pytest.approx(py_res['telemetry']['x_eq_stray_um'], rel=1e-9)
    assert js_res['telemetry']['x_micromotion_um'] == pytest.approx(py_res['telemetry']['x_micromotion_um'], rel=1e-9)

    # Exact static susceptibility χ(0) gives > 1.4x larger shift than naive m ω_sec² near q = 0.85
    m_kg = py_res['telemetry']['mass_fg'] * 1e-18
    kx_sec = m_kg * (2.0 * np.pi * py_res['telemetry']['fx_kHz'] * 1e3) ** 2
    naive_um = (400 * 1.602176634e-19 * 100.0 / kx_sec) * 1e6
    assert py_res['telemetry']['x_eq_stray_um'] > 1.4 * naive_um
