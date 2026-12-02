"""Cross-verification tests for the Quadrupole Paul Trap web lab and Python PaulTrap API."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from levisim.web.server import STATIC_DIR, compute_paul_spectra, dispatch_request

NODE = shutil.which('node')
PAUL_JS = STATIC_DIR / 'paul_trap' / 'paul_physics.js'


def _run_js_paul(params: dict) -> dict:
    script = f"""
    import {{ computePaulSpectraJS }} from {json.dumps(str(PAUL_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computePaulSpectraJS(params)));
    """
    res = subprocess.run(
        ['node', '--input-type=module', '-e', script, json.dumps(params)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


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
