"""Cross-verification tests for the Diamagnetic Magnetic Trap web lab and Python MagneticTrap API."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from levisim.web.server import STATIC_DIR, compute_magnetic_spectra, dispatch_request

NODE = shutil.which('node')
MAGNETIC_JS = STATIC_DIR / 'magnetic_trap' / 'magnetic_physics.js'


def _run_js_magnetic(params: dict) -> dict:
    script = f"""
    import {{ computeMagneticSpectraJS }} from {json.dumps(str(MAGNETIC_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computeMagneticSpectraJS(params)));
    """
    res = subprocess.run(
        ['node', '--input-type=module', '-e', script, json.dumps(params)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


@pytest.mark.parametrize(
    'params',
    [
        {'material': 'graphite', 'b_grad_T_m': 380.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64},
        {'material': 'silica', 'b_grad_T_m': 1450.0, 'gap_mm': 0.6, 'radius_um': 3.0, 'num_points': 64},
        {'material': 'bismuth', 'b_grad_T_m': 800.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64},
        {'material': 'graphite', 'b_grad_T_m': 90.0, 'gap_mm': 1.0, 'radius_um': 5.0, 'num_points': 64},
    ],
)
def test_js_magnetic_matches_python_magnetic_trap(params):
    """JS magnetic_physics.js matches Python MagneticTrap stiffness, frequencies, y_eq, depth, and PSDs."""
    if NODE is None:
        pytest.skip('node not installed')
    py_res = compute_magnetic_spectra(params)
    js_res = _run_js_magnetic(params)

    assert js_res['telemetry']['is_levitated'] == py_res['telemetry']['is_levitated']
    # rtol=1e-7 accommodates the ~5.5e-10..1.1e-9 CODATA 2018 vs 2022 μ0 shift across scipy 1.13–1.17
    assert js_res['telemetry']['fx_Hz'] == pytest.approx(py_res['telemetry']['fx_Hz'], rel=1e-7)
    assert js_res['telemetry']['fy_Hz'] == pytest.approx(py_res['telemetry']['fy_Hz'], rel=1e-7)
    assert js_res['telemetry']['y_eq_um'] == pytest.approx(py_res['telemetry']['y_eq_um'], rel=1e-7)
    assert js_res['telemetry']['trap_depth_K'] == pytest.approx(py_res['telemetry']['trap_depth_K'], rel=1e-7, abs=1e-12)
    assert js_res['telemetry']['chi_eff'] == pytest.approx(py_res['telemetry']['chi_eff'], rel=1e-12)
    assert np.allclose(js_res['Sxx'], py_res['Sxx'], rtol=1e-7, atol=1e-30)
    assert np.allclose(js_res['Syy'], py_res['Syy'], rtol=1e-7, atol=1e-30)
    assert np.allclose(js_res['potential']['U_K'], py_res['potential']['U_K'], rtol=1e-7, atol=1e-3)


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
