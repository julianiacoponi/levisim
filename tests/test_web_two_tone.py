"""Cross-verification tests for the Two-Tone Entanglement web lab and Python two_tone API."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from levisim.web.server import STATIC_DIR, compute_two_tone_state, dispatch_request

NODE = shutil.which('node')
TWO_TONE_JS = STATIC_DIR / 'two_tone_entanglement' / 'two_tone_physics.js'


def _run_js_two_tone(params: dict) -> dict:
    script = f"""
    import {{ computeTwoToneStateJS }} from {json.dumps(str(TWO_TONE_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computeTwoToneStateJS(params)));
    """
    res = subprocess.run(
        ['node', '--input-type=module', '-e', script, json.dumps(params)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


@pytest.mark.parametrize(
    'params',
    [
        {'ratio': 0.45, 'gamma_scale': 0.35, 'balanced': True, 'beat_visibility': 0.0, 'num_sweep': 16},
        {'ratio': 0.35, 'gamma_scale': 1.0, 'balanced': False, 'beat_visibility': 0.0, 'num_sweep': 16},
        {'ratio': 0.45, 'gamma_scale': 0.35, 'balanced': True, 'beat_visibility': 0.3, 'num_sweep': 16},
        {'ratio': 1.04, 'gamma_scale': 0.35, 'balanced': True, 'beat_visibility': 0.0, 'num_sweep': 16},
    ],
)
def test_js_two_tone_matches_python_rwa_lyapunov(params):
    """JS two_tone_physics.js matches Python two_tone_rwa_steady_state for E_N, ν̃_-, phonons, and C."""
    if NODE is None:
        pytest.skip('node not installed')
    py_res = compute_two_tone_state(params)
    js_res = _run_js_two_tone(params)

    assert js_res['telemetry']['stable'] == py_res['telemetry']['stable']
    assert js_res['telemetry']['is_entangled'] == py_res['telemetry']['is_entangled']
    assert js_res['telemetry']['cooperativity'] == pytest.approx(py_res['telemetry']['cooperativity'], rel=1e-6)
    assert js_res['telemetry']['E_N'] == pytest.approx(py_res['telemetry']['E_N'], rel=1e-4, abs=1e-5)
    if py_res['telemetry']['stable']:
        assert js_res['telemetry']['nu_tilde'] == pytest.approx(py_res['telemetry']['nu_tilde'], rel=1e-4, abs=1e-5)
        assert js_res['telemetry']['nx'] == pytest.approx(py_res['telemetry']['nx'], rel=1e-4, abs=1e-4)
        assert js_res['telemetry']['ny'] == pytest.approx(py_res['telemetry']['ny'], rel=1e-4, abs=1e-4)
    assert np.allclose(js_res['sweep']['E_N_rwa'], py_res['sweep']['E_N_rwa'], rtol=1e-3, atol=1e-4)
    assert np.allclose(js_res['sweep']['E_N_analytic'], py_res['sweep']['E_N_analytic'], rtol=1e-5, atol=1e-5)


def test_two_tone_dispatch_routes():
    status, _, body, _ = dispatch_request('GET', '/api/health')
    assert status == 200
    assert 'two_tone_entanglement' in json.loads(body.decode('utf-8'))['labs']

    status, ctype, _, _ = dispatch_request('GET', '/two_tone_entanglement/')
    assert status == 200 and 'text/html' in ctype

    status, _, body, _ = dispatch_request('POST', '/api/two_tone/state', json.dumps({'ratio': 0.45, 'gamma_scale': 0.35, 'num_sweep': 12}).encode('utf-8'))
    assert status == 200
    data = json.loads(body.decode('utf-8'))
    assert data['engine'] == 'python-levisim'
    assert data['telemetry']['is_entangled'] is True


def test_two_tone_ui_discloses_rwa_steady_state():
    """Two-tone lab UI discloses RWA steady state vs Python Floquet solver for counter-rotating terms."""
    html = (STATIC_DIR / 'two_tone_entanglement' / 'index.html').read_text(encoding='utf-8')
    assert 'RWA steady state (see Python Floquet solver for counter-rotating corrections)' in html
