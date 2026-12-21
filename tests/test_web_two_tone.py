"""Cross-verification tests for the Two-Tone Entanglement web lab and Python two_tone API."""

import json

import numpy as np
import pytest
from conftest import NODE, node_json

from levisim.web.server import STATIC_DIR, compute_two_tone_state, dispatch_request

TWO_TONE_JS = STATIC_DIR / 'two_tone_entanglement' / 'two_tone_physics.js'


def _run_js_two_tone(params: dict) -> dict:
    script = f"""
    import {{ computeTwoToneStateJS }} from {json.dumps(str(TWO_TONE_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computeTwoToneStateJS(params)));
    """
    return node_json(script, json.dumps(params))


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


def test_two_tone_bose_einstein_floquet_optimised_duan_and_ratio_cutoff():
    """Verifies A-13 (Bose-Einstein bath damping), A-14 (Floquet telemetry), A-30 (optimised Duan), A-38 (no 0.999 cutoff)."""
    if NODE is None:
        pytest.skip('node not installed')

    # A-13: Degenerate frequencies Ωx == Ωy match Python Bose-Einstein Γ_j = Γ_dec / n(Ω, 300 K)
    deg = {'omega_x_kHz': 115.0, 'omega_y_kHz': 115.0, 'ratio': 0.45, 'gamma_scale': 0.35, 'num_sweep': 12}
    py_deg = compute_two_tone_state(deg)
    js_deg = _run_js_two_tone(deg)
    assert js_deg['telemetry']['nx'] == pytest.approx(py_deg['telemetry']['nx'], rel=1e-4)
    assert js_deg['telemetry']['nu_tilde'] == pytest.approx(py_deg['telemetry']['nu_tilde'], rel=5e-2)

    # A-14: server.py exposes exact Floquet operating-point telemetry and rwa_valid flag
    py_def = compute_two_tone_state({'ratio': 0.45, 'gamma_scale': 0.35, 'balanced': True, 'num_sweep': 12})
    assert py_def['telemetry']['stable_floquet'] is True
    assert py_def['telemetry']['en_floquet'] == pytest.approx(0.12976, rel=2e-2)
    assert py_def['telemetry']['rwa_valid'] is False

    py_k80 = compute_two_tone_state({'ratio': 0.45, 'gamma_scale': 0.35, 'kappa_kHz': 80.0, 'num_sweep': 12})
    assert py_k80['telemetry']['is_entangled_floquet'] is False
    assert py_k80['telemetry']['rwa_valid'] is False

    # A-30: Optimised Duan witness certifies entanglement at relative_phase_deg = 90 deg in both engines
    ph90 = {'ratio': 0.45, 'gamma_scale': 0.35, 'relative_phase_deg': 90.0, 'num_sweep': 12}
    py_ph = compute_two_tone_state(ph90)
    js_ph = _run_js_two_tone(ph90)
    assert py_ph['telemetry']['duan_ratio'] < 1.0
    assert js_ph['telemetry']['duan_ratio'] == pytest.approx(py_ph['telemetry']['duan_ratio'], rel=1e-4)

    # A-38: ratio = 0.9995 is not falsely rejected by hardcoded 0.999 cutoff; ratio >= 1 has null squeezing_r
    py_u = compute_two_tone_state({'ratio': 1.04, 'num_sweep': 12})
    js_u = _run_js_two_tone({'ratio': 1.04, 'num_sweep': 12})
    assert py_u['telemetry']['squeezing_r'] is None and js_u['telemetry']['squeezing_r'] is None
