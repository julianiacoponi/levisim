"""Cross-verification tests for the Dark Focus Tweezer web lab (Almeida et al., PRL 2023)."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from levisim.web.server import STATIC_DIR, compute_dark_focus_state, dispatch_request

NODE = shutil.which('node')
DARK_FOCUS_JS = STATIC_DIR / 'dark_focus_tweezer' / 'dark_focus_physics.js'


def _run_js_dark_focus(params: dict) -> dict:
    script = f"""
    import {{ computeDarkFocusStateJS }} from {json.dumps(str(DARK_FOCUS_JS))};
    const params = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(computeDarkFocusStateJS(params)));
    """
    res = subprocess.run(
        ['node', '--input-type=module', '-e', script, json.dumps(params)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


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
            res = subprocess.run(['node', '--check', str(path)], capture_output=True, text=True)
            assert res.returncode == 0, f'JS syntax error in {path}: {res.stderr}'
