"""Cross-verification tests for the Two-Tone Entanglement web lab and Python two_tone API."""

import json
from functools import lru_cache

import numpy as np
import pytest
import web_scene_harness
from conftest import NODE, node_json

from levisim.analysis.gaussian_states import (
    log_negativity,
    mean_phonon_numbers,
    optimised_duan_criterion,
    partially_transposed_symplectic_eigenvalues,
    purity,
)
from levisim.core.units import kHz
from levisim.multiphysics.two_tone import (
    deplano2025_multitrap,
    quantum_cooperativity,
    two_tone_rwa_steady_state,
    two_tone_steady_state,
)
from levisim.web.server import STATIC_DIR, compute_two_tone_state, dispatch_request

TWO_TONE_JS = STATIC_DIR / 'two_tone_entanglement' / 'two_tone_physics.js'
needs_node = pytest.mark.skipif(NODE is None, reason='node is not installed')


def _browser(settings: list) -> list:
    """The browser engine at a list of settings, in one node process."""
    return node_json(f"""
    import {{ computeTwoToneStateJS }} from {json.dumps(str(TWO_TONE_JS))};
    console.log(JSON.stringify(JSON.parse(process.argv[1]).map(p => computeTwoToneStateJS(p))));
    """, json.dumps(settings))


def _run_js_two_tone(params: dict) -> dict:
    return _browser([params])[0]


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
    assert js_res['telemetry']['cooperativity'] == pytest.approx(py_res['telemetry']['cooperativity'], rel=1e-6, abs=0)
    assert js_res['telemetry']['E_N'] == pytest.approx(py_res['telemetry']['E_N'], rel=1e-4, abs=1e-5)
    if py_res['telemetry']['stable']:
        assert js_res['telemetry']['nu_tilde'] == pytest.approx(py_res['telemetry']['nu_tilde'], rel=1e-4, abs=1e-5)
        assert js_res['telemetry']['nx'] == pytest.approx(py_res['telemetry']['nx'], rel=1e-4, abs=1e-4)
        assert js_res['telemetry']['ny'] == pytest.approx(py_res['telemetry']['ny'], rel=1e-4, abs=1e-4)
    for key, tolerance in (('E_N_rwa', 1e-6), ('nu_rwa', 1e-8), ('E_N_analytic', 1e-9), ('nu_analytic', 1e-9)):
        # None, where the rotating-wave model has no steady state, becomes NaN
        js_curve, py_curve = (np.array(res['sweep'][key], dtype=float) for res in (js_res, py_res))
        np.testing.assert_allclose(js_curve, py_curve, rtol=tolerance, atol=1e-12)
    assert js_res['telemetry'].keys() == py_res['telemetry'].keys() - {'floquet_multiplier'}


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


def test_two_tone_ui_says_which_model_gives_which_number():
    """The read-outs are the exact state, the curves the rotating-wave model, whose E_N is quoted next to them."""
    html = (STATIC_DIR / 'two_tone_entanglement' / 'index.html').read_text(encoding='utf-8')
    assert 'Exact steady state, averaged over one drive period.' in html
    assert 'use the rotating-wave approximation' in html and 'id="ro-rwa"' in html


def test_two_tone_bose_einstein_floquet_optimised_duan_and_ratio_cutoff():
    """Verifies A-13 (Bose-Einstein bath damping), A-14 (Floquet telemetry), A-30 (optimised Duan), A-38 (no 0.999 cutoff)."""
    if NODE is None:
        pytest.skip('node not installed')

    # A-13: Degenerate frequencies Ωx == Ωy match Python Bose-Einstein Γ_j = Γ_dec / n(Ω, 300 K)
    deg = {'omega_x_kHz': 115.0, 'omega_y_kHz': 115.0, 'ratio': 0.45, 'gamma_scale': 0.35, 'num_sweep': 12}
    py_deg = compute_two_tone_state(deg)
    js_deg = _run_js_two_tone(deg)
    assert js_deg['telemetry']['nx'] == pytest.approx(py_deg['telemetry']['nx'], rel=1e-6, abs=0)
    assert js_deg['telemetry']['nu_tilde'] == pytest.approx(py_deg['telemetry']['nu_tilde'], rel=1e-6, abs=0)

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


# A generic drive (unequal couplings, a phase of the tones together with a beat), and one change at a time
GENERIC = dict(ratio=0.45, gamma_scale=0.12, coupling_scale=1.2, balanced=False, beat_visibility=0.03, fixed_total_power=False,
               relative_phase_deg=35.0, omega_x_kHz=127.0, omega_y_kHz=113.0, kappa_kHz=83.0, num_sweep=8)
CHANGES = [{}, dict(kappa_kHz=140.0), dict(coupling_scale=0.7), dict(fixed_total_power=True), dict(relative_phase_deg=-70.0),
           dict(balanced=True), dict(gamma_scale=0.5), dict(ratio=0.3), dict(beat_visibility=0.06), dict(omega_x_kHz=135.0)]


@lru_cache
def _trap(gamma_scale, coupling_scale, balanced, omega_x_kHz, omega_y_kHz, kappa_kHz):
    return deplano2025_multitrap(Γ_scale=gamma_scale, coupling_scale=coupling_scale, balanced=balanced, Ωx=omega_x_kHz * kHz,
                                 Ωy=omega_y_kHz * kHz, κ=kappa_kHz * kHz)


def _core(model, p, ratio=None, **options):
    """The trap of a set of controls, and its steady state from one of the two solvers of the core"""
    mtrap = _trap(*(p[key] for key in ('gamma_scale', 'coupling_scale', 'balanced', 'omega_x_kHz', 'omega_y_kHz', 'kappa_kHz')))
    return mtrap, model(mtrap, p['ratio'] if ratio is None else ratio, relative_phase=np.deg2rad(p['relative_phase_deg']),
                        beat_visibility=p['beat_visibility'], fixed_total_power=p['fixed_total_power'], **options)


def _measures(covariances):
    """Averages over the covariance matrices, with the names of the lab"""
    phonons = np.mean([mean_phonon_numbers(V) for V in covariances], axis=0)
    return {
        'E_N': np.mean([log_negativity(V) for V in covariances]),
        'nu_tilde': np.mean([partially_transposed_symplectic_eigenvalues(V).min() for V in covariances]),
        'nx': phonons[0],
        'ny': phonons[1],
        'purity': np.mean([purity(V) for V in covariances]),
        'duan_ratio': np.mean([optimised_duan_criterion(V, num_starts=2)[0] for V in covariances]),
    }


@needs_node
def test_two_tone_browser_engine_follows_the_core_in_every_parameter():
    """Both models of the browser against the core, which solves the exact one in the laboratory frame with DOP853"""
    settings = [{**GENERIC, **change} for change in CHANGES]
    first = None
    for change, p, js in zip(CHANGES, settings, _browser(settings), strict=True):
        tel = js['telemetry']
        mtrap, (stable, _, V) = _core(two_tone_rwa_steady_state, p)
        exact = _core(two_tone_steady_state, p, num_samples=16)[1]
        assert (tel['stable'], tel['stable_floquet']) == (stable, exact.stable) == (True, True), p
        rwa = _measures([V])
        for key, value in rwa.items():
            assert tel[key] == pytest.approx(float(value), rel=1e-6, abs=0), (key, p)
        for key, value in _measures(exact.mechanical_covariances).items():
            key = 'en_floquet' if key == 'E_N' else f'{key}_floquet'
            assert tel[key] == pytest.approx(float(value), rel=1e-6, abs=0), (key, p)

        # every change moves the result, except the relative phase of the tones: it only shifts the origin of time
        first = first or rwa['nu_tilde']
        assert (rwa['nu_tilde'] == pytest.approx(first, rel=1e-6, abs=0)) == (change == {} or 'relative_phase_deg' in change), change

        # closed forms: r = artanh(G₊/G₋), threshold 2 + 2√2 (4 with G₋ kept), ν̃ = e^{-2r} + 2 n_add of the ideal reservoir
        C = float(quantum_cooperativity(mtrap, include_lorentzian=True))
        assert tel['cooperativity'] == pytest.approx(C, rel=1e-8, abs=0)
        assert tel['squeezing_r'] == pytest.approx(np.arctanh(p['ratio']), rel=1e-12, abs=0)
        assert tel['threshold_C'] == pytest.approx(2 + 2 * np.sqrt(2) if p['fixed_total_power'] else 4.0, rel=1e-12, abs=0)
        assert tel['nu_bar_kHz'] == pytest.approx((p['omega_x_kHz'] + p['omega_y_kHz']) / 2, rel=1e-12, abs=0)
        sweep = js['sweep']
        r = np.arctanh(sweep['ratios'])
        n_add = (np.cosh(2 * r) if p['fixed_total_power'] else np.cosh(r)**2) / C
        np.testing.assert_allclose(sweep['nu_analytic'], np.minimum(3.0, np.exp(-2 * r) + 2 * n_add), rtol=1e-6)
        states = [_core(two_tone_rwa_steady_state, p, ratio)[1] for ratio in sweep['ratios']]
        ν_tilde = [partially_transposed_symplectic_eigenvalues(V).min() if stable else np.nan for stable, _, V in states]
        np.testing.assert_allclose(np.array(sweep['nu_rwa'], dtype=float), np.minimum(3.0, ν_tilde), rtol=1e-6)
        np.testing.assert_allclose(np.array(sweep['E_N_rwa'], dtype=float), np.maximum(0.0, -np.log(ν_tilde)), rtol=1e-6)


@needs_node
def test_two_tone_is_stable_up_to_equal_tones_in_both_engines():
    """Without a trap beat the boundary is G₊ = G₋: 0.9995 is stable, 1.0005 is not."""
    settings = [{**GENERIC, 'beat_visibility': 0.0, 'ratio': ratio} for ratio in (0.9995, 1.0005)]
    for p, js, stable in zip(settings, _browser(settings), (True, False), strict=True):
        assert js['telemetry']['stable'] is js['telemetry']['stable_floquet'] is stable
        assert _core(two_tone_rwa_steady_state, p)[1][0] is stable


@pytest.mark.parametrize(
    'change, rwa_is_good',
    [(dict(coupling_scale=0.4, kappa_kHz=20.0, gamma_scale=0.02), True), (dict(gamma_scale=0.3, kappa_kHz=80.0), False)],
)
def test_two_tone_server_reports_the_exact_state_and_when_the_rotating_wave_is_good(change, rwa_is_good):
    p = {**GENERIC, 'beat_visibility': 0.0, **change}
    tel = compute_two_tone_state(p)['telemetry']
    exact = _core(two_tone_steady_state, p, num_samples=16)[1]
    assert tel['floquet_multiplier'] == pytest.approx(exact.floquet_multiplier, rel=1e-9, abs=0)
    for key, value in _measures(exact.mechanical_covariances).items():
        assert tel['en_floquet' if key == 'E_N' else f'{key}_floquet'] == pytest.approx(value, rel=1e-6, abs=0), key
    assert tel['rwa_valid'] is rwa_is_good


@needs_node
def test_two_tone_at_equal_trap_frequencies():
    """The cavity does not cool the difference motion of two equal traps: 5 × 10⁷ phonons next to variances of order 1.
    The references are solutions of the Lyapunov equation with 60 digits."""
    references = {115.0: 8050.1270, 100.0: 8632.7995, 130.0: 7571.4660}
    states = _browser([{'omega_x_kHz': f, 'omega_y_kHz': f, 'num_sweep': 8} for f in references])
    np.testing.assert_allclose([js['telemetry']['nu_tilde'] for js in states], list(references.values()), rtol=1e-6)


@needs_node
def test_two_tone_state_that_only_the_rotating_wave_model_entangles():
    """At κ/2π = 80 and 90 kHz the exact state is separable, although the rotating-wave model has E_N = 0.070 and 0.016"""
    for tel in (res['telemetry'] for res in _browser([{'kappa_kHz': 80.0}, {'kappa_kHz': 90.0}])):
        assert tel['E_N'] > 0.01 and tel['is_entangled'] is True
        assert tel['en_floquet'] == 0 and tel['is_entangled_floquet'] is False and tel['rwa_valid'] is False


@needs_node
def test_two_tone_beat_makes_the_drive_unstable_and_the_curve_stops_there():
    """With the beat 0.4 the drive has no steady state from G₊/G₋ = 0.134 on; both curves end there instead of going to 0"""
    p = {'beat_visibility': 0.4, 'num_sweep': 64}
    for sweep in (_run_js_two_tone(p)['sweep'], compute_two_tone_state(p)['sweep']):
        for key in ('E_N_rwa', 'nu_rwa'):
            stable = [ratio for ratio, value in zip(sweep['ratios'], sweep[key], strict=True) if value is not None]
            assert len(stable) == 8 and max(stable) < 0.134


@needs_node
@pytest.mark.parametrize(
    'params, remedy',
    [({'ratio': 0.45, 'beat_visibility': 0.4}, {'beat_visibility': 0.0}), ({'ratio': 1.04}, {'ratio': 0.98})],
)
def test_two_tone_instability_names_its_cause(params, remedy):
    """What the sign advises brings the steady state back: less beat, or a blue tone weaker than the red one"""
    res = node_json(f"""
    import {{ computeTwoToneStateJS as run, twoToneInstability as why, DEFAULT_TWO_TONE_PARAMS as D }} from {json.dumps(str(TWO_TONE_JS))};
    const [params, remedy] = process.argv.slice(1).map(s => JSON.parse(s)).map(p => ({{ ...D, ...p }}));
    console.log(JSON.stringify([why(params, run(params).telemetry), why(remedy, run(remedy).telemetry)]));
    """, json.dumps(params), json.dumps({**params, **remedy}))
    assert ('BEAT' if 'beat_visibility' in remedy else 'BLUE TONE') in res[0]['advice']
    assert res[1] is None


@pytest.mark.skipif(not web_scene_harness.available(), reason='node and three are not installed')
def test_two_tone_sign_shows_the_exact_state():
    """The sign, the sticker's status and its advice follow the exact state, not the rotating-wave model"""
    states = web_scene_harness.run('two_tone_entanglement', """
    const { computeTwoToneStateJS, DEFAULT_TWO_TONE_PARAMS } = await import(new URL('./two_tone_physics.js', SCENE_URL));
    out.signs = [{}, { kappa_kHz: 80 }, { beat_visibility: 0.4 }].map((change) => {
      const params = { ...DEFAULT_TWO_TONE_PARAMS, ...change };
      app.syncVisuals(params, computeTwoToneStateJS(params).telemetry);
      app._animate();
      return app.warningSign.userData.state();
    });
    """)['signs']
    assert [s['active'] for s in states] == [False, False, True]
    assert states[0]['subtitle'] == 'ENTANGLED · E_N = 0.130'
    assert states[1]['subtitle'] == 'SEPARABLE · E_N = 0'
    assert states[2]['subtitle'] == 'PARAMETRIC INSTABILITY (beat v = 0.40)' and 'BEAT' in states[2]['hint']
