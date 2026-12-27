"""Cross-verification tests for the Quadrupole Paul Trap web lab and Python PaulTrap API."""

import json

import numpy as np
import pytest
import web_scene_harness
from conftest import NODE, node_json
from scipy.integrate import solve_ivp
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import mathieu_a, mathieu_b
from web_engine_parity import assert_engines_agree_in_every_control

from levisim.core.constants import e, g, kB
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
        {'trap_type': 'linear', 'V_rf': 300.0, 'f_rf_kHz': 15.0, 'U_dc': 12.0, 'charge_e': 400, 'num_points': 64},
        {'trap_type': 'linear', 'V_rf': 920.0, 'f_rf_kHz': 15.0, 'U_dc': 5.0, 'charge_e': 400, 'num_points': 64},
        {'trap_type': 'ring', 'V_rf': 220.0, 'f_rf_kHz': 18.0, 'U_dc': 0.0, 'charge_e': 400, 'num_points': 64},
        {'trap_type': 'linear', 'V_rf': 250.0, 'f_rf_kHz': 15.0, 'U_dc': 12.0, 'E_stray_V_m': 150.0, 'num_points': 64},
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
    assert js_res['telemetry']['max_growth_rate'] == pytest.approx(py_res['telemetry']['max_growth_rate'], rel=1e-7, abs=0)
    for key in ('x_eq_stray_um', 'x_micromotion_um', 'sag_um', 'sag_micromotion_um'):
        js_value, py_value = js_res['telemetry'][key], py_res['telemetry'][key]
        assert js_value is py_value is None or js_value == pytest.approx(py_value, rel=1e-12, abs=0)
    np.testing.assert_allclose(js_res['f_kHz'], py_res['f_kHz'], rtol=1e-10)
    for axis, stable in zip('xyz', py_res['telemetry']['stable_axes']):
        f_js, f_py = js_res['telemetry'][f'f{axis}_kHz'], py_res['telemetry'][f'f{axis}_kHz']
        S_js, S_py = js_res[f'S{axis}{axis}'], py_res[f'S{axis}{axis}']
        if stable:
            assert f_js == pytest.approx(f_py, rel=1e-10, abs=0)
            np.testing.assert_allclose(S_js, S_py, rtol=1e-4)
        else:
            assert f_js is None and f_py is None and S_js is None and S_py is None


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
    res = compute_paul_spectra({'trap_type': 'linear', 'V_rf': 60.0, 'f_rf_kHz': 60.0, 'U_dc': 0.01, 'charge_e': 50,
                                'pressure_mbar': 1e-7, 'num_points': 200})
    f = np.array(res['f_kHz'])
    tel = res['telemetry']
    assert tel['is_stable'] and tel['fz_kHz'] < tel['fx_kHz'] < 0.05
    for key, f0 in (('Sxx', tel['fx_kHz']), ('Syy', tel['fy_kHz']), ('Szz', tel['fz_kHz'])):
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


def _force_noise(params, tel):
    """One-sided force PSD 4 m kB T Γ + (Q √S_V/r0)² of the gas and the electrodes, and Γ [N²/Hz], [rad/s]"""
    Γ = 2 * np.pi * tel['gamma_gas_Hz']
    electrodes = params['charge_e'] * e * params['voltage_noise_nV_rtHz'] * 1e-9 / 1e-3
    return 4 * tel['mass_fg'] * 1e-18 * kB * 300.0 * Γ + electrodes**2, Γ


@pytest.mark.parametrize('V_rf, U_dc, pressure_mbar', [
    (120.0, 4.0, 1e-5), (120.0, 4.0, 1e-8), (400.0, 4.0, 0.1), (510.0, 2.0, 1e-3), (525.0, 4.0, 1e-5),
])
def test_paul_line_areas_give_the_position_variance(V_rf, U_dc, pressure_mbar):
    """The area under S_xx is the time average of 〈x²〉 at every pressure and up to the stability edge, here from
    the periodic Lyapunov equation of x'' + Γx' + (Ω²/4)(a + 2q cos Ωt) x = F/m"""
    if NODE is None:
        pytest.skip('node not installed')
    params = {'V_rf': V_rf, 'U_dc': U_dc, 'pressure_mbar': pressure_mbar, 'charge_e': 400, 'voltage_noise_nV_rtHz': 38.0}
    for res in (compute_paul_spectra(params), _run_js_paul(params)):
        tel = res['telemetry']
        a, q, Ω, m = tel['a'][0], tel['q'][0], 2e3 * np.pi * tel['f_rf_kHz'], tel['mass_fg'] * 1e-18
        S_F, Γ = _force_noise(params, tel)

        def rhs(τ, y):                               # τ = Ωt/2: the propagator Φ and the noise W it collects
            A = np.array([[0, 1], [-(a + 2 * q * np.cos(2 * τ)), -2 * Γ / Ω]])
            Φ, W = y.reshape(2, 2, 2)
            return np.concatenate([A @ Φ, A @ W + W @ A.T + np.diag([0, 1])]).ravel()

        sol = solve_ivp(rhs, (0, np.pi), np.concatenate([np.eye(2), np.zeros((2, 2))]).ravel(), method='DOP853',
                        rtol=1e-11, atol=1e-13, t_eval=np.linspace(0, np.pi, 65))
        Φ, W = sol.y.T.reshape(-1, 2, 2, 2).swapaxes(0, 1)
        V0 = solve_discrete_lyapunov(Φ[-1], W[-1])
        mean_square = np.mean([(P @ V0 @ P.T + C)[0, 0] for P, C in zip(Φ[:-1], W[:-1])]) * 4 * S_F / (m**2 * Ω**3)
        f, S = np.array(res['f_kHz']) * 1e3, np.array(res['Sxx'])
        assert np.sum((S[1:] + S[:-1]) / 2 * np.diff(f)) == pytest.approx(mean_square, rel=3e-2, abs=0)


@pytest.mark.parametrize('params', [
    {'V_rf': 120.0, 'pressure_mbar': 1e-5}, {'V_rf': 510.0, 'U_dc': 2.0, 'pressure_mbar': 1e-4},
    {'trap_type': 'ring', 'V_rf': 130.0, 'f_rf_kHz': 18.0, 'U_dc': 0.5, 'pressure_mbar': 1e-2},
    # a secular line above the rf frequency, as a strong bias gives it: its lower sideband is at Ω_x - Ω_rf
    {'trap_type': 'ring', 'V_rf': 40.0, 'f_rf_kHz': 4.0, 'U_dc': 85.0, 'pressure_mbar': 1e-2},
])
def test_paul_spectra_are_the_exact_response_of_hills_equation(params):
    """Peaks, wings, sidebands and the region between them: S_x(ω) = (S_F/m²) Σ_n |G_0n|², with G the inverse of
    the full (truncated) Hill matrix, for noise at every ω + nΩ_rf"""
    if NODE is None:
        pytest.skip('node not installed')
    params = {'charge_e': 400, 'voltage_noise_nV_rtHz': 38.0, **params}
    N = 14
    n = np.arange(-N, N + 1)
    for res in (compute_paul_spectra(params), _run_js_paul(params)):
        tel = res['telemetry']
        a, q, Ω, m = tel['a'][0], tel['q'][0], 2e3 * np.pi * tel['f_rf_kHz'], tel['mass_fg'] * 1e-18
        S_F, Γ = _force_noise(params, tel)
        f, S = np.array(res['f_kHz']), np.array(res['Sxx'])
        fx, frf, width = tel['fx_kHz'], tel['f_rf_kHz'], tel['gamma_gas_Hz'] * 1e-3
        assert (fx > frf) == (params.get('U_dc') == 85.0)
        targets = [0.4 * fx, fx - 3 * width, fx, fx + width / 2, abs(frf - fx), frf - 0.05, frf + fx, 1.3 * frf]
        for i in {int(np.argmin(abs(f - target))) for target in targets}:
            ω = 2 * np.pi * f[i] * 1e3 + n * Ω
            M = np.diag(Ω**2 * a / 4 - ω**2 + 1j * ω * Γ) + Ω**2 * q / 4 * (np.eye(2 * N + 1, k=1) + np.eye(2 * N + 1, k=-1))
            exact = S_F / m**2 * np.sum(np.abs(np.linalg.inv(M)[N])**2)
            assert S[i] == pytest.approx(exact, rel=1e-4, abs=0), (f[i], tel['fx_kHz'])


@pytest.mark.parametrize('params', [
    {'V_rf': 150.0, 'E_stray_V_m': 150.0}, {'V_rf': 120.0, 'radius_nm': 150.0, 'E_stray_V_m': 7.0},
    {'trap_type': 'ring', 'V_rf': 200.0, 'f_rf_kHz': 22.0, 'U_dc': -1.0, 'E_stray_V_m': 40.0},
])
def test_paul_stray_field_and_weight_shift_the_particle_and_drive_micromotion(params):
    """Mean and first harmonic of the periodic orbit under a constant force, found by integrating one rf period:
    the stray field acts along x, the weight along y in the linear trap and along the axis z in the ring trap"""
    if NODE is None:
        pytest.skip('node not installed')
    for res in (compute_paul_spectra(params), _run_js_paul(params)):
        tel = res['telemetry']
        m, Ω = tel['mass_fg'] * 1e-18, 2e3 * np.pi * tel['f_rf_kHz']
        vertical = 2 if params.get('trap_type') == 'ring' else 1
        assert tel['is_stable'] and tel['vertical_axis'] == 'xyz'[vertical]
        for j, acceleration, shift, amplitude in (
            (0, 400 * e * params['E_stray_V_m'] / m, tel['x_eq_stray_um'], tel['x_micromotion_um']),
            (vertical, -g, tel['sag_um'], tel['sag_micromotion_um']),
        ):
            a, q = tel['a'][j], tel['q'][j]

            def rhs(τ, y):
                return [y[1], 4 * acceleration / Ω**2 * 1e6 - (a + 2 * q * np.cos(2 * τ)) * y[0]]

            def orbit(start):
                τ = np.linspace(0, np.pi, 65)
                return solve_ivp(rhs, (0, np.pi), start, method='DOP853', rtol=1e-11, atol=1e-12, t_eval=τ).y

            # the start that comes back to itself after one period: y0 = c + Φ y0
            c = orbit([0, 0])[:, -1]
            Φ = np.array([orbit([1, 0])[:, -1] - c, orbit([0, 1])[:, -1] - c]).T
            x = orbit(np.linalg.solve(np.eye(2) - Φ, c))[0, :-1]
            harmonics = np.fft.rfft(x) / x.size
            assert shift == pytest.approx(harmonics[0].real, rel=1e-6, abs=0)
            assert amplitude == pytest.approx(2 * abs(harmonics[1]), rel=1e-6, abs=0)
        # the coherent line at Ω_rf adds amplitude²/2 to the area of the spectrum
        still = compute_paul_spectra({**params, 'E_stray_V_m': 0.0})
        f = np.array(res['f_kHz']) * 1e3
        line = np.array(res['Sxx']) - np.array(still['Sxx'])
        area = np.sum((line[1:] + line[:-1]) / 2 * np.diff(f)) * 1e12
        assert area == pytest.approx(tel['x_micromotion_um']**2 / 2, rel=5e-2, abs=0)


def test_paul_unstable_axis_has_no_frequency_position_or_spectrum():
    """x and y at q = 0.94 grow at Ω_rf/2 and z at a reversed bias does not oscillate at all: neither has a
    stationary line, so the lab gives none (null) and draws the others only"""
    if NODE is None:
        pytest.skip('node not installed')
    for params, stable in (
        ({'V_rf': 560.0, 'U_dc': 2.0}, [False, False, True]),
        ({'V_rf': 120.0, 'U_dc': -10.0}, [True, True, False]),
        ({'trap_type': 'ring', 'V_rf': 1200.0, 'U_dc': 0.0}, [False, False, False]),
    ):
        for res in (compute_paul_spectra(params), _run_js_paul(params)):
            tel = res['telemetry']
            assert tel['stable_axes'] == stable
            for axis, holds in zip('xyz', stable):
                for value in (tel[f'f{axis}_kHz'], res[f'S{axis}{axis}'], tel['beta']['xyz'.index(axis)]):
                    assert (value is not None) == holds
            assert (tel['x_eq_stray_um'] is not None) == (tel['x_micromotion_um'] is not None) == stable[0]
            assert (tel['sag_um'] is not None) == (tel['sag_micromotion_um'] is not None) == stable[1]


def test_paul_sign_blames_what_drives_the_particle_out():
    """Following the advice of the warning sign lowers the growth rate; the opposite change raises it"""
    if NODE is None:
        pytest.skip('node not installed')
    script = f"""
    import {{ computePaulSpectraJS, paulInstability }} from {json.dumps(str(PAUL_JS))};
    const tel = p => computePaulSpectraJS({{ num_points: 64, ...p }}).telemetry;
    const out = JSON.parse(process.argv[1]).map(p => {{
      const growth = change => tel({{ ...p, ...change }}).max_growth_rate;
      return {{ why: paulInstability(tel(p)), now: growth({{}}), moreRf: growth({{ V_rf: 1.05 * p.V_rf }}), lessRf: growth({{ V_rf: p.V_rf / 1.05 }}),
        faster: growth({{ f_rf_kHz: 21 }}), slower: growth({{ f_rf_kHz: 19 }}), lessBias: growth({{ U_dc: p.U_dc / 1.05 }}) }};
    }});
    console.log(JSON.stringify([...out, paulInstability(tel({{}}))]));
    """
    cases = [{'V_rf': 560, 'U_dc': 2}, {'V_rf': 60, 'U_dc': 60}, {'trap_type': 'ring', 'V_rf': 90, 'U_dc': -30}, {'V_rf': 120, 'U_dc': -10}]
    *unstable, stable = node_json(script, json.dumps(cases))
    assert stable is None
    rf, bias, ring, wrong_sign = unstable
    assert rf['why'] == {'axes': 'x, y', 'cause': 'rf', 'advice': 'LOWER THE RF VOLTAGE OR RAISE ITS FREQUENCY'}
    assert rf['lessRf'] < rf['now'] < rf['moreRf'] and rf['faster'] < rf['now']
    for case in (bias, ring):
        assert case['why'] == {'axes': 'x, y', 'cause': 'bias', 'advice': 'RAISE THE RF VOLTAGE, LOWER ITS FREQUENCY OR REDUCE |U_dc|'}
        assert case['moreRf'] < case['now'] < case['lessRf'] and case['slower'] < case['now'] and case['lessBias'] < case['now']
    # without rf along z nothing but the bias acts there, whatever the rf does
    assert wrong_sign['why'] == {'axes': 'z', 'cause': 'bias', 'advice': 'ONLY THE DC BIAS HOLDS z: MAKE U_dc POSITIVE'}
    assert wrong_sign['moreRf'] == wrong_sign['lessRf'] == pytest.approx(wrong_sign['now'], rel=1e-12, abs=0)


@pytest.mark.skipif(not web_scene_harness.available(), reason='node and three are not installed')
def test_paul_whiteboard_shades_the_first_region_of_x_and_y():
    """Both traps have a_x = a_y, so x and y are stable together for a_0(q) < a < b_1(q), not in the smaller
    lens between a and -a of a mass filter: U_dc = -30 V, V_rf = 60 V (a = 0.0125, q = 0.100) is inside"""
    out = web_scene_harness.run('paul_trap', """
    const { drawWhiteboard } = await import(SHARED_DIR + 'lab_room.js');
    const { mathieuStabilityBoundaries } = await import(SHARED_DIR + '../paul_trap/paul_physics.js');
    let path = [], region = null;
    const ctx = new Proxy({}, { set: () => true, get: (_, k) => ({
      beginPath: () => { path = []; }, moveTo: (x, y) => path.push([x, y]), lineTo: (x, y) => path.push([x, y]),
      fill: () => { if (path.length > 50) region = path; }, measureText: () => ({ width: 10 }) }[k] || (() => ({ addColorStop() {} }))) });
    drawWhiteboard(ctx, 'paul_trap');
    Object.assign(out, { region, exact: mathieuStabilityBoundaries(90) });
    """, scene=False)
    x, y = np.array(out['region']).T
    # the region starts at a = b_1(0) = 1 and ends at a = a_0(0) = 0 on the a axis; its right edge is q = 1.05
    half = len(x) // 2
    q, a = 1.05 * (x - x[0]) / (x.max() - x[0]), (y - y[-1]) / (y[0] - y[-1])
    upper = np.interp([0.1, 0.5, 0.9], q[:half], a[:half])
    lower = np.interp([0.1, 0.5, 0.9], q[half:][::-1], a[half:][::-1])
    assert lower[0] < 0.0125 < upper[0]
    np.testing.assert_allclose(upper, np.interp([0.1, 0.5, 0.9], out['exact']['q'], out['exact']['b1']), rtol=0, atol=5e-3)
    np.testing.assert_allclose(lower, np.interp([0.1, 0.5, 0.9], out['exact']['q'], out['exact']['a0']), rtol=0, atol=1e-2)


def test_paul_gas_damping_uses_exact_vth_and_uhv_noise_unclamped():
    """Paul trap uses exact Gas.vth (T^{-1/2} scaling), and the electrode noise is seen at 1e-9 mbar."""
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

    # at 1e-9 mbar the thermal force noise is far below that of 38 nV/√Hz on the electrodes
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
            assert β == pytest.approx(β_py, rel=1e-8)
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


@pytest.mark.skipif(NODE is None, reason='node not installed')
def test_js_paul_follows_the_core_in_every_control():
    """One change at a time from a generic linear trap, and ring traps with a dc voltage of either sign"""
    linear = dict(V_rf=190, f_rf_kHz=17, U_dc=7, r0_mm=1.2, z0_mm=2.3, kappa_geom=0.72, charge_e=350, radius_nm=90, density_kg_m3=1900,
                  pressure_mbar=3e-2, temperature_K=280, E_stray_V_m=60, voltage_noise_nV_rtHz=55, num_points=40)
    changes = [dict(V_rf=260), dict(f_rf_kHz=21), dict(U_dc=-3), dict(r0_mm=1.0), dict(z0_mm=1.8), dict(kappa_geom=0.9),
               dict(charge_e=450), dict(radius_nm=75), dict(density_kg_m3=2200), dict(pressure_mbar=1e-1), dict(temperature_K=200),
               dict(E_stray_V_m=-90), dict(voltage_noise_nV_rtHz=300, pressure_mbar=1e-5), dict(trap_type='ring'),
               dict(trap_type='ring', U_dc=-5, r0_mm=1.0)]
    assert_engines_agree_in_every_control(PAUL_JS, 'computePaulSpectraJS', compute_paul_spectra, linear, changes, rtol=1e-6,
                                          only_in_the_browser=('boundaries.',))


@pytest.mark.skipif(NODE is None, reason='node not installed')
def test_js_paul_stability_chart_shows_the_mathieu_characteristic_values():
    """The two curves of the chart are a₀(q) and b₁(q) of the Mathieu functions, which scipy knows as well"""
    chart = _run_js_paul({'num_points': 32})['boundaries']
    q = np.array(chart['q'])
    assert q[0] == 0 and q[-1] > 1 and len(q) > 50
    np.testing.assert_allclose(chart['a0'], mathieu_a(0, q), rtol=0, atol=3e-5)
    np.testing.assert_allclose(chart['b1'], mathieu_b(1, q), rtol=0, atol=3e-5)
