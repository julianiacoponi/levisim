"""
Tests for the free-space optical tweezer Three.js web interface and backend API.

Verifies that:
  - the Python JSON API computes exact `Trap` / `SpectralDensityTheory` spectra and
    handles invalid inputs cleanly;
  - the standalone JavaScript physics module (`tweezer_physics.js`) agrees with
    Python `levisim` across default, mirrored-quadrant, thermal, Malitson, and
    photon-recoil configurations;
  - the local HTTP server serves static assets, rewrites the Three.js importmap
    when ``three_dir`` is provided, and returns live spectra over HTTP.
"""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from conftest import NODE, node_json, run_node
from scipy.constants import c, epsilon_0, hbar, k as kB
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq
from web_engine_parity import assert_engines_agree_in_every_control

from levisim.web.server import STATIC_DIR, _build_trap_from_params, compute_tweezer_spectra, create_server, dispatch_request, run_tweezer_simulation

TWEEZER_JS = STATIC_DIR / 'free_space_tweezer' / 'tweezer_physics.js'


def _run_js_tweezer(params: dict) -> dict:
    """Evaluates `computeTweezerSpectraJS(params)` in Node.js and returns parsed JSON."""
    script = (
        f"import {{ computeTweezerSpectraJS }} from {json.dumps(TWEEZER_JS.as_uri())};\n"
        f"const out = computeTweezerSpectraJS({json.dumps(params)});\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    return node_json(script)


@pytest.mark.parametrize(
    'case_name, params',
    [
        ('prr6_default', {'psi_deg': 45.0, 'beta': float(np.sqrt(2.0)), 'num_points': 120}),
        ('prr6_mirrored', {'psi_deg': -45.0, 'beta': float(np.sqrt(2.0)), 'num_points': 120}),
        ('thermal_only', {'beta': 0.0, 'gamma_fbx_kHz': 0.5, 'gamma_fby_kHz': 0.8, 'num_points': 120}),
        ('malitson_1550nm', {'wavelength_nm': 1550.0, 'use_malitson': True, 'power_mW': 320.0, 'num_points': 120}),
        ('photon_recoil_shift', {'photon_recoil': True, 'radius_nm': 75.0, 'power_mW': 650.0, 'num_points': 120}),
    ],
)
def test_js_tweezer_physics_matches_python_levisim(case_name, params):
    """The 60 FPS browser JS physics engine matches Python `Trap` / `SpectralDensityTheory`."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    py = compute_tweezer_spectra(params)
    js = _run_js_tweezer(params)

    # (the points that resolve the lines follow each engine's own frequencies)
    np.testing.assert_allclose(js['f_kHz'], py['f_kHz'], rtol=1e-11)
    for key in ('Sxx', 'Syy', 'Szz', 'Sxx_th', 'Syy_th', 'S_opt_x', 'S_opt_y', 'S_opt_z'):
        assert np.allclose(js[key], py[key], rtol=1e-6, atol=0.0), f'{case_name}: mismatch in {key}'
    for key in ('Cxy', 'Qxy'):
        scale = max(1e-35, float(np.max(np.abs(py[key]))))
        assert np.allclose(js[key], py[key], rtol=1e-6, atol=1e-10 * scale), f'{case_name}: mismatch in {key}'

    for tkey in ('fx_kHz', 'fy_kHz', 'fz_kHz', 'gamma_th_Hz', 'T_eff_x_K', 'T_eff_y_K', 'coherence_xy', 'z_eq_nm'):
        assert np.isclose(js['telemetry'][tkey], py['telemetry'][tkey], rtol=1e-6, atol=1e-9), (
            f'{case_name}: telemetry mismatch in {tkey}: js={js["telemetry"][tkey]} vs py={py["telemetry"][tkey]}'
        )


@pytest.mark.parametrize('engine', [compute_tweezer_spectra, _run_js_tweezer], ids=['python', 'browser'])
@pytest.mark.parametrize('linewidth_z_Hz, settings', [
    (204.33, {}),
    (54.33, dict(gamma_fbx_kHz=0.05, gamma_fby_kHz=0.05, gamma_fbz_kHz=0.05)),
    (4.332, dict(gamma_fbx_kHz=0.0, gamma_fby_kHz=0.0, gamma_fbz_kHz=0.0)),
    (0.01083, dict(gamma_fbx_kHz=0.0, gamma_fby_kHz=0.0, gamma_fbz_kHz=0.0, pressure_mbar=1e-5)),
])
def test_narrow_lines_are_drawn_to_their_full_height(engine, linewidth_z_Hz, settings):
    """
    The highest point of each drawn spectrum is the peak S_FF / (m Γ Ω)² of its line plus the detection floor, also for
    lines that are far narrower than the 585 Hz between the points of the uniform grid
    """
    out = engine(settings)
    tel = out['telemetry']
    assert 1e3 * tel['gamma_z_kHz'] == pytest.approx(linewidth_z_Hz, rel=1e-3)
    m, Γth, β, ψ = tel['mass_fg'] * 1e-18, 2 * np.pi * tel['gamma_th_Hz'], np.sqrt(2.0), np.pi / 4
    for axis, directed in (('x', (β * np.cos(ψ)) ** 2), ('y', (β * np.sin(ψ)) ** 2), ('z', 0.0)):
        Ω, Γ = 2e3 * np.pi * tel[f'f{axis}_kHz'], 2e3 * np.pi * tel[f'gamma_{axis}_kHz']
        S_FF = 4 * m * kB * 300.0 * Γth * (1 + directed)   # one-sided
        assert max(out[f'S{axis}{axis}']) == pytest.approx(S_FF / (m * Γ * Ω) ** 2 + 1e-27, rel=1e-4, abs=0), axis
        assert max(out[f'S_opt_{axis}']) == pytest.approx(1 + S_FF / (m * Γ * Ω) ** 2 / 1e-27, rel=1e-4), axis


@pytest.mark.parametrize('engine', [compute_tweezer_spectra, _run_js_tweezer], ids=['python', 'browser'])
@pytest.mark.parametrize('coherence, T_x_μK, settings', [
    (0.3876, 43.06, dict(radius_nm=60.1, psi_deg=45.0)),
    (0.2325, 53.34, dict(radius_nm=90.0, psi_deg=-45.0)),
    (0.7885, 172.2, dict(radius_nm=90.0, psi_deg=45.0, beta=5.0)),
    (0.0, 40.46, dict(radius_nm=95.0, beta=0.0)),
])
def test_photon_recoil_heats_at_the_equilibrium_and_lowers_the_coherence(engine, coherence, T_x_μK, settings):
    """
    At 1e-7 mbar the photon recoil is as strong as the gas. Its force noise on x and y (2/5 and 1/5 of (ħk)² per
    scattered photon, polarisation along y) belongs to a bead at z_eq, where the light is weaker than at the focus. It is
    in T_eff and in the coherence γ_xy = |S_xy| / √(S_xx S_yy) of the drawn curves, which it lowers.
    """
    out = engine({**settings, 'pressure_mbar': 1e-7, 'photon_recoil': True})
    tel, β, ψ = out['telemetry'], settings.get('beta', np.sqrt(2.0)), np.radians(settings.get('psi_deg', 45.0))
    λ, w0x, w0y, r = 1064e-9, 0.9276e-6, 1.0679e-6, settings['radius_nm'] * 1e-9
    k, zR = 2 * np.pi / λ, np.pi * w0x * w0y / λ
    α0 = 4 * np.pi * epsilon_0 * r**3 * 0.98 / 3.98
    α = α0 / (1 - 1j * k**3 * α0 / (6 * np.pi * epsilon_0))
    intensity = 2 * 0.485 / (np.pi * w0x * w0y) / (1 + (tel['z_eq_nm'] * 1e-9 / zR) ** 2)
    P_scattered = k**4 * abs(α) ** 2 / (6 * np.pi * epsilon_0**2) * intensity
    recoil = P_scattered * hbar * k / c   # (ħk)² times the photons per second, two-sided [N²/Hz]

    m, Γth = tel['mass_fg'] * 1e-18, 2 * np.pi * tel['gamma_th_Hz']
    gas = 2 * m * kB * 300.0 * Γth
    S_x = gas * (1 + (β * np.cos(ψ)) ** 2) + 2 / 5 * recoil
    S_y = gas * (1 + (β * np.sin(ψ)) ** 2) + 1 / 5 * recoil
    S_xy = gas * β**2 * np.cos(ψ) * np.sin(ψ)
    for axis, S in (('x', S_x), ('y', S_y)):
        T_eff = S / (2 * m * kB * 2e3 * np.pi * tel[f'gamma_{axis}_kHz'])
        assert tel[f'T_eff_{axis}_K'] == pytest.approx(T_eff, rel=1e-6, abs=0), axis
    assert 1e6 * tel['T_eff_x_K'] == pytest.approx(T_x_μK, rel=1e-3)
    assert tel['coherence_xy'] == pytest.approx(abs(S_xy) / np.sqrt(S_x * S_y), rel=1e-6, abs=1e-15)
    assert tel['coherence_xy'] == pytest.approx(coherence, abs=1e-4)

    S_xx, S_yy, C_xy, Q_xy = (np.array(out[key]) for key in ('Sxx', 'Syy', 'Cxy', 'Qxy'))
    γ_drawn = np.hypot(C_xy, Q_xy) / np.sqrt((S_xx - 1e-27) * (S_yy - 1e-27))
    on_a_line = (S_xx > 3e-27) & (S_yy > 3e-27)   # elsewhere the rounding of the floor counts
    np.testing.assert_allclose(γ_drawn[on_a_line], tel['coherence_xy'], rtol=1e-6, atol=1e-15)


def test_js_tweezer_follows_the_core_in_every_control():
    """One change at a time from a generic setting, the gas temperature, the permittivity and the detection floor included"""
    setting = dict(
        power_mW=430, wx0_um=0.9, wy0_um=1.12, radius_nm=70, pressure_mbar=2e-3, psi_deg=-33, beta=1.1,
        gamma_fbx_kHz=1.4, gamma_fby_kHz=2.9, gamma_fbz_kHz=0.6, num_points=48,
    )
    changes = [
        dict(power_mW=520), dict(wavelength_nm=1550), dict(wx0_um=1.0), dict(wy0_um=1.0), dict(radius_nm=90), dict(density=2300), dict(eps_r=2.1),
        dict(use_malitson=True), dict(pressure_mbar=2e-2), dict(temperature_K=240), dict(gamma_fbx_kHz=3), dict(gamma_fby_kHz=1),
        dict(gamma_fbz_kHz=2), dict(beta=0.4), dict(psi_deg=70), dict(detection_floor=4e-25), dict(photon_recoil=True, pressure_mbar=1e-6),
    ]
    assert_engines_agree_in_every_control(TWEEZER_JS, 'computeTweezerSpectraJS', compute_tweezer_spectra, setting, changes, rtol=1e-9)


@pytest.mark.parametrize('settings, depth', [
    (dict(radius_nm=40.0, power_mW=100.0, wx0_um=1.0, wy0_um=1.0, pressure_mbar=1.0, gamma_fbx_kHz=0.0, gamma_fby_kHz=0.0, gamma_fbz_kHz=0.0, beta=0.0), 5.08),
    (dict(radius_nm=75.0, photon_recoil=True), 3507.0),
    (dict(radius_nm=95.0, photon_recoil=True, gamma_fbz_kHz=0.0), 1.49),
], ids=['shallow', 'recoil', 'close to blow-out'])
def test_trap_depth_is_the_energy_that_the_bead_needs_to_leave(settings, depth):
    """
    The work against the trap's own forces along the beam, from the equilibrium to where they balance again (or to
    infinity), over k_B times the highest temperature. Close to the blow-out by the light it is 0.4 % of the depth of the
    well: of 300 beads of 95 nm at 1 mbar, whose well is 333 k_B T deep, 72 % left within 1 ms in a Langevin run.
    """
    trap = _build_trap_from_params(settings)
    zR = trap.tweezer.zR

    def force(ζ):   # on the beam axis, ζ = z/zR
        return float(trap.Ftwz(0, 0, ζ * zR) + trap.F_photon_recoil(0, 0, ζ * zR))

    ζ_eq = trap.z_eq_exact / zR if trap.photon_recoil else 0.0
    ζ_top = brentq(force, 1.01 * ζ_eq, 60.0) if trap.photon_recoil else np.inf
    work = -zR * quad(force, ζ_eq, ζ_top, epsabs=0)[0]
    py, js = compute_tweezer_spectra(settings)['telemetry'], _run_js_tweezer(settings)['telemetry']
    hottest = max(py[f'T_eff_{axis}_K'] for axis in 'xyz')
    assert py['depth_kT'] == pytest.approx(work / (kB * hottest), rel=1e-6)
    assert py['depth_kT'] == pytest.approx(depth, rel=0.01)
    assert js['depth_kT'] == pytest.approx(py['depth_kT'], rel=1e-9)


def test_estimate_dots_are_evenly_spaced_in_frequency():
    """The dots of the simulated estimate do not bunch where the grid of the theory resolves a line, and scatter about it"""
    out = node_json(f"""
    import * as P from {json.dumps(TWEEZER_JS.as_uri())};
    const spectra = P.computeTweezerSpectraJS({{ gamma_fbz_kHz: 0.05 }});
    process.stdout.write(JSON.stringify({{ spectra, dots: P.generateSyntheticEstimate(spectra, 400, 7) }}));
    """)
    f, dots = np.array(out['spectra']['f_kHz']), out['dots']
    spacing = np.diff(dots['f_kHz'])
    assert np.diff(f).min() < 0.01 and 100 < len(dots['f_kHz']) < 130
    assert spacing.min() > 0.6 * spacing.mean() and spacing.max() < 1.4 * spacing.mean()
    for key in ('Sxx', 'Syy'):
        assert np.mean(np.array(dots[key]) / np.interp(dots['f_kHz'], f, out['spectra'][key])) == pytest.approx(1.0, abs=0.02)


def test_cospectrum_flips_sign_for_mirrored_force_angle():
    """Flipping ψ from +45° to -45° mirrors Cxy while leaving Sxx and Syy identical (Gosling 2024)."""
    pos = compute_tweezer_spectra({'psi_deg': 45.0, 'num_points': 100})
    neg = compute_tweezer_spectra({'psi_deg': -45.0, 'num_points': 100})

    assert np.allclose(pos['Sxx'], neg['Sxx'], rtol=1e-12, atol=0)
    assert np.allclose(pos['Syy'], neg['Syy'], rtol=1e-12, atol=0)
    assert np.allclose(pos['Cxy'], -np.asarray(neg['Cxy']), rtol=1e-12, atol=0)


def test_optical_spectrum_approaches_shot_noise_floor_off_resonance():
    """Balanced forward-scattering optical spectrum tends to 1 SNU far from mechanical peaks."""
    out = compute_tweezer_spectra({'f_min_kHz': 10.0, 'f_max_kHz': 900.0, 'num_points': 200, 'detection_floor': 1e-24})
    assert out['S_opt_x'][-1] == pytest.approx(1.0, rel=1e-2)
    assert max(out['S_opt_x']) > 100.0


def test_web_dispatch_static_routes_and_tweezer_api(tmp_path):
    """HTTP router serves static assets, rewrites Three.js paths, and computes live spectra."""
    fake_three = tmp_path / 'three'
    (fake_three / 'build').mkdir(parents=True)
    (fake_three / 'build' / 'three.module.js').write_text('// stub three\n', encoding='utf-8')

    status, _, body, _ = dispatch_request('GET', '/api/health', three_dir=fake_three)
    assert status == 200
    health = json.loads(body.decode('utf-8'))
    assert health['ok'] is True
    assert 'free_space_tweezer' in health['labs']

    status, ctype, body, _ = dispatch_request('GET', '/free_space_tweezer/', three_dir=fake_three)
    assert status == 200 and 'text/html' in ctype
    assert '/vendor/three/build/three.module.js' in body.decode('utf-8')

    status, _, body, _ = dispatch_request('GET', '/vendor/three/build/three.module.js', three_dir=fake_three)
    assert status == 200 and 'stub three' in body.decode('utf-8')

    status, _, body, _ = dispatch_request(
        'POST', '/api/tweezer/spectra',
        json.dumps({'psi_deg': -45.0, 'num_points': 64}).encode('utf-8'),
    )
    assert status == 200
    payload = json.loads(body.decode('utf-8'))
    assert payload['engine'] == 'python-levisim'
    assert len(payload['f_kHz']) > 64   # the uniform points, and more on the lines
    np.testing.assert_array_less(0.0, np.diff(payload['f_kHz']))
    assert payload['telemetry']['fx_kHz'] == pytest.approx(156.34, rel=1e-2)

    status, _, _, _ = dispatch_request(
        'POST', '/api/tweezer/spectra',
        json.dumps({'power_mW': -10}).encode('utf-8'),
    )
    assert status == 400

    status, _, _, _ = dispatch_request('GET', '/../pyproject.toml')
    assert status == 403


def test_web_server_binds_and_accepts_http_when_loopback_permitted(tmp_path):
    """End-to-end TCP server test (skips cleanly if sandbox blocks loopback connect)."""
    server = create_server('127.0.0.1', 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health') as resp:
                assert resp.status == 200
                assert json.loads(resp.read().decode('utf-8'))['ok'] is True
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError):
                pytest.skip('Loopback TCP connect blocked by sandbox')
            raise
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    'opts',
    [
        {'num_segments': 8, 'overlap': 0.0, 'window': 'rectangular', 'subtract_segment_mean': False, 'one_sided': True},
        {'num_segments': 8, 'overlap': 0.5, 'window': 'hann', 'subtract_segment_mean': True, 'one_sided': True},
        {'num_segments': 6, 'overlap': 0.25, 'window': 'blackmanharris', 'subtract_segment_mean': True, 'one_sided': False, 'num_segments_to_average': 4},
    ],
)
def test_js_periodogram_matches_python_spectral_density_estimate(opts):
    """Exact JS Bartlett/Welch estimator matches Python SpectralDensityEstimate across windows and overlap."""
    if NODE is None:
        pytest.skip('node not installed')

    from types import SimpleNamespace
    from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate

    rng = np.random.default_rng(42)
    N = 1024
    dt = 1e-6
    t = np.arange(N) * dt
    x = 2e-9 * np.sin(2 * np.pi * 140e3 * t) + 0.5e-9 * rng.standard_normal(N) + 0.3e-9
    y = 1.5e-9 * np.cos(2 * np.pi * 140e3 * t) + 0.4e-9 * rng.standard_normal(N) - 0.2e-9

    src = SimpleNamespace(
        Δt=dt,
        num_samples=N,
        time_length=N * dt,
        time_array=t,
        traces={'x': SimpleNamespace(values=x, axis='x'), 'y': SimpleNamespace(values=y, axis='y')},
    )
    py_win = None if opts['window'] == 'rectangular' else opts['window']
    py_kwargs = {
        'num_segments': opts['num_segments'],
        'overlap': opts['overlap'],
        'window': py_win,
        'subtract_segment_mean': opts['subtract_segment_mean'],
        'one_sided': opts['one_sided'],
        'fit': False,
    }
    if 'num_segments_to_average' in opts:
        py_kwargs['num_segments_to_average'] = opts['num_segments_to_average']

    py_xx = SpectralDensityEstimate(src, 'xx', **py_kwargs)
    py_xy = SpectralDensityEstimate(src, 'xy', **py_kwargs)

    script = f"""
    import {{ estimateSpectralDensityJS }} from {json.dumps(str(TWEEZER_JS))};
    const data = JSON.parse(await new Promise(r => {{
      let s = ''; process.stdin.on('data', c => s += c); process.stdin.on('end', () => r(s));
    }}));
    const xx = estimateSpectralDensityJS(data.x, data.x, data.dt, data.opts);
    const xy = estimateSpectralDensityJS(data.x, data.y, data.dt, data.opts);
    console.log(JSON.stringify({{ xx, xy }}));
    """
    res = run_node('--input-type=module', '-e', script,
                   input=json.dumps({'x': x.tolist(), 'y': y.tolist(), 'dt': dt, 'opts': opts}))
    js_out = json.loads(res.stdout)

    assert js_out['xx']['num_segments'] == py_xx.num_segments
    assert js_out['xx']['num_segments_to_average'] == py_xx.num_segments_to_average
    assert np.allclose(js_out['xx']['freq_Hz'], py_xx.freq_range, rtol=1e-12, atol=1e-9)
    assert np.allclose(js_out['xx']['values_re'], py_xx.values.real, rtol=1e-9, atol=1e-35)
    assert np.allclose(js_out['xy']['values_re'], py_xy.values.real, rtol=1e-9, atol=1e-35)
    assert np.allclose(js_out['xy']['values_im'], py_xy.values.imag, rtol=1e-9, atol=1e-35)


def test_spectral_density_estimate_overlap_validation():
    from types import SimpleNamespace
    from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate

    N = 256
    dt = 1e-6
    t = np.arange(N) * dt
    src = SimpleNamespace(
        Δt=dt, num_samples=N, time_length=N * dt, time_array=t,
        traces={'x': SimpleNamespace(values=np.zeros(N), axis='x')},
    )
    with pytest.raises(ValueError, match='overlap'):
        SpectralDensityEstimate(src, 'xx', num_segments=4, overlap=1.0, fit=False)


def test_run_tweezer_simulation_zero_feedback_stable_and_fmax_validation():
    """run_tweezer_simulation uses BAOAB (stable at gamma_fb=0 in high vacuum) and validates f_max > f_min."""
    out = run_tweezer_simulation({
        'gamma_fbx_kHz': 0.0,
        'gamma_fby_kHz': 0.0,
        'pressure_mbar': 1e-6,
        'num_samples': 6_000,
        'num_segments': 4,
    })
    assert out['engine'] == 'python-levisim-baoab'
    assert len(out['f_kHz']) > 0
    assert np.all(np.isfinite(out['Sxx'])) and np.all(np.isfinite(out['Syy'])) and np.all(np.isfinite(out['Cxy']))
    assert max(out['Sxx']) < 1e-10  # bounded physical PSD, no Heun exponential blow-up

    with pytest.raises(ValueError, match='f_max_kHz'):
        run_tweezer_simulation({'f_min_kHz': 150.0, 'f_max_kHz': 150.0})

    status, _, _, _ = dispatch_request(
        'POST', '/api/tweezer/simulate',
        json.dumps({'f_min_kHz': 200.0, 'f_max_kHz': 100.0}).encode('utf-8'),
    )
    assert status == 400


def _simulation_arguments(params: dict) -> dict:
    """The arguments with which the endpoint starts its FreeSpaceSimulation, without the run"""
    class Started(Exception):
        """Raised in place of the run"""

    def start(**arguments):
        raise Started(arguments)

    with pytest.MonkeyPatch.context() as patch, pytest.raises(Started) as started:
        patch.setattr('levisim.simulation.FreeSpaceSimulation', start)
        run_tweezer_simulation(params)
    return started.value.args[0]


@pytest.mark.parametrize('settings, num_samples, spectra', [
    (dict(psi_deg=30.0), 60_000, ('Sxx', 'Syy', 'Cxy')),
    (dict(radius_nm=75.0, power_mW=650.0, photon_recoil=True, pressure_mbar=1e-7, gamma_fbx_kHz=10.0, gamma_fby_kHz=9.0), 30_000, ('Sxx', 'Syy')),
    (dict(radius_nm=95.0, photon_recoil=True, pressure_mbar=1e-7, gamma_fbx_kHz=10.0, gamma_fby_kHz=9.0, beta=0.0), 30_000, ('Sxx', 'Syy')),
], ids=['gas', 'recoil', 'recoil far from the focus'])
def test_server_simulation_scatters_about_the_theory_curves(settings, num_samples, spectra):
    """The dots of the Python run have the areas of the curves under them, also where the recoil heats, and the sign of Cxy"""
    settings = {**settings, 'detection_floor': 1e-32, 'f_min_kHz': 10.0, 'f_max_kHz': 400.0}
    runs = [run_tweezer_simulation({**settings, 'num_samples': num_samples, 'seed': seed}) for seed in (1, 2)]
    theory = compute_tweezer_spectra(settings)
    f = np.array(runs[0]['f_kHz'])
    for key in spectra:
        mean = np.mean([run[key] for run in runs], axis=0)
        if key == 'Cxy':   # it changes its sign between the lines: compare the shape
            curve = np.interp(f, theory['f_kHz'], theory[key])
            ratio = np.dot(mean, curve) / np.dot(curve, curve)
        else:
            ratio = np.sum(mean) * (f[1] - f[0]) / trapezoid(theory[key], theory['f_kHz'])
        assert ratio == pytest.approx(1.0, abs=0.25), key


def test_server_simulation_starts_in_the_stationary_state():
    """
    Weakly damped motion keeps the energy it starts with for 1/Γ. The states in which runs with different seeds start
    have the moments of the stationary motion about z_eq, with the correlation ∫ C_xy df of two almost equal frequencies.
    """
    settings = dict(wx0_um=1.0, wy0_um=1.004, gamma_fbx_kHz=0.5, gamma_fby_kHz=0.3, psi_deg=40.0, beta=2.0, radius_nm=90.0,
                    pressure_mbar=1e-6, photon_recoil=True, detection_floor=1e-32, f_min_kHz=50.0, f_max_kHz=300.0, num_points=2000)
    theory = compute_tweezer_spectra(settings)
    tel, m = theory['telemetry'], theory['telemetry']['mass_fg'] * 1e-18
    states = np.array([_simulation_arguments({**settings, 'seed': seed})['X0'] for seed in range(1500)])
    assert np.mean(states[:, 2]) == pytest.approx(tel['z_eq_nm'] * 1e-9, rel=2e-3, abs=0)
    covariance = np.cov(states.T)
    for i, axis in enumerate('xyz'):
        kT, Ω = kB * tel[f'T_eff_{axis}_K'], 2e3 * np.pi * tel[f'f{axis}_kHz']
        assert covariance[i, i] == pytest.approx(kT / (m * Ω**2), rel=0.12, abs=0), axis
        assert covariance[i + 3, i + 3] == pytest.approx(m * kT, rel=0.12, abs=0), axis
    correlation = trapezoid(theory['Cxy'], theory['f_kHz']) / np.sqrt(
        trapezoid(theory['Sxx'], theory['f_kHz']) * trapezoid(theory['Syy'], theory['f_kHz']))
    assert correlation == pytest.approx(0.263, abs=0.002)
    assert np.corrcoef(states.T)[0, 1] == pytest.approx(correlation, abs=0.08)


def test_server_simulation_resolves_a_stiff_trap():
    """At 803 kHz a step of 0.2 μs would put the line 4.8 % too high; the run takes shorter steps and lasts as long"""
    settings = dict(power_mW=1500.0, wx0_um=0.55, wy0_um=0.6, f_min_kHz=700.0, f_max_kHz=900.0)
    fx = compute_tweezer_spectra(settings)['telemetry']['fx_kHz']
    run = run_tweezer_simulation({**settings, 'num_samples': 10_000, 'num_segments': 4})
    f, S = np.array(run['f_kHz']), np.array(run['Sxx'])
    line = np.abs(f - f[np.argmax(S)]) < 6.0
    assert fx == pytest.approx(803.39, abs=0.01)
    assert np.sum((f * S)[line]) / np.sum(S[line]) == pytest.approx(fx, rel=0.004)
    assert run['duration_ms'] == pytest.approx(2.0, rel=1e-3)


@pytest.mark.parametrize('feedback_kHz, duration_ms', [(2.1, 12.0), (0.05, 80.0), (0.0, 80.0)])
def test_server_simulation_lasts_longer_when_the_damping_is_weak(feedback_kHz, duration_ms):
    """A run lasts 12 ms, or 80 ms (400 000 steps) where 12 ms are fewer than 30 damping times 1/Γ"""
    arguments = _simulation_arguments({'gamma_fbx_kHz': feedback_kHz})
    assert 1e3 * arguments['num_samples'] * arguments['Δt'] == pytest.approx(duration_ms, rel=1e-6)


def test_server_simulation_says_how_long_it_was():
    run = run_tweezer_simulation({'num_samples': 5_000})
    assert run['duration_ms'] == pytest.approx(1.0, rel=1e-3)
    assert run['damping_time_ms'] == pytest.approx(1e3 / (2 * np.pi * 2104.332), rel=1e-5)


def test_server_simulation_of_a_bead_that_leaves_the_trap():
    """At a radius of 120 nm the scattering force exceeds the gradient force: there is nothing to simulate"""
    status, _, body, _ = dispatch_request(
        'POST', '/api/tweezer/simulate', json.dumps({'photon_recoil': True, 'radius_nm': 120.0}).encode('utf-8'))
    assert status == 400
    assert 'pushes the bead out of the trap' in json.loads(body.decode('utf-8'))['error']


def test_do_post_rejects_bad_and_oversized_content_length():
    """HTTP handler returns 400 for invalid/negative Content-Length and 413 for oversized payloads."""
    import io
    from email.message import Message

    from levisim.web.server import MAX_REQUEST_BODY_BYTES, _make_handler_class

    handler_cls = _make_handler_class(STATIC_DIR)

    def invoke_post(content_length_value):
        h = object.__new__(handler_cls)
        h.path = '/api/tweezer/spectra'
        h.request_version = 'HTTP/1.1'
        h.requestline = 'POST /api/tweezer/spectra HTTP/1.1'
        h.client_address = ('127.0.0.1', 12345)
        headers = Message()
        headers['Content-Length'] = str(content_length_value)
        h.headers = headers
        h.rfile = io.BytesIO(b'{}')
        h.wfile = io.BytesIO()
        h.do_POST()
        raw = h.wfile.getvalue().decode('utf-8')
        status_line = raw.splitlines()[0]
        return int(status_line.split()[1])

    assert invoke_post('not-an-int') == 400
    assert invoke_post('-10') == 400
    assert invoke_post(MAX_REQUEST_BODY_BYTES + 1) == 413


def test_recorded_trace_has_the_trap_frequency_and_thermal_variance():
    """The JS exact discretisation reproduces Ω_x and k_B T_eff / (m Ω²) at any sample rate."""
    out = node_json(f'import * as P from {json.dumps(TWEEZER_JS.as_uri())};' + """
const KB = 1.380649e-23;
const out = {};
for (const fs of [500000, 1000000, 2000000]) {
  let ratio = 0;
  for (let k = 0; k < 8; k++) {
    const r = P.simulateFreeSpaceTraceJS({}, { duration_s: 0.04, fs_Hz: fs, seed: 31 + k });
    let v = 0; for (let i = 0; i < r.num_samples; i++) v += r.x[i] ** 2;
    ratio += v / r.num_samples / (KB * r.trap.TeffX / (r.trap.m * r.trap.Ox ** 2)) / 8;
  }
  out[fs] = ratio;
}
const r = P.simulateFreeSpaceTraceJS({}, { duration_s: 0.1, fs_Hz: 1000000, seed: 5 });
const est = P.estimateSpectralDensityJS(r.x, r.x, r.dt, { num_segments: 16, overlap: 0, window: 'rectangular',
  subtract_segment_mean: false, num_segments_to_average: 16, one_sided: true });
let im = 1; for (let i = 1; i < est.values_re.length; i++) if (est.values_re[i] > est.values_re[im]) im = i;
out.peak_kHz = est.freq_kHz[im]; out.fx_kHz = r.trap.Ox / 2 / Math.PI / 1e3; out.df_kHz = est.df_Hz / 1e3;
const a = P.createFreeSpaceTraceRecorder({}, { duration_s: 0.01, fs_Hz: 1000000, seed: 9 });
const b = P.createFreeSpaceTraceRecorder({}, { duration_s: 0.01, fs_Hz: 1000000, seed: 9 });
a.step(a.num_samples); while (!b.done) b.step(777);
out.chunked_equal = a.x.every((v, i) => v === b.x[i]) && b.count === b.num_samples;
console.log(JSON.stringify(out));
""")
    for fs in ('500000', '1000000', '2000000'):
        assert out[fs] == pytest.approx(1.0, abs=0.15), (fs, out[fs])
    assert abs(out['peak_kHz'] - out['fx_kHz']) <= max(4 * out['df_kHz'], 0.005 * out['fx_kHz'])
    assert out['chunked_equal']


@pytest.mark.parametrize('settings', [
    dict(psi_deg=30.0, detection_floor=1e-23),
    dict(psi_deg=-40.0, radius_nm=80.0, photon_recoil=True, pressure_mbar=1e-7, beta=1.5),
], ids=['gas', 'recoil'])
def test_recorded_spectra_follow_the_theory_curves(settings):
    """
    The estimates of the recorded trace lie on the drawn curves: height and width of the lines, sign and size of the
    cross-spectrum, recoil heating (half of the temperature of x and a third of y's), and in the wing (60-110 kHz) the
    detection floor, which is 4 to 23 times the motion there
    """
    theory = compute_tweezer_spectra({**settings, 'f_min_kHz': 20.0, 'f_max_kHz': 300.0, 'num_points': 2000})
    trace = node_json(f"""
    import * as P from {json.dumps(TWEEZER_JS.as_uri())};
    const runs = 16, mean = {{}};
    const add = (key, values, sign = 1) => {{ mean[key] = values.map((v, i) => (mean[key] ? mean[key][i] : 0) + sign * v / runs); }};
    for (let k = 0; k < runs; k++) {{
      const r = P.simulateFreeSpaceTraceJS({json.dumps(settings)}, {{ duration_s: 0.04, fs_Hz: 1e6, seed: 100 + 17 * k }});
      const estimate = (a, b) => P.estimateSpectralDensityJS(a, b, r.dt, {{ num_segments: 16, window: 'hann' }});
      const [xx, yy, xy] = [estimate(r.x, r.x), estimate(r.y, r.y), estimate(r.x, r.y)];
      mean.f_kHz = xx.freq_kHz;
      add('Sxx', xx.values_re); add('Syy', yy.values_re); add('Cxy', xy.values_re); add('Qxy', xy.values_im, -1);   // Sxy = Cxy - i Qxy
    }}
    console.log(JSON.stringify(mean));
    """)
    f = np.array(trace['f_kHz'])
    lines, wing = (f > 120) & (f < 220), (f > 60) & (f < 110)
    curves = {key: np.interp(f, theory['f_kHz'], theory[key]) for key in ('Sxx', 'Syy', 'Cxy', 'Qxy')}
    curves['Sxy'], trace['Sxy'] = curves['Cxy'] - 1j * curves['Qxy'], np.array(trace['Cxy']) - 1j * np.array(trace['Qxy'])
    for key, scatter in (('Sxx', 0.1), ('Syy', 0.1), ('Sxy', 0.25)):
        curve, dots = curves[key], np.array(trace[key])
        assert np.vdot(curve[lines], dots[lines]) / np.vdot(curve[lines], curve[lines]) == pytest.approx(1.0, abs=scatter), key
        if key != 'Sxy':
            assert np.mean(dots[wing]) / np.mean(curve[wing]) == pytest.approx(1.0, abs=0.05), key


@pytest.mark.parametrize('overlap, window, correlations', [
    (0.0, 'hann', []),
    (0.5, 'rectangular', [1 / 2]),
    (0.5, 'hann', [1 / 6]),
    (0.75, 'hann', [0.65916, 1 / 6, 0.0075]),
])
def test_periodogram_counts_overlapping_data_once(overlap, window, correlations):
    """
    100 ms of white noise in 16 segments, overlapping or not, cover 100 ms, and give the bins the scatter of K_eff
    independent segments: K / [1 + 2 Σ_j (1 - j/K) c_j²], with the correlations c_j of a window and its shifted copies
    """
    noise = np.random.default_rng(3).standard_normal(100_000)
    script = f"""
    import {{ estimateSpectralDensityJS }} from {json.dumps(TWEEZER_JS.as_uri())};
    const x = Float64Array.from(JSON.parse(await new Promise(r => {{ let s = ''; process.stdin.on('data', c => s += c); process.stdin.on('end', () => r(s)); }})));
    console.log(JSON.stringify(estimateSpectralDensityJS(x, x, 1e-6, {{ num_segments: 16, overlap: {overlap}, window: '{window}' }})));
    """
    est = json.loads(run_node('--input-type=module', '-e', script, input=json.dumps(noise.tolist())).stdout)
    K = est['num_segments_to_average']
    assert est['averaging_time_ms'] == pytest.approx(100.0, rel=1e-3)
    assert est['measurement_bandwidth_Hz'] == pytest.approx(10.0, rel=1e-3)
    K_eff = K / (1 + 2 * sum((1 - j / K) * c_j**2 for j, c_j in enumerate(correlations, start=1)))
    assert est['effective_averages'] == pytest.approx(K_eff, rel=1e-3)
    bins = np.array(est['values_re'][5:-5]) / 2e-6   # the one-sided density of unit white noise is 2Δt
    assert np.mean(bins) == pytest.approx(1.0, abs=0.02)
    assert 1 / np.var(bins) == pytest.approx(K_eff, rel=0.12)


def test_dots_of_a_long_estimate_keep_the_lines():
    """
    0.5 s in one segment has 105 000 bins of 2 Hz in the window. About 300 dots stand for them: they reach the highest bins
    of a line of 54 Hz and keep the level of the wings, where each dot is an average (not a maximum) of its bins
    """
    f = np.arange(0.0, 250.0, 0.002)
    line = lambda f0: 0.027**2 / ((f - f0) ** 2 + 0.027**2) + 1e-5   # noqa: E731
    noise = np.random.default_rng(4).exponential(size=(2, len(f)))
    estimate = dict(f_kHz=f.tolist(), Sxx=(line(156.3401) * noise[0]).tolist(), Syy=(line(135.8) * noise[1]).tolist(), Cxy=np.sign(f - 150).tolist())
    script = f"""
    import {{ thinnedEstimate }} from {json.dumps(TWEEZER_JS.as_uri())};
    const estimate = JSON.parse(await new Promise(r => {{ let s = ''; process.stdin.on('data', c => s += c); process.stdin.on('end', () => r(s)); }}));
    console.log(JSON.stringify(thinnedEstimate(estimate, [156.3401, 135.8], 10, 220)));
    """
    dots = json.loads(run_node('--input-type=module', '-e', script, input=json.dumps(estimate)).stdout)
    x = np.array(dots['f_kHz'])
    assert 200 < len(x) < 360 and x[0] >= 10.0 and x[-1] <= 220.0 and np.all(np.diff(x) > 0)
    for key, f0 in (('Sxx', 156.3401), ('Syy', 135.8)):
        y, bins = np.array(dots[key]), np.array(estimate[key])
        assert y.max() > 0.8 * bins[np.abs(f - f0) < 0.01].max()
        wing = np.abs(x - f0) > 15.0
        assert np.mean(y[wing] / np.interp(x[wing], f, line(f0))) == pytest.approx(1.0, abs=0.05)
        # and the dots follow the flanks of the line from half a line width to twenty
        flank = (np.abs(x - f0) > 0.027) & (np.abs(x - f0) < 1.0)
        assert flank.sum() > 25
        assert np.mean(y[flank] / np.interp(x[flank], f, line(f0))) == pytest.approx(1.0, abs=0.2)
    np.testing.assert_allclose(np.array(dots['Cxy'])[np.abs(x - 150) > 2], np.sign(x[np.abs(x - 150) > 2] - 150))


def test_live_trace_is_finite_with_the_thermal_rms():
    """The lab's live trace is the recorder's exact stepper: finite, with rms √(k_B T_eff / m Ω²),
    also above f_x = 159 kHz (560 mW), where the old symplectic-Euler live stepper went to NaN."""
    out = node_json(f'import * as P from {json.dumps(TWEEZER_JS.as_uri())};' + """
const KB = 1.380649e-23;
const out = {};
const live = P.createFreeSpaceLiveTrace({ seed: 7 });
for (const power of [485, 560]) {
  const params = { ...P.DEFAULT_TWEEZER_PARAMS, power_mW: power };
  const tr = P.buildTrapPhysics(params);
  let v = 0, n = 0, finite = true;
  for (let k = 0; k < 800; k++) {
    live.step(params, 200);
    for (const x of live.x_nm.slice(-200)) { v += x * x; n += 1; finite = finite && Number.isFinite(x); }
  }
  const sigma_nm = Math.sqrt(KB * tr.TeffX / (tr.m * tr.Ox ** 2)) / P.NM;
  out[power] = { finite, ratio: Math.sqrt(v / n) / sigma_nm, fx_kHz: tr.Ox / 2 / Math.PI / 1e3, len: live.x_nm.length };
}
console.log(JSON.stringify(out));
""")
    assert out['560']['fx_kHz'] > 159.2
    for power in ('485', '560'):
        assert out[power]['finite'] and out[power]['len'] == 400
        assert out[power]['ratio'] == pytest.approx(1.0, abs=0.1), (power, out[power])


def test_tweezer_quadratic_zeq_blowout_and_sql_recoil_parity():
    """JS solves exact quadratic z_eq (incl. two-root window & blowout) and matches 1-sided SQL + |alpha_eff|^2 recoil."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    from levisim.core.units import mW, nm, μm
    from levisim.physics.bead import Bead
    from levisim.physics.trap import Trap
    from levisim.physics.tweezer import Tweezer

    # 1. Two-root window where F(0)>0 and F(zR)>0 (w0=0.45 um, r=170 nm, eps_r=1.98): exact root u1 ≈ 0.7513 zR
    tight = {'wx0_um': 0.45, 'wy0_um': 0.45, 'radius_nm': 170.0, 'eps_r': 1.98, 'photon_recoil': True, 'num_points': 48}
    js_tight = _run_js_tweezer(tight)
    zR_nm = (np.pi * 0.45 ** 2 / 1.064) * 1e3
    assert js_tight['telemetry']['trapped'] is True
    assert js_tight['telemetry']['z_eq_nm'] / zR_nm == pytest.approx(0.7513, rel=2e-3)

    # 2. Past radiation-pressure blowout (r=120 nm at default waist): cleanly reports untrapped/escaped
    blowout = {'radius_nm': 120.0, 'power_mW': 1500.0, 'photon_recoil': True, 'num_points': 48}
    js_blow = _run_js_tweezer(blowout)
    assert js_blow['telemetry']['trapped'] is False
    assert js_blow['telemetry']['z_eq_nm'] is None
    assert js_blow['telemetry']['fz_kHz'] == 0.0
    assert np.all(np.isfinite(js_blow['Sxx']))

    # 3. One-sided S_imp_sql_x = x_zpf^2 / (2 * rec_x) and |alpha_eff|^2 recoil match core Trap at r=95 nm
    rec_params = {'radius_nm': 95.0, 'power_mW': 650.0, 'photon_recoil': True, 'num_points': 64}
    py_rec = compute_tweezer_spectra(rec_params)
    js_rec = _run_js_tweezer(rec_params)
    tw = Tweezer(Power=650.0 * mW, λ=1064.0 * nm, wx0=0.9276 * μm, wy0=1.0679 * μm)
    trap_core = Trap(tweezer=tw, bead=Bead(r=95.0 * nm, ρ=1850.0, λ=1064.0 * nm, εr=1.98), photon_recoil=True)
    rec_x_core = float(trap_core.photon_recoil_heating_rates['x'])
    sql_core = float(trap_core.x_zpf ** 2 / (2.0 * rec_x_core))
    assert py_rec['telemetry']['S_imp_sql_x'] == pytest.approx(sql_core, rel=1e-9, abs=0)
    assert js_rec['telemetry']['S_imp_sql_x'] == pytest.approx(sql_core, rel=1e-6, abs=0)
    assert js_rec['telemetry']['recoil_x_kHz'] == pytest.approx(py_rec['telemetry']['recoil_x_kHz'], rel=1e-6)


@pytest.mark.parametrize('one_sided', [True, False])
def test_js_sde_odd_segment_length_matches_python(one_sided):
    """estimateSpectralDensityJS matches SpectralDensityEstimate for odd segment lengths (1-sided & 2-sided)."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')
    from types import SimpleNamespace
    from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate

    rng = np.random.default_rng(42)
    N = 501  # 3 segments of odd length 167
    dt = 1e-6
    x = rng.standard_normal(N)
    src = SimpleNamespace(
        Δt=dt, num_samples=N, time_length=N * dt, time_array=np.arange(N) * dt,
        traces={'x': SimpleNamespace(values=x, axis='x')},
    )
    py_est = SpectralDensityEstimate(src, 'xx', num_segments=3, window='rectangular', one_sided=one_sided, fit=False)

    script = (
        f"import {{ estimateSpectralDensityJS }} from {json.dumps(TWEEZER_JS.as_uri())};\n"
        f"const x = Float64Array.from({json.dumps(x.tolist())});\n"
        f"const out = estimateSpectralDensityJS(x, x, {dt}, {{ num_segments: 3, window: 'rectangular', one_sided: {json.dumps(one_sided)} }});\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    js_est = node_json(script)

    assert len(js_est['freq_Hz']) == len(py_est.freq_range)
    assert np.allclose(js_est['freq_Hz'], py_est.freq_range, rtol=1e-12, atol=1e-12)
    assert np.allclose(js_est['values_re'], np.real(py_est.values), rtol=1e-12, atol=1e-30)


def test_web_server_exports_mime_and_no_nan_json():
    """web/__init__.py and server.py export all lab functions, include .webp MIME, and forbid NaN in JSON."""
    import levisim.web as web
    import levisim.web.server as srv

    expected = {
        'compute_tweezer_spectra', 'compute_cavity_spectra', 'compute_paul_spectra',
        'compute_magnetic_spectra', 'compute_two_tone_state', 'compute_dark_focus_state',
        'run_tweezer_simulation', 'dispatch_request', 'create_server', 'serve', 'main', 'STATIC_DIR',
    }
    assert expected.issubset(set(srv.__all__))
    assert expected.issubset(set(web.__all__))
    assert srv.MIME_OVERRIDES['.webp'] == 'image/webp'

    # Static .webp landing asset serves with image/webp
    status, ctype, _, _ = dispatch_request('GET', '/landing/free_space_tweezer.webp')
    assert status == 200 and ctype == 'image/webp'

    # Confirm allow_nan=False is enforced in server JSON serializers
    src_text = (STATIC_DIR.parent / 'server.py').read_text(encoding='utf-8')
    assert src_text.count('allow_nan=False') >= 2


def test_free_space_app_ui_guards_periodogram_and_two_sided_scaling():
    """Regression coverage for A-02 UI guard, B-02, B-03, and B-20 in free_space_tweezer/app.js."""
    src = (STATIC_DIR / 'free_space_tweezer' / 'app.js').read_text(encoding='utf-8')
    # A-02 UI: disables record button when untrapped and guards traceSigma_nm
    assert 'Cannot record: particle is untrapped (blowout)' in src
    assert '!(tr.Ox > 0) || !(tr.Oy > 0)' in src
    # B-02: preserves sdeState.estimateOverlay across Python responses, updates lastSpectra, clears stale overlays
    assert 'function resolveSimDots(' in src
    assert 'lastSpectra = pySpectra;' in src
    assert 'function clearStaleOverlays(' in src
    assert 'sdeState.estimateOverlay = null;' in src
    # B-03: scales theory curves & floor by 0.5 and switches title to (two-sided) when one_sided === false
    assert 'sdeState.one_sided === false' in src
    assert "twoSided ? 'two-sided' : 'one-sided'" in src
    assert 'twoSided ? p.detection_floor * 0.5 : p.detection_floor' in src
    # B-20: cross panel reuses dynamic simLbl instead of hardcoded 'simulated Cxy'
    assert "'simulated Cxy'" not in src
    assert '`${simLbl} Cxy`' in src


def test_tweezer_blowout_no_crash_recoil_diffusion_and_step_rounding():
    """Blowout returns trapped=False without HTTP 400 or JS hang; photon_recoil adds Tweezer.noise; step matches banker's round."""
    if NODE is None:
        pytest.skip('Node.js not available in test environment')

    # A-12: server.py returns valid trapped=False payload on radiation-pressure blowout (no HTTP 400)
    blow = {'photon_recoil': True, 'radius_nm': 120.0, 'num_points': 48}
    status, _, body, _ = dispatch_request('POST', '/api/tweezer/spectra', json.dumps(blow).encode('utf-8'))
    assert status == 200
    py_blow = json.loads(body.decode('utf-8'))
    js_blow = _run_js_tweezer(blow)
    assert py_blow['telemetry']['trapped'] is False and js_blow['telemetry']['trapped'] is False
    assert py_blow['telemetry']['z_eq_nm'] is None and js_blow['telemetry']['z_eq_nm'] is None
    assert np.allclose(py_blow['Sxx'], js_blow['Sxx'], rtol=1e-12, atol=0)

    # A-02 JS: createFreeSpaceTraceRecorder terminates immediately on blowout (no matExp(Infinity) hang)
    rec_script = (
        f"import {{ createFreeSpaceTraceRecorder }} from {json.dumps(TWEEZER_JS.as_uri())};\n"
        "const r = createFreeSpaceTraceRecorder({photon_recoil:true, radius_nm:150, wx0_um:1.45, wy0_um:1.45}, {duration_s:0.001, fs_Hz:100000});\n"
        "r.step(r.num_samples);\n"
        "process.stdout.write(JSON.stringify({trapped: r.trap.trapped, done: r.done, count: r.count}));\n"
    )
    rec_out = node_json(rec_script)
    assert rec_out['trapped'] is False and rec_out['done'] is True

    # A-28: photon_recoil=True includes Tweezer.noise(bead) momentum diffusion at UHV (both JS & Python)
    uhv_off = {'pressure_mbar': 1e-9, 'gamma_fbx_kHz': 0.5, 'gamma_fby_kHz': 0.5, 'gamma_fbz_kHz': 0.1, 'beta': 0.0, 'photon_recoil': False, 'num_points': 64}
    uhv_on = {**uhv_off, 'photon_recoil': True}
    py_off = compute_tweezer_spectra(uhv_off)
    py_on = compute_tweezer_spectra(uhv_on)
    js_on = _run_js_tweezer(uhv_on)
    assert py_on['telemetry']['T_eff_x_K'] > 50.0 * py_off['telemetry']['T_eff_x_K']
    assert js_on['telemetry']['T_eff_x_K'] == pytest.approx(py_on['telemetry']['T_eff_x_K'], rel=1e-6)
    assert js_on['telemetry']['T_eff_z_K'] == pytest.approx(py_on['telemetry']['T_eff_z_K'], rel=1e-6)
    assert np.allclose(js_on['Szz'], py_on['Szz'], rtol=1e-6, atol=0)

    # A-38: banker's rounding on segment step at overlap=0.5, segLen=4k+1 (N=1995, segLen=665 -> step=332 -> 5 segs)
    from types import SimpleNamespace
    from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate

    N = 1995
    x = np.sin(np.linspace(0.0, 20.0, N))
    src = SimpleNamespace(Δt=1e-6, num_samples=N, time_length=N * 1e-6, time_array=np.arange(N) * 1e-6,
                          traces={'x': SimpleNamespace(values=x, axis='x')})
    py_sde = SpectralDensityEstimate(src, 'xx', num_segments=3, overlap=0.5, window='hann', fit=False)
    step_script = (
        f"import {{ estimateSpectralDensityJS }} from {json.dumps(TWEEZER_JS.as_uri())};\n"
        f"const x = Float64Array.from({json.dumps(x.tolist())});\n"
        "const out = estimateSpectralDensityJS(x, x, 1e-6, {num_segments: 3, overlap: 0.5, window: 'hann'});\n"
        "process.stdout.write(JSON.stringify({num_segments: out.num_segments}));\n"
    )
    js_sde = node_json(step_script)
    assert js_sde['num_segments'] == py_sde.num_segments == 5


def test_warning_light_pulses_while_the_particle_is_not_trapped():
    """The lamp of the sign is red and pulses with the clock of the scene, through the lab's own animation loop"""
    import web_scene_harness as harness
    if not harness.available():
        pytest.skip('node or the three package not available')
    out = harness.run('free_space_tweezer', """
        let now = 0;
        Object.defineProperty(globalThis, 'performance', { value: { now: () => now }, configurable: true });
        app.warningSign.traverse(o => { if (o.isPointLight) out.lamp = o; });
        const lamp = out.lamp; delete out.lamp;
        app.currentTelemetry = { trapped: false }; app.currentParams = null;
        out.intensity = [];
        for (now of [5000, 5200, 5400, 5600]) { app._animate(); out.intensity.push(lamp.intensity); }
        out.colour = lamp.color.getHex();
    """)
    assert out['colour'] == 0xff2a36
    assert np.ptp(out['intensity']) > 1 and len({round(value, 6) for value in out['intensity']}) == 4
