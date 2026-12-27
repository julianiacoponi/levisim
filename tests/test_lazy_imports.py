"""
`import levisim` and building a MultiTrap do not import sympy or scipy.signal

sympy (about 1 s) is only needed to generate hybridisation power series with sympy permutations
(hybridisation.symmetric_group_with_min_fixed_points), and scipy.signal (about 0.5 s) only for
core.utils.apply_filter and SpectralDensityEstimate.make_window; both are imported inside them.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CODE = """
import sys
import numpy as np
import levisim
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.enums import QuantumLinearTheoryMethod
mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, ω_range=np.linspace(1e5, 1e6, 5))
mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.ANALYTIC_CAVITY_OUTPUT)
print(sorted(name for name in ('sympy', 'scipy.signal') if name in sys.modules))
"""


def test_import_and_multitrap_build_do_not_load_sympy_or_scipy_signal():
    env = {**os.environ, 'PYTHONPATH': str(REPO_ROOT), 'LEVISIM_LOG_FILE': '0'}
    result = subprocess.run([sys.executable, '-c', CODE], capture_output=True, text=True, env=env, cwd=REPO_ROOT, check=True)
    assert result.stdout.strip().splitlines()[-1] == '[]'


def test_lazily_imported_helpers_still_work():
    import numpy as np
    from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
    from levisim.core.utils import apply_filter
    from levisim.multiphysics.hybridisation import symmetric_group_with_min_fixed_points

    window = SpectralDensityEstimate.make_window('hann', 64)
    assert abs(np.mean(window**2) - 1) < 1e-12
    t = np.arange(4096) / 1e6
    filtered = apply_filter(np.sin(2*np.pi*150e3*t), 0.5e6, 150e3, 'butter', 20e3, plot=False)
    assert filtered.shape == t.shape
    assert len(list(symmetric_group_with_min_fixed_points(4, 0))) == 24


# ==========================================================================================
# Package de-bloat, vectorised solvers, and toy/physical parameter round-trips
# ==========================================================================================

import numpy as np
import pytest
import scipy.integrate as integrate

import levisim
from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.analysis.spectral_density_theory import SpectralDensityTheory
from levisim.core.constants import μ0, π
from levisim.core.logger import configure_logging, current_log_file, logger
from levisim.core.units import Hz, degrees, kHz, mbar, mm, mW, nm, μm
from levisim.core.warnings import LevisimWarning
from levisim.data.experiment import Experiment
from levisim.data.trace import Trace, TracePair
from levisim.multiphysics.enums.quantum_linear_theory_method import QuantumLinearTheoryMethod as QLT
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.utils.animations import display_gif
from levisim.multiphysics.utils.shelf import (
    DEFAULT_cavity_kwargs,
    DEFAULT_gas_kwargs,
    OFF_NODE_toy_params_pairs,
)
from levisim.physics.bead import Bead
from levisim.physics.cavity import Cavity
from levisim.physics.fields.electric import PaulTrap
from levisim.physics.fields.magnetic_sources import CoilPair
from levisim.physics.focussing_optics import FocussingOptics
from levisim.physics.gas import Gas
from levisim.physics.kick import Kick
from levisim.physics.particle import Sphere
from levisim.physics.trap import Trap
from levisim.physics.shapes import Ellipsoid
from levisim.physics.tabulated import TabulatedParticle
from levisim.physics.tweezer import Tweezer
from levisim.simulation.backends import (
    MIN_THREADED_WORK,
    ThreadingPlan,
    choose_threading,
    numba_available,
)
from levisim.simulation.base import StochasticSimulation
from levisim.simulation.free_space import FreeSpaceSimulation

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_fresh_python(script: str, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith('LEVISIM_')}
    env['PYTHONPATH'] = os.pathsep.join(p for p in (str(REPO_ROOT), env.get('PYTHONPATH')) if p)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, '-B', '-c', script],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


# --------------------------------------------------------------------------------------------------
# 1. Lazy import latency, zero heavy eager imports, curated exports, cycle-free layers
# --------------------------------------------------------------------------------------------------
def test_lazy_import_is_fast_and_loads_no_heavy_deps():
    script = (
        'import sys, time\n'
        't0 = time.perf_counter()\n'
        'import levisim\n'
        'dt_ms = (time.perf_counter() - t0) * 1000\n'
        'loaded = [m for m in ("matplotlib", "elasticsearch", "cv2", "scipy", "numpy", "loguru") if m in sys.modules]\n'
        'print(f"MS={dt_ms:.2f}")\n'
        'print("LOADED=" + ",".join(loaded))\n'
        'print("AIR_PRESSURE=" + str(hasattr(levisim, "air_pressure")))\n'
    )
    res = _run_fresh_python(script)
    assert res.returncode == 0, res.stderr[-2000:]
    lines = dict(line.split('=', 1) for line in res.stdout.splitlines() if '=' in line)
    assert float(lines['MS']) < 250.0, f"import levisim too slow: {lines['MS']} ms"
    assert lines['LOADED'] == '', f"Unexpected eager imports: {lines['LOADED']}"
    assert lines['AIR_PRESSURE'] == 'False'


def test_curated_v1_exports_and_no_bloat_modules():
    for name in (
        'MeissnerImagePlane', 'NonlinearCavityModel', 'output_modes', 'quadrature_squeezing',
        'mie', 'materials', 'rotation', 'gas_damping', 'coherent_scattering',
        'display_gif', 'configure_logging', 'ΩModel', 'MultiTrap', 'Trap',
    ):
        assert name in levisim.__all__
        assert hasattr(levisim, name)

    # Mutable animation Parameter objects must not leak into top-level levisim
    for leaked in ('air_pressure', 'cavity_detuning', 'homodyne_angle', 'air_temperature'):
        assert leaked not in levisim.__all__
        assert not hasattr(levisim, leaked)

    # Personal paths and deleted bloat modules are gone
    import levisim.core.utils as core_utils
    assert not hasattr(core_utils, 'DIRECTED_FORCE_DATA_PATH_ROOT')
    assert not hasattr(core_utils, 'KICKS_DATA_PATH_ROOT')
    assert not hasattr(core_utils, 'kick_data_path')


def test_layer_cycles_are_broken():
    script = (
        'import sys\n'
        'import levisim.core\n'
        'assert "levisim.physics" not in sys.modules, "core imported physics!"\n'
        'assert "matplotlib" not in sys.modules, "core imported matplotlib!"\n'
        'import levisim.data.trace\n'
        'assert "levisim.simulation" not in sys.modules, "data.trace imported simulation!"\n'
        'from levisim.physics.trap import Trap\n'
        't = Trap()\n'
        'assert "levisim.analysis" not in sys.modules, "Trap() eagerly imported analysis!"\n'
        'print("CYCLES_BROKEN_OK")\n'
    )
    res = _run_fresh_python(script)
    assert res.returncode == 0, res.stderr[-2000:]
    assert 'CYCLES_BROKEN_OK' in res.stdout


# --------------------------------------------------------------------------------------------------
# 2. Strict unknown-kwarg TypeError validation across the **kwargs constructors
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('call', [
    lambda: Cavity(finesse=10_000, w0=50*μm, length=1e-2),
    lambda: Trap(bogus_kwarg=123),
    lambda: Bead(radius=50*nm),
    lambda: Tweezer(power=0.5),
    lambda: Gas(pressure=1e-3*mbar),
    lambda: Kick(angle=0.5),
    lambda: MultiTrap(cavity=Cavity(), traps=[Trap()]),
    lambda: FreeSpaceSimulation(trap=Trap(), num_steps=16),
    lambda: StochasticSimulation(num_steps=16),
    lambda: SpectralDensityTheory(1e-18, 1e5, 1e5, 1e4, 1.0, 1.0, 1.0, 1e-20, 0.0, 0.0, bad_opt=True),
    lambda: FocussingOptics(wavelength=1064*nm),
    lambda: SpectralDensityEstimate(TracePair(Trace(np.arange(8.0), 0, 8, 1, 'x', 'm', None)), 'xx', num_segments=1, widow='hann'),
    lambda: Experiment('run.mat', V_per_m={'x': 1e6}),
])
def test_unknown_kwargs_raise_type_error(call):
    with pytest.raises(TypeError, match='unexpected keyword argument'):
        call()


# --------------------------------------------------------------------------------------------------
# 3. display_gif helper & configure_logging
# --------------------------------------------------------------------------------------------------
def test_display_gif_renders_valid_gif_image():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(2, 2))
    (line,) = ax.plot([0, 1], [0, 0])
    anim = FuncAnimation(fig, lambda i: (line.set_ydata([0, i]),), frames=3, interval=100)
    result = display_gif(anim, fps=10, dpi=50)
    data = result.data if hasattr(result, 'data') else result
    assert isinstance(data, (bytes, bytearray))
    assert data[:6] in (b'GIF87a', b'GIF89a')
    assert len(data) > 100


def test_configure_logging_json_and_file(tmp_path):
    log_path = tmp_path / 'structured_test.jsonl'
    try:
        cfg = configure_logging(level='WARNING', file=log_path, json=True)
        assert cfg['level'] == 'WARNING'
        assert cfg['file'] == log_path
        assert current_log_file() == log_path
        logger.info('structured-test-entry')
        content = log_path.read_text(encoding='utf-8')
        assert 'structured-test-entry' in content
    finally:
        configure_logging(level='WARNING', file=None)


# --------------------------------------------------------------------------------------------------
# 4. Vectorized QLT solvers, Trap stiffness cache, FocussingOptics, threading floor, Numba BAOAB
# --------------------------------------------------------------------------------------------------
def test_vectorized_qlt_methods_agree_to_machine_precision():
    ω_range = np.linspace(260, 320, 61) * kHz
    mt = MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        ω_range=ω_range,
        gas_kwargs=DEFAULT_gas_kwargs,
        cavity_kwargs=DEFAULT_cavity_kwargs,
        toy_params=OFF_NODE_toy_params_pairs,
        load_in_power_series=True,
    )
    hom_lam, het_lam = mt.homodyne_and_heterodyne_spectra(QLT.LINEAR_AMPLIFIER_MODEL)
    psd_lam, _ = mt.all_position_power_spectra(QLT.LINEAR_AMPLIFIER_MODEL)

    for method in (
        QLT.HYBRID_LINEAR_AMPLIFIER_MODEL,
        QLT.NUMERICAL_HYBRIDISATION,
        QLT.POWER_SERIES_HYBRIDISATION,
        QLT.ANALYTIC_INSIDE_CAVITY,
        QLT.ANALYTIC_CAVITY_OUTPUT,
    ):
        hom, het = mt.homodyne_and_heterodyne_spectra(method)
        psd, _ = mt.all_position_power_spectra(method)
        np.testing.assert_allclose(hom, hom_lam, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(het, het_lam, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(psd, psd_lam, rtol=1e-11, atol=1e-12)

    psd_tnt, _ = mt.all_position_power_spectra(QLT.TNT_LINEAR_AMPLIFIER_MODEL)
    np.testing.assert_allclose(psd_tnt, psd_lam, rtol=1e-12, atol=1e-12)


def test_trap_stiffness_cache_invalidates_on_mutations():
    tw = Tweezer()
    trap = Trap(tweezer=tw)
    K1 = trap.stiffness_tensor
    # Accessing info_str & Ωj uses the cache without changing K
    _ = trap.info_str
    np.testing.assert_array_equal(trap.stiffness_tensor, K1)
    # In-place mutation of tweezer power must invalidate cache
    tw.Power *= 4.0
    K2 = trap.stiffness_tensor
    np.testing.assert_allclose(K2, 4.0 * K1, rtol=1e-14)


def test_trap_frequencies_follow_in_place_edits_of_any_element_or_bead_attribute():
    """The stiffness cache is keyed on state versions, not a hand-picked list of attributes (#171)"""
    from levisim.physics.fields.elements import HarmonicPotential
    from levisim.physics.fields.magnetic import MagneticTrap
    from levisim.physics.fields.magnetic_sources import CurrentLoop, FieldSum
    from levisim.physics.materials import DIAMOND

    def fresh(trap):
        return Trap(bead=trap.bead, fields=list(trap.fields)).Ωx

    # PaulTrap.r0 was not in the key: Ω ∝ 1/r0²
    p = Sphere(charge=1000)
    pt = PaulTrap(V_rf=7.5, Ω_rf=2*π*20e3, r0=1e-3)
    t = Trap(bead=p, fields=[pt])
    Ω_before = t.Ωx
    pt.r0 = 0.5e-3
    assert t.Ωx == fresh(t) == pytest.approx(4 * Ω_before, rel=1e-9)
    assert t.Ωx == pytest.approx(p.q * 7.5 / (np.sqrt(2) * p.m * 2*π*20e3 * 0.5e-3**2), rel=1e-12)

    # a HarmonicPotential's stiffness
    hp = HarmonicPotential(stiffness=1e-6)
    t = Trap(bead=Sphere(), fields=[hp])
    Ω_before = t.Ωx
    hp.K = 4e-6 * np.eye(3)
    assert t.Ωx == fresh(t) == pytest.approx(2 * Ω_before, rel=1e-12)

    # a parameter of a field source held by a FieldSum held by a MagneticTrap
    loop = CurrentLoop(radius=1e-3, current=50.0)
    bead = Sphere(r=10*μm, material=DIAMOND)
    t = Trap(bead=bead, fields=[MagneticTrap(FieldSum([loop]))])
    K_before = t.stiffness_tensor
    # at the centre of the loop B = μ0 I/2a and B″ = -3B/a², so k_zz = 3 V χ B²/(μ0 a²)
    B = μ0 * 50.0 / (2 * 1e-3)
    χ = DIAMOND.χ_m / (1 + DIAMOND.χ_m / 3)
    assert K_before[2, 2] == pytest.approx(3 * bead.V * χ * B**2 / (μ0 * 1e-3**2), rel=1e-8, abs=0)
    assert K_before[2, 2] < 0  # |B| is largest there along z: a diamagnet is pushed off along the axis
    loop.current = 100.0
    np.testing.assert_allclose(t.stiffness_tensor, 4 * K_before, rtol=1e-9)

    # the bead's material (a Material is immutable, so it is replaced)
    tw = Tweezer()
    bead = Sphere()
    t = Trap(bead=bead, fields=[tw])
    K_before = t.stiffness_tensor
    bead.material = DIAMOND
    assert not np.allclose(t.stiffness_tensor, K_before, atol=0)
    np.testing.assert_array_equal(t.stiffness_tensor, Trap(bead=bead, fields=[tw]).stiffness_tensor)


def test_focussing_optics_gauss_legendre_matches_scipy_quad():
    fo = FocussingOptics()
    for ρ, z in [(0.0, 0.0), (0.4*μm, 0.7*μm), (2.5*μm, 4.0*μm)]:
        for n, fn in [(0, fo.I00), (1, fo.I01), (2, fo.I02)]:
            re = integrate.quad(lambda th: np.real(fo._I0n_integrand(n, ρ, z, th)), 0, fo.θ_max, epsabs=1e-14, epsrel=1e-13)[0]
            im = integrate.quad(lambda th: np.imag(fo._I0n_integrand(n, ρ, z, th)), 0, fo.θ_max, epsabs=1e-14, epsrel=1e-13)[0]
            assert abs(fn(ρ, z) - (re + 1j * im)) < 1e-13

    # Vectorized 2D evaluation works directly without np.vectorize
    grid = np.linspace(-0.5*μm, 0.5*μm, 5)
    X, Y = np.meshgrid(grid, grid)
    I_grid = fo.I_focus(X, Y, 0.0)
    S_grid = fo.S_focus(X, Y, 0.0)
    assert I_grid.shape == (5, 5)
    assert S_grid.shape == (5, 5, 3)


def test_spectral_density_estimate_defaults_to_keep_segments_false():
    sim = FreeSpaceSimulation(trap=Trap(β=0.0), num_samples=2048, seed=11, backend='numpy')
    est = SpectralDensityEstimate(sim, 'xx', num_segments=8, fit=False)
    assert est.fft_per_segment_A is None
    assert est.SDs_per_segment is None
    est_kept = SpectralDensityEstimate(sim, 'xx', num_segments=8, fit=False, keep_segments=True)
    assert est_kept.SDs_per_segment.shape == (8, len(est_kept.freq_range))
    np.testing.assert_allclose(est.values, est_kept.values, rtol=1e-13)


def test_choose_threading_work_floor():
    # Short run: K=8, N=1024 => 8192 < MIN_THREADED_WORK => stays serial
    assert choose_threading(num_setups=8, max_threads=8, num_steps=1024) == ThreadingPlan('serial', 1)
    # Long run: K=8, N=MIN_THREADED_WORK//8 => threads over setups
    assert choose_threading(num_setups=8, max_threads=8, num_steps=MIN_THREADED_WORK // 8) == ThreadingPlan('setups', 8)
    # one setup stays serial, however long
    assert choose_threading(num_setups=1, max_threads=8, num_steps=2**24) == ThreadingPlan('serial', 1)


@pytest.mark.skipif(not numba_available(), reason='numba not installed')
def test_numba_baoab_matches_numpy_baoab():
    trap = Trap(β=0.0, Γ_fbx=5*kHz, Γ_fby=5*kHz, Γ_fbz=1*kHz)
    sim_np = FreeSpaceSimulation(trap=trap, num_samples=512, RK_method='baoab', seed=42, backend='numpy')
    sim_nb = FreeSpaceSimulation(trap=trap, num_samples=512, RK_method='baoab', seed=42, backend='numba')
    assert sim_nb.backend_used == 'numba'
    for ax in ('x', 'y', 'z'):
        np.testing.assert_allclose(sim_nb.traces[ax].values, sim_np.traces[ax].values, rtol=1e-12, atol=1e-22)


# --------------------------------------------------------------------------------------------------
# 5. Full-physics <-> toy-model 1.0.0 quick wins
# --------------------------------------------------------------------------------------------------
def test_multitrap_effective_params_and_to_toy_params_round_trip():
    ω_range = np.linspace(120, 260, 51) * kHz
    phys = MultiTrap(
        num_traps=2,
        Cartesian_axes_per_trap=2,
        ω_range=ω_range,
        φn_dict={1: 0*degrees, 2: 30*degrees},
        gas_kwargs={'P': 1e-5*mbar, 'T': 300.0},
        cavity_kwargs={'Δ': -250*kHz, 'Finesse': 30_000},
        photon_recoil=True,
    )
    eff = phys.effective_params
    assert eff['labels'] == ['x1', 'y1', 'x2', 'y2']
    assert eff['Δ_eff'] == pytest.approx(phys.cavity.Δ_eff)
    assert all(eff['photon_recoil_rates'][l] > 0 for l in eff['labels'])

    toy_params, cav_kwargs = phys.to_toy_params()
    rebuilt = MultiTrap(
        num_traps=phys.num_traps,
        Cartesian_axes_per_trap=phys.Cartesian_axes_per_trap,
        ω_range=phys.ω_range,
        toy_params=toy_params,
        cavity_kwargs=cav_kwargs,
        tweezer_phase_sign_convention=phys.tweezer_phase_sign_convention,
    )
    np.testing.assert_allclose(rebuilt.drift_matrix, phys.drift_matrix, rtol=1e-12, atol=1e-12)
    h_phys, e_phys = phys.homodyne_and_heterodyne_spectra(QLT.LINEAR_AMPLIFIER_MODEL)
    h_toy, e_toy = rebuilt.homodyne_and_heterodyne_spectra(QLT.LINEAR_AMPLIFIER_MODEL)
    np.testing.assert_allclose(h_toy, h_phys, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(e_toy, e_phys, rtol=1e-11, atol=1e-12)

    # "Start physical, tweak one effective knob"
    toy_params['gjn_dict']['x1'] *= 1.5
    toy_params['g_direct'] = {('x1', 'x2'): (2*kHz, -2*kHz)}
    tweaked = MultiTrap(
        num_traps=phys.num_traps,
        Cartesian_axes_per_trap=phys.Cartesian_axes_per_trap,
        ω_range=phys.ω_range,
        toy_params=toy_params,
        cavity_kwargs=cav_kwargs,
    )
    assert tweaked.dimensions['x1'].g == pytest.approx(1.5 * phys.dimensions['x1'].g)
    assert tweaked.mechanical_coupling_matrix[0, 2] == pytest.approx(2*kHz)
    assert tweaked.mechanical_coupling_matrix[2, 0] == pytest.approx(-2*kHz)


@pytest.mark.parametrize('radii', [(60*nm, 60*nm), (60*nm, 85*nm)])
def test_toy_params_off_the_node_carry_the_masses_and_the_phases_of_the_couplings(radii):
    """Off the node the dispersive coupling turns G = g·exp(iφ) by up to 5 mrad; spectra in m² need the masses"""
    phys = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, beads=[Bead(r=r, Φ=Φ) for r, Φ in zip(radii, (0.4*π, 0.3*π))],
        φn_dict={2: 30*degrees}, gas_kwargs={'P': 1e-5*mbar}, cavity_kwargs=DEFAULT_cavity_kwargs,
        ω_range=np.linspace(-250, 250, 101) * kHz,
    )
    assert max(abs(dim.coupling_phase_offset) for dim in phys.dimensions.values()) > 1e-3
    toy_params, cavity_kwargs = phys.to_toy_params()
    assert np.array_equal(toy_params['m'], phys.traps[0].bead.m if radii[0] == radii[1] else [trap.bead.m for trap in phys.traps])
    rebuilt = MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=3, toy_params=toy_params, cavity_kwargs=cavity_kwargs, ω_range=phys.ω_range,
    )
    np.testing.assert_allclose(rebuilt.drift_matrix, phys.drift_matrix, rtol=1e-12, atol=0)
    np.testing.assert_allclose(rebuilt.homodyne_spectrum(QLT.LINEAR_AMPLIFIER_MODEL), phys.homodyne_spectrum(QLT.LINEAR_AMPLIFIER_MODEL), rtol=1e-12, atol=0)
    psds, rebuilt_psds = (mtrap.all_position_power_spectra(QLT.LINEAR_AMPLIFIER_MODEL, zpf_scaled=False)[0] for mtrap in (phys, rebuilt))
    np.testing.assert_allclose(rebuilt_psds, psds, rtol=1e-12, atol=0)


def test_librations_have_no_toy_params():
    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=('x', 'α'), beads=[Ellipsoid(a=50*nm, b=80*nm, c=65*nm, Φ=0.25*π)],
        dropped_axis_warning=False,
    )
    with pytest.raises(ValueError, match='not the librations α1'):
        mtrap.to_toy_params()


def test_multitrap_toy_n_bath_heating_and_auto_infer_gamma():
    # Passing toy_Γ without use_Γ_formula=False must auto-infer use_Γ_formula=False
    mt = MultiTrap(
        num_traps=1,
        Cartesian_axes_per_trap=2,
        ω_range=np.linspace(280, 320, 21) * kHz,
        toy_params={
            'Ω_model': 'custom',
            'toy_Ωjn_dict': {'x1': 300*kHz, 'y1': 310*kHz},
            'toy_Γ': 5.0 * Hz,
            'n_bath_dict': {'x1': 10.0, 'y1': 20.0},
            'Γ_heating_dict': {'x1': 25.0 * Hz, 'y1': 0.0},
            'toy_gx': -20*kHz,
            'toy_gy': -20*kHz,
        },
        cavity_kwargs=DEFAULT_cavity_kwargs,
    )
    assert mt.use_Γ_formula is False
    assert mt.dimensions['x1'].Γ == pytest.approx(5.0 * Hz)
    assert mt.dimensions['x1'].noise_phonons_exact == pytest.approx(10.0)
    assert mt.dimensions['y1'].noise_phonons_exact == pytest.approx(20.0)
    # Effective occupation for x1: n_bath + Γ_heating / Γ = 10 + 25/5 = 15 -> [16, 15]
    assert mt.quantum_factor_per_noise_operator[2] == pytest.approx(16.0)
    assert mt.quantum_factor_per_noise_operator[3] == pytest.approx(15.0)
    assert mt.quantum_factor_per_noise_operator[4] == pytest.approx(21.0)
    assert mt.quantum_factor_per_noise_operator[5] == pytest.approx(20.0)

    # Cavity(κ=...) info_str clearly flags the override
    cav = Cavity(κ=57*kHz, Δ=-111*kHz)
    assert 'overridden' in cav.info_str


def test_trap_effective_params_and_inverse_constructors():
    bead = Bead(r=70*nm)

    # Trap.effective_params
    trap = Trap(bead=bead)
    eff = trap.effective_params
    assert eff['m'] == pytest.approx(bead.m, rel=1e-12, abs=0)
    assert eff['Ω']['x'] == pytest.approx(trap.Ωx)
    assert eff['Γ']['x'] == pytest.approx(trap.Γx)
    np.testing.assert_allclose(eff['K'], trap.stiffness_tensor)

    # what is not known is nan, not 0
    gas = Gas(P=1e-5*mbar)
    tabulated = TabulatedParticle(
        mass=bead.m, inertia=bead.inertia_tensor, polarisability=bead.α, translational_damping=1*Hz, damping_gas=gas)
    eff = Trap(bead=tabulated, gas=gas).effective_params
    assert eff['Γ_th'] == pytest.approx(1*Hz, rel=1e-12)
    assert all(np.isnan(Γ) for Γ in eff['Γ_rot'].values())

    # Gas.from_damping exact Epstein inversion
    Γ_target = 12.5 * Hz
    gas = Gas.from_damping(Γ_target, bead, T=300.0)
    assert Trap(bead=bead, gas=gas).Γth == pytest.approx(Γ_target, rel=1e-13)
    with pytest.warns(LevisimWarning, match='Knudsen'):
        Gas.from_damping(1e6 * Hz, bead, T=300.0)

    # Tweezer.from_frequencies exact inversion (Ωz, Power, and w0 modes)
    tw_3d = Tweezer.from_frequencies(150*kHz, 120*kHz, bead, Ωz=35*kHz)
    tr_3d = Trap(tweezer=tw_3d, bead=bead)
    assert tr_3d.Ωx == pytest.approx(150*kHz, rel=1e-13)
    assert tr_3d.Ωy == pytest.approx(120*kHz, rel=1e-13)
    assert tr_3d.Ωz == pytest.approx(35*kHz, rel=1e-13)

    tw_p = Tweezer.from_frequencies(160*kHz, 140*kHz, bead, Power=300*mW)
    tr_p = Trap(tweezer=tw_p, bead=bead)
    assert tr_p.Ωx == pytest.approx(160*kHz, rel=1e-13)
    assert tr_p.Ωy == pytest.approx(140*kHz, rel=1e-13)
    assert tw_p.Power == pytest.approx(300*mW)

    tw_w = Tweezer.from_frequencies(160*kHz, 140*kHz, bead, w0=1.0*μm)
    tr_w = Trap(tweezer=tw_w, bead=bead)
    assert tr_w.Ωx == pytest.approx(160*kHz, rel=1e-13)
    assert tr_w.Ωy == pytest.approx(140*kHz, rel=1e-13)
    assert tw_w.w0 == pytest.approx(1.0*μm, rel=1e-13, abs=0)

    # PaulTrap.from_mathieu exact inversion (linear and ring)
    charged = Sphere(r=100*nm, charge=500)
    paul_lin = PaulTrap.from_mathieu(a=0.01, q=0.25, Ω_rf=20*kHz, particle=charged, kind='linear', r0=1*mm)
    a_got, q_got = paul_lin.mathieu_parameters(charged)
    np.testing.assert_allclose(a_got, [-0.005, -0.005, 0.01], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(q_got, [0.25, -0.25, 0.0], rtol=1e-13, atol=1e-15)

    paul_ring = PaulTrap.from_mathieu(a=-0.01, q=0.2, Ω_rf=20*kHz, particle=charged, kind='ring', r0=1*mm)
    a_r, q_r = paul_ring.mathieu_parameters(charged)
    np.testing.assert_allclose(a_r, [-0.01, -0.01, 0.02], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(q_r, [0.2, 0.2, -0.4], rtol=1e-13, atol=1e-15)

    # MagneticFieldSource.local_expansion(r0) exact Taylor projection
    coils = CoilPair.anti_helmholtz(radius=10*mm, current=10.0)
    r0 = np.array([0.0, 0.0, 1*mm])
    local = coils.local_expansion(r0)
    np.testing.assert_allclose(local.B(r0), coils.B(r0), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(local.gradB(r0), coils.gradB(r0), rtol=1e-12, atol=1e-15)
    H_sym = 0.5 * (coils.hessB(r0) + np.swapaxes(coils.hessB(r0), 1, 2))
    np.testing.assert_allclose(local.hessB(r0), H_sym, rtol=1e-12, atol=1e-12)
