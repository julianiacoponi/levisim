"""
Fabry-Perot ports of `Cavity` and detection realism of the cavity-simulation records

- the default cavity is one port carrying all of κ, and an explicit single port changes no number;
- port j's output is the whole-κ output mixed with vacuum at efficiency κ_j/κ, in MultiTrap's
  spectra, in quadrature_squeezing, in QuadratureSystem (one noise pair per port and loss channel)
  and in the simulated records, which agree with each other;
- detection efficiency η scales the shot-noise-normalised signal, S − 1 → η(S − 1);
- slow LO phase noise averages the spectrum as quadrature_squeezing.phase_noise_averaged;
- conversion to volts gives the textbook shot noise 2·e·I·G², an electronic floor adds to it, and
  a record saved with `save_matfile` loads as `Experiment` data with the same spectrum.
"""
import numpy as np
import pytest

from levisim.analysis.spectral_density_estimate import SpectralDensityEstimate
from levisim.core.constants import node
from levisim.core.units import Hz, degrees, kHz, nm
from levisim.data.experiment import Experiment
from levisim.multiphysics.enums.quantum_linear_theory_method import (
    QuantumLinearTheoryMethod,
)
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import (
    QuadratureSystem,
    _output_transfer,
    stack_cavity_modes,
)
from levisim.multiphysics.quadrature_squeezing import (
    output_quadrature_spectra,
    phase_noise_averaged,
    quadrature_spectrum,
)
from levisim.multiphysics.utils import shelf
from levisim.physics.bead import Bead
from levisim.physics.cavity import Cavity
from levisim.physics.tweezer import Tweezer
from levisim.simulation import (
    CavitySimulation,
    Heterodyne,
    Homodyne,
    PhaseNoise,
    PhotonNumber,
    VoltageConversion,
)
from levisim.simulation.records import ELEMENTARY_CHARGE

LAM = QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL
F = np.linspace(20e3, 390e3, 75)          # Hz


def shelf_multitrap(**cavity_kwargs):
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, cavity_kwargs={**shelf.DEFAULT_cavity_kwargs, **cavity_kwargs},
                     gas_kwargs=shelf.DEFAULT_gas_kwargs)


@pytest.fixture(scope='module')
def single():
    return shelf_multitrap()


@pytest.fixture(scope='module')
def κ(single):
    return single.cavity.κ


@pytest.fixture(scope='module')
def two_port(κ):
    return shelf_multitrap(κ_ports=(0.6 * κ, 0.3 * κ), κ_loss=0.1 * κ, detected_port=1)


def toy():
    """The strongly coupled system of tests/test_quadrature_squeezing.py (squeezed near 80 kHz)"""
    toy_params = {'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 122.0 * kHz, 'y1': 109.0 * kHz},
                  'gjn_dict': {'x1': 14.0 * kHz, 'y1': 10.0 * kHz}, 'use_Γ_formula': False, 'toy_Γ': 2 * np.pi * 1e-4,
                  'T': 300.0, 'm': 1e-18}
    return MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, toy_params=toy_params, ω_range=np.array([100 * kHz]),
                     cavity_kwargs={'κ': 57 * kHz, 'Δ': -111 * kHz, 'ωtw': Tweezer(λ=1064 * nm).ω})


def at_frequencies(mtrap, ω, spectrum):
    old = mtrap.ω_range
    mtrap.ω_range = np.asarray(ω, dtype=float)
    try:
        return spectrum()
    finally:
        mtrap.ω_range = old


def symmetrised_homodyne(mtrap, f, Δt=0.0):
    ω = 2 * np.pi * np.asarray(f)
    S = at_frequencies(mtrap, np.concatenate([ω, -ω]), lambda: mtrap.homodyne_spectrum(LAM))
    return (S[:len(ω)] + S[len(ω):]) / 2 * np.sinc(np.asarray(f) * Δt)**2


# ----------------------------------------------------------------------------------------------
# Cavity ports
# ----------------------------------------------------------------------------------------------
def test_default_cavity_is_one_port_carrying_all_of_kappa():
    cavity = Cavity()
    assert cavity.has_default_ports and cavity.κ_ports is None and cavity.κ_loss == 0
    assert cavity.port_rates == (cavity.κ,) and cavity.detected_port == 0
    assert cavity.detected_port_efficiency == 1.0
    assert 'κ_ports' not in cavity.info_str


def test_ports_set_kappa_and_are_checked():
    cavity = Cavity(κ_ports=(100e3, 50e3), κ_loss=10e3, detected_port=1)
    assert cavity.κ == 160e3 and cavity.port_rates == (100e3, 50e3)
    assert cavity.detected_port_efficiency == 50e3 / 160e3
    assert 'κ_ports' in cavity.info_str
    assert Cavity(κ=160e3, κ_ports=(100e3, 50e3), κ_loss=10e3).κ == 160e3
    lossy = Cavity(κ=160e3, κ_loss=40e3)
    assert lossy.port_rates == (120e3,) and not lossy.has_default_ports
    with pytest.raises(ValueError, match='differs from the sum'):
        Cavity(κ=150e3, κ_ports=(100e3, 60e3))
    with pytest.raises(ValueError, match='detected_port'):
        Cavity(κ_ports=(100e3, 50e3), detected_port=2)
    with pytest.raises(ValueError, match='negative'):
        Cavity(κ_ports=(100e3, -1.0))
    with pytest.raises(ValueError, match='smaller than κ'):
        Cavity(κ=100e3, κ_loss=100e3)


@pytest.mark.parametrize('given', [{}, dict(κ=160e3), dict(κ_ports=(100e3, 50e3), κ_loss=10e3)])
@pytest.mark.parametrize('name, value', [('κ_ports', (90e3, 40e3, 20e3)), ('κ_loss', 30e3), ('w', 50e-6), ('L', 2e-2), ('Finesse', 1e5)])
def test_a_cavity_with_an_assigned_parameter_is_the_cavity_made_with_it(given, name, value):
    settings = {**given, name: value}
    if name == 'κ_ports':
        settings.pop('κ', None)  # the ports set κ
    made, assigned = Cavity(**settings), Cavity(**given)
    setattr(assigned, name, value)
    for quantity in ('κ', 'port_rates', 'detected_port_efficiency', 'E0', 'V', 'xR'):
        assert getattr(assigned, quantity) == getattr(made, quantity), quantity


def test_an_explicit_single_port_changes_no_number(single, κ):
    explicit = shelf_multitrap(κ_ports=(κ,))
    assert not explicit.cavity.has_default_ports and explicit.cavity.κ == κ
    assert np.array_equal(explicit.drift_matrix, single.drift_matrix)
    for name in ('homodyne_spectrum', 'heterodyne_spectrum'):
        assert np.array_equal(getattr(explicit, name)(LAM), getattr(single, name)(LAM)), name
    hom, het = explicit.homodyne_and_heterodyne_spectra(LAM)
    assert np.array_equal(hom, single.homodyne_spectrum(LAM)) and np.array_equal(het, single.heterodyne_spectrum(LAM))
    ω = 2 * np.pi * F
    for a, b in zip(output_quadrature_spectra(explicit, ω), output_quadrature_spectra(single, ω)):
        assert np.array_equal(a, b)


def test_detected_port_acts_as_an_efficiency(single, two_port):
    assert np.array_equal(two_port.drift_matrix, single.drift_matrix)
    η = two_port.cavity.detected_port_efficiency
    np.testing.assert_allclose(two_port.homodyne_spectrum(LAM), η * single.homodyne_spectrum(LAM) + 1 - η, rtol=1e-13)
    np.testing.assert_allclose(two_port.heterodyne_spectrum(LAM), η * single.heterodyne_spectrum(LAM) + 1 - η, rtol=1e-13)
    # quadrature_squeezing gives the same port spectrum (θhom = θ ⇔ φ = −θ)
    ω = two_port.ω_range[::40]
    S = quadrature_spectrum(*output_quadrature_spectra(two_port, ω), φ=-two_port.cavity.θhom)
    np.testing.assert_allclose(S, at_frequencies(two_port, ω, lambda: two_port.homodyne_spectrum(LAM)), rtol=1e-9)


def test_quadrature_system_has_one_noise_pair_per_port_and_loss(single, two_port):
    one = QuadratureSystem.from_multitrap(single)
    ported = QuadratureSystem.from_multitrap(two_port)
    assert one.B.shape == (6, 6) and ported.B.shape == (6, 10) and one.ports == {}
    np.testing.assert_allclose(ported.diffusion_matrix, one.diffusion_matrix, rtol=1e-13)
    assert np.array_equal(ported.A, one.A)
    rates = two_port.cavity.port_rates
    assert ported.ports['cavity'] == [(rates[0], (0, 1)), (rates[1], (2, 3))]
    assert ported.cavities['cavity'] == (rates[1], (2, 3))
    # the filtered-output machinery of output_modes sees the detected port
    θ = two_port.cavity.θhom
    m = ported.B.shape[1]
    N_total = np.zeros((m + 2, m + 2))
    N_total[:m, :m] = ported.N
    N_total[m:, m:] = np.eye(2)
    R = _output_transfer(ported, 'cavity', 2 * np.pi * F, 1.0)
    r = np.cos(θ) * R[:, 0] - np.sin(θ) * R[:, 1]
    S = np.einsum('wi,ij,wj->w', r.conj(), N_total, r).real
    np.testing.assert_allclose(S, symmetrised_homodyne(two_port, F), rtol=1e-9)


def test_stacking_ported_cavity_modes(two_port, single):
    stacked = stack_cavity_modes([two_port, single], ['A', 'B'])
    default = stack_cavity_modes([single, single], ['A', 'B'])
    assert stacked.B.shape == (8, 12) and default.B.shape == (8, 8)
    assert np.array_equal(stacked.A, default.A)
    np.testing.assert_allclose(stacked.diffusion_matrix, default.diffusion_matrix, rtol=1e-13)
    assert stacked.cavities['A'] == (two_port.cavity.port_rates[1], (2, 3))
    assert stacked.cavities['B'] == (single.cavity.κ, (6, 7))
    assert [columns for _, columns in stacked.ports['A']] == [(0, 1), (2, 3)]


def test_every_port_of_the_simulation_matches_multitrap(κ):
    mtrap = shelf_multitrap(κ_ports=(0.6 * κ, 0.3 * κ), κ_loss=0.1 * κ, detected_port=1)
    sim = mtrap.simulate(num_samples=2**17, seed=4, num_trajectories=8,
                         detection=[Homodyne(label='port1'), Homodyne(port=0, label='port0')])
    for label, port in (('port0', 0), ('port1', 1)):
        mtrap.cavity.detected_port = port
        np.testing.assert_allclose(sim.record_spectrum(label, F, kind='continuous'), symmetrised_homodyne(mtrap, F, sim.Δt),
                                   rtol=3e-13)
        f, S = sim.averaged_psd(label, num_segments=16)
        band = (f > 20e3) & (f < 390e3)
        r = S[band] / symmetrised_homodyne(mtrap, f[band], sim.Δt)
        assert abs(np.median(r) - 1) < 0.03 and abs(np.mean(r) - 1) < 0.03, (label, np.median(r), np.mean(r))
    mtrap.cavity.detected_port = 1
    # the two ports see the same cavity field: the excess noise is s·κ_j/κ, and their records are correlated, not
    # anticorrelated, by √(κ_0·κ_1)/κ·s (0.78 of their noise between 120 and 170 kHz; five seeds are within 0.013)
    s = [(sim.record_spectrum(label, F) - 1) / share for label, share in (('port0', 0.6), ('port1', 0.3))]
    np.testing.assert_allclose(s[0], s[1], rtol=1e-12, atol=1e-13)
    f = np.fft.rfftfreq(2**17, sim.Δt)
    lines = (f > 120e3) & (f < 170e3)
    a, b = (np.fft.rfft(sim.records[label].reshape(-1, 2**17), axis=1)[:, lines] for label in ('port0', 'port1'))
    correlation = np.sum((a.conj() * b).real) / np.sqrt(np.sum(np.abs(a)**2) * np.sum(np.abs(b)**2))
    s = np.mean(sim.record_spectrum('port1', f[lines]) - 1) / 0.3
    assert correlation == pytest.approx(np.sqrt(0.6 * 0.3) * s / np.sqrt((0.6 * s + 1) * (0.3 * s + 1)), abs=0.05)


# ----------------------------------------------------------------------------------------------
# detection realism
# ----------------------------------------------------------------------------------------------
def test_detection_efficiency_scales_the_signal_above_shot_noise(single):
    η = 0.4
    sim = single.simulate(num_samples=2**17, seed=6, num_trajectories=8,
                          detection=[Homodyne(label='ideal'), Homodyne(η=η, label='lossy')])
    # exact: S_η − 1 = η·(S_1 − 1) for the sampled records (white vacuum is not aliased)
    np.testing.assert_allclose(sim.record_spectrum('lossy', F) - 1, η * (sim.record_spectrum('ideal', F) - 1), rtol=3e-11)
    f, S_ideal = sim.averaged_psd('ideal', num_segments=16)
    _, S_lossy = sim.averaged_psd('lossy', num_segments=16)
    peaks = (f > 120e3) & (f < 170e3)
    ratio = (np.mean(S_lossy[peaks]) - 1) / (np.mean(S_ideal[peaks]) - 1)
    assert abs(ratio / η - 1) < 0.03, ratio


def test_phase_noise_models_have_their_statistics():
    rng = np.random.default_rng(0)
    Δt = 1e-7
    static = PhaseNoise.ornstein_uhlenbeck(σ=0.5, τ=1.0).sample(rng.standard_normal((4000, 200)), Δt)
    assert abs(static[:, 0].std() / 0.5 - 1) < 0.04 and np.abs(static[:, -1] - static[:, 0]).max() < 0.03
    ou = PhaseNoise.ornstein_uhlenbeck(σ=0.5, τ=1e-5).sample(rng.standard_normal((200, 20000)), Δt)
    lag = 100
    assert abs(ou.std() / 0.5 - 1) < 0.02
    assert abs(np.corrcoef(ou[:, :-lag].ravel(), ou[:, lag:].ravel())[0, 1] - np.exp(-lag * Δt / 1e-5)) < 0.03
    walk = PhaseNoise.random_walk(D=1e3).sample(rng.standard_normal((4000, 1000)), Δt)
    assert np.all(walk[:, 0] == 0) and abs(walk[:, -1].var() / (1e3 * 999 * Δt) - 1) < 0.06
    white = PhaseNoise.white(S_φ=1e-9).sample(rng.standard_normal((400, 1000)), Δt)
    assert abs(white.var() / (1e-9 / (2 * Δt)) - 1) < 0.02
    with pytest.raises(ValueError, match='Unknown phase-noise model'):
        PhaseNoise('pink')


def test_slow_phase_noise_averages_the_spectrum_as_phase_noise_averaged():
    """
    A static phase error per trajectory, φ ~ N(0, σ²): the spectrum of each trajectory is that of
    the quadrature θ + φ, and the ensemble average converges to phase_noise_averaged(σ²)
    """
    mtrap = toy()
    σ, θ, K = 0.5, -1.41, 256
    sim = mtrap.simulate(num_samples=2**14, seed=3, num_trajectories=K,
                         detection=[Homodyne(θ=θ, phase_noise=PhaseNoise.ornstein_uhlenbeck(σ, τ=100.0))])
    record = sim.detection[0]
    phases = record.phase_noise_samples[:, 0]
    assert np.abs(record.phase_noise_samples[:, -1] - phases).max() < 1e-2
    f, S = sim.averaged_psd('homodyne', num_segments=4)
    band = (f > 60e3) & (f < 180e3)
    spectra = output_quadrature_spectra(mtrap, 2 * np.pi * f[band])
    sinc2 = np.sinc(f[band] * sim.Δt)**2
    # 1) against the phases actually drawn (the MultiTrap convention θhom = θ ⇔ φ = −θ)
    drawn = np.mean([quadrature_spectrum(*spectra, φ=-(θ + φk)) for φk in phases], axis=0) * sinc2
    r = S[band] / drawn
    assert abs(np.mean(r) - 1) < 0.01 and abs(np.median(r) - 1) < 0.02
    # 2) the phases drawn average to the Gaussian of phase_noise_averaged (sampling error ~1/√K)
    gaussian = quadrature_spectrum(*phase_noise_averaged(*spectra, σ**2), φ=-θ) * sinc2
    unaveraged = quadrature_spectrum(*spectra, φ=-θ) * sinc2
    assert np.max(np.abs(drawn / gaussian - 1)) < 4 * np.max(np.abs(gaussian / unaveraged - 1)) / np.sqrt(K) + 0.01
    assert abs(np.mean(S[band] / gaussian) - 1) < 0.02
    assert np.max(np.abs(gaussian / unaveraged - 1)) > 0.08          # the averaging is visible


def test_voltage_conversion_and_electronic_noise(single):
    volts = VoltageConversion(power=1e-3, responsivity=0.7, transimpedance_gain=1e4)
    floor = 1e-15                                   # V²/Hz, one-sided
    sim = single.simulate(num_samples=2**16, seed=8, num_trajectories=4,
                          detection=[Homodyne(volts=volts, electronic_noise=floor), Homodyne(label='snu')])
    assert sim.traces['homodyne'].units == 'V' and sim.traces['snu'].units == 'shot noise units'
    shot = 2 * ELEMENTARY_CHARGE * 0.7 * 1e-3 * 1e4**2      # one-sided 2·e·I·G²
    f = np.array([3e6, 4e6])
    np.testing.assert_allclose(2 * sim.record_spectrum('homodyne', f), shot + floor, rtol=3e-5)
    np.testing.assert_allclose(sim.record_spectrum('homodyne', F),
                               volts.volts_per_shot_noise_unit()**2 * sim.record_spectrum('snu', F) + floor / 2, rtol=1e-12)
    fs, S = sim.averaged_psd('homodyne', num_segments=8, one_sided=True)
    far = (fs > 2e6) & (fs < 4.9e6)
    assert abs(np.mean(S[far]) / (shot + floor) - 1) < 0.01


def test_photon_number_in_volts_is_the_photocurrent_of_the_detected_photons(levisim_warnings):
    """
    η·Φ̄ photoelectrons per second make the current I = e·η·Φ̄ with the shot noise 2e·I·G², whatever the responsivity ℛ: η
    includes the photodiode's quantum efficiency ℛħω/e, which was multiplied in a second time
    """
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, cavity_kwargs=shelf.DEFAULT_cavity_kwargs,
                      gas_kwargs=shelf.DEFAULT_gas_kwargs, beads=[Bead(Φ=node - 20 * degrees)])
    G, f = 2e3, np.array([1.4e5, 4e6])

    def simulate(η, **options):
        """The simulation, and its warnings"""
        before = len(levisim_warnings)
        sim = mtrap.simulate(num_samples=64, seed=0, detection=[PhotonNumber(η=η, label='flux', **options)])
        return sim, list(levisim_warnings)[before:]

    counted = simulate(0.5, units='photons/s')[0]
    flux = mtrap.cavity.κ * abs(counted.static_field('cavity'))**2
    for ℛ in (0.7, 0.6, 0.45):
        sim, messages = simulate(0.5, volts=VoltageConversion(responsivity=ℛ, transimpedance_gain=G))
        assert not messages
        np.testing.assert_allclose(sim.records['flux'], G * ELEMENTARY_CHARGE * counted.records['flux'], rtol=1e-12)
        np.testing.assert_allclose(sim.record_spectrum('flux', f), (G * ELEMENTARY_CHARGE)**2 * counted.record_spectrum('flux', f), rtol=1e-12)
        shot_noise = 2 * ELEMENTARY_CHARGE * (ELEMENTARY_CHARGE * 0.5 * flux) * G**2     # one-sided
        assert 2 * sim.record_spectrum('flux', f)[1] == pytest.approx(shot_noise, rel=0.02, abs=0)
    # a diode of 0.7 A/W detects 82 % of the photons at 1064 nm
    assert not simulate(0.8, volts=VoltageConversion(responsivity=0.7))[1]
    (message,) = simulate(0.83, volts=VoltageConversion(responsivity=0.7))[1]
    assert 'detects at most 0.815 of the photons' in message and message.endswith('pass η ≤ 0.815')
    # a power that is given sets the shot noise, as for the other records
    assert not simulate(1.0, volts=VoltageConversion(responsivity=0.7, power=1e-3))[1]
    with pytest.raises(ValueError, match='no local oscillator'):
        PhotonNumber(phase_noise=PhaseNoise.white(1e-9))


def test_photon_number_is_the_detected_flux_along_the_static_field():
    """|ᾱ + δa|² - |ᾱ|² = 2|ᾱ|·Re(e^(-i·arg ᾱ)·δa) at a detector of efficiency η, whose shot noise is the flux η|ᾱ|²"""
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, cavity_kwargs=shelf.DEFAULT_cavity_kwargs,
                      gas_kwargs=shelf.DEFAULT_gas_kwargs, beads=[Bead(Φ=node - 20 * degrees)])
    sim = mtrap.simulate(num_samples=4096, seed=3, detection=[
        PhotonNumber(η=0.5, units='photons/s', label='flux'), PhotonNumber(η=0.5, label='snu'), PhotonNumber(label='ideal'),
        Homodyne(θ=0.0, label='Q'), Homodyne(θ=np.pi / 2, label='P')])
    ᾱ = -np.sqrt(mtrap.cavity.κ) * sim.static_field('cavity')
    f = np.array([1.4e5, 3e6, 4e6])
    flux = sim.record_spectrum('flux', f)
    np.testing.assert_allclose(flux, 0.5 * abs(ᾱ)**2 * sim.record_spectrum('snu', f), rtol=1e-12)
    np.testing.assert_allclose(flux[1:], 0.5 * abs(ᾱ)**2, rtol=0.02)
    # the homodyne records are Q = a + a† and P = i(a - a†), so 2δa = Q - iP
    along_the_field = np.real(np.exp(-1j * np.angle(ᾱ)) * (sim.records['Q'] - 1j * sim.records['P']))
    # (the noises of linearly dependent records come from the square root of a singular covariance matrix, hence √ε)
    np.testing.assert_allclose(sim.records['ideal'], along_the_field, rtol=0, atol=1e-7 * np.abs(along_the_field).max())
    assert min(abs(ᾱ.real), abs(ᾱ.imag)) > 0.05 * abs(ᾱ), 'both homodyne records should matter'


def test_flux_and_carrier_are_those_of_the_detected_port(κ, monkeypatch):
    """Port 1 of 0.6 κ, 0.3 κ and a loss of 0.1 κ: it emits 0.3 κ·|ᾱ|² photons per second, and its carrier is 2√(η·0.3 κ)·|ᾱ|"""
    mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=2, beads=[Bead(Φ=node - 20 * degrees)], gas_kwargs=shelf.DEFAULT_gas_kwargs,
                      cavity_kwargs={**shelf.DEFAULT_cavity_kwargs, 'κ_ports': (0.6 * κ, 0.3 * κ), 'κ_loss': 0.1 * κ, 'detected_port': 1})
    α, η = complex(mtrap.cavity.αR, mtrap.cavity.αI), 0.3
    flux = 0.3 * κ * abs(α)**2
    monkeypatch.setattr(CavitySimulation, 'standard_normals', lambda self, shape: np.zeros(shape))
    sim = mtrap.simulate(num_samples=64, detection=[PhotonNumber(η=η, units='photons/s', label='flux'),
                                                    Homodyne(θ=-np.angle(-α), η=η, static_carrier=True, label='carrier')])
    assert sim.detection[0].mean_flux == pytest.approx(flux, rel=1e-12)
    shot_noise = sim.record_spectrum('flux', [4.5e6], kind='continuous')[0] / np.sinc(4.5e6 * sim.Δt)**2
    assert shot_noise == pytest.approx(η * flux, rel=0.01)
    np.testing.assert_allclose(sim.records['carrier'], 2 * np.sqrt(η * flux), rtol=1e-9)


def test_records_load_as_experiment_data(single, tmp_path):
    volts = VoltageConversion(power=2e-3)
    sim = single.simulate(num_samples=2**14, seed=9, detection=[Homodyne(volts=volts), Heterodyne(Ωhet=1e6 * Hz, volts=volts)])
    path = str(tmp_path / 'cavity_run.mat')
    channels = sim.save_matfile(path)
    assert channels == {'homodyne': 'A', 'heterodyne': 'B'}
    experiment = Experiment(path, channel_dict=channels)
    assert experiment.Δt == sim.Δt and experiment.num_samples == sim.num_samples
    for label in channels:
        np.testing.assert_allclose(experiment.traces[label].values, sim.traces[label].values, rtol=0, atol=1e-12 * np.abs(sim.traces[label].values).max())
        assert experiment.traces[label].units == 'V'
        from_experiment = SpectralDensityEstimate(experiment, (label, label), num_segments=8)
        from_simulation = SpectralDensityEstimate(sim, (label, label), num_segments=8)
        np.testing.assert_allclose(from_experiment.values, from_simulation.values, rtol=1e-9)
