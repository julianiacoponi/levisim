"""
The linear-stability report of MultiTrap: drift_eigenvalues, max_growth_rate, is_stable,
least_stable_mode, unstable_modes, and the construction LevisimWarning built from them
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from levisim.core.units import Hz, degrees, kHz
from levisim.core.warnings import LevisimWarning
from levisim.multiphysics.covariance import steady_state_covariance
from levisim.multiphysics.multitrap import MultiTrap
from levisim.multiphysics.output_modes import QuadratureSystem
from levisim.multiphysics.quadrature_squeezing import steady_state_covariance_with_noise
from levisim.multiphysics.utils import shelf
from levisim.multiphysics.utils.shelf import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs, OFF_NODE_toy_params_pairs


def default_2x2(φ2=None, **kwargs):
    if φ2 is not None:
        kwargs['φn_dict'] = {2: φ2}
    return MultiTrap(
        num_traps=2, Cartesian_axes_per_trap=2, gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs,
        ω_range=np.array([0.0]), **kwargs,
    )


def same_eigenvalues(a, b, tol):
    """a and b hold the same eigenvalues to within tol (in any order; a pair λ, λ* with equal real
    parts can come out in either order)"""
    return len(a) == len(b) and all(np.min(np.abs(b - λ)) <= tol for λ in a) and all(np.min(np.abs(a - λ)) <= tol for λ in b)


STABILITY_PAGE = Path(__file__).resolve().parents[1] / 'docs' / 'concepts' / 'stability.md'


@pytest.mark.skipif(not STABILITY_PAGE.is_file(), reason='docs/ not present (e.g. sdist/wheel run)')
@pytest.mark.parametrize('row, systems', [
    ('Physical defaults (1×2)', [(1, 2, 'shelf'), (1, 2, 'constructor')]),
    ('Physical defaults (2×2', [(2, 2, 'shelf'), (2, 2, 'constructor')]),
    ('`FORTRAN_toy_params`', [(8, 2, 'shelf'), (8, 2, 'constructor')]),
    ('`PHASE_EQUAL_toy_params`', [(4, 2, 'shelf'), (4, 2, 'constructor')]),
    ('`PHASE_DEPENDENT_toy_params`', [(3, 2, 'shelf'), (2, 2, 'constructor'), (3, 2, 'constructor')]),
    ('`OFF_NODE_toy_params_pairs`', [(2, 3, 'shelf'), (2, 3, 'constructor')]),
])
def test_growth_rates_quoted_on_the_stability_page(row, systems):
    """The table of docs/concepts/stability.md gives max Re λ in 1/s to three digits"""
    [line] = [_ for _ in STABILITY_PAGE.read_text(encoding='utf-8').splitlines() if _.startswith(f'| {row}')]
    quoted = [float(a) * 10**int(b or 0) for a, b in re.findall(r'\$([+-][\d.]+)(?:\\times10\^(\d))?', line)]
    toy_params = getattr(shelf, row.strip('`'), None)
    cavity_and_gas = dict(shelf=dict(gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs), constructor={})
    assert quoted == pytest.approx([
        MultiTrap(num_traps=n, Cartesian_axes_per_trap=axes, toy_params=toy_params, **cavity_and_gas[given]).max_growth_rate
        for n, axes, given in systems
    ], rel=2e-3, abs=0)


def test_built_in_phases_give_one_growing_mode():
    mtrap = default_2x2()
    assert not mtrap.is_stable
    # 2677.5 /s with the static polarisability (cavity_effective_polarisability=False, levisim 0.1.x)
    assert mtrap.max_growth_rate == pytest.approx(2676.7, rel=1e-4)
    [(Ω, rate)] = mtrap.unstable_modes
    assert Ω / kHz == pytest.approx(134.92, abs=0.01)
    # the two members of a conjugate pair agree only to round-off, and either can come first
    assert rate == pytest.approx(mtrap.max_growth_rate, rel=1e-9)
    assert mtrap.least_stable_mode == pytest.approx((Ω, rate), rel=1e-9)
    with pytest.raises(Exception):
        steady_state_covariance(mtrap)


def test_thirty_degrees_is_stable():
    mtrap = default_2x2(30*degrees)
    assert mtrap.is_stable and mtrap.unstable_modes == []
    assert mtrap.max_growth_rate == pytest.approx(-294.0, rel=1e-3)
    assert mtrap.least_stable_mode[0] / kHz == pytest.approx(136.53, abs=0.01)


def test_eigenvalues_are_those_of_the_drift_matrix_sorted_and_in_conjugate_pairs():
    mtrap = default_2x2()
    λ = mtrap.drift_eigenvalues
    assert len(λ) == mtrap.num_operators
    assert np.all(np.diff(λ.real) <= 0)
    tol = 1e-9 * np.abs(λ).max()
    assert same_eigenvalues(λ, np.linalg.eigvals(mtrap.drift_matrix), tol)
    # every eigenvalue has its conjugate partner (a mode and its creation-operator image)
    assert same_eigenvalues(λ, np.conjugate(λ), tol)


@pytest.mark.parametrize('φ2_deg, stable', [(54.3, True), (54.5, False), (125.5, False), (125.7, True)])
def test_phase_window_edges(φ2_deg, stable):
    assert default_2x2(φ2_deg*degrees).is_stable is stable


def test_phase_window_repeats_every_180_degrees():
    for φ2 in (10, 60, 90, 150):
        a = default_2x2(φ2*degrees).drift_eigenvalues
        b = default_2x2((φ2 + 180)*degrees).drift_eigenvalues
        assert same_eigenvalues(a, b, 1e-9 * np.abs(a).max())


def test_static_instability_is_one_real_mode():
    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=3, toy_params=OFF_NODE_toy_params_pairs,
        gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs, ω_range=np.array([0.0]),
    )
    [(Ω, rate)] = mtrap.unstable_modes
    assert Ω == 0.0 and rate > 1e5


def test_warning_and_info_use_the_report():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        unstable = default_2x2()
        stable = default_2x2(30*degrees)
    [message] = [str(w.message) for w in caught if issubclass(w.category, LevisimWarning)]
    assert f'{len([λ for λ in unstable.drift_eigenvalues if λ.real > unstable.stability_tolerance])} of the 10' in message
    assert '134.92 kHz' in message and '+2677 /s' in message
    assert 'linearly_stable = False' in unstable.info_str
    assert 'unstable mode at 134.923 kHz grows at Re λ = +2677 /s' in unstable.info_str
    assert 'linearly_stable = True' in stable.info_str and 'unstable mode' not in stable.info_str


def test_photon_recoil_does_not_change_the_report():
    on, off = default_2x2(), default_2x2(photon_recoil=False)
    assert np.array_equal(on.drift_eigenvalues, off.drift_eigenvalues)
    assert on.unstable_modes == off.unstable_modes


@pytest.mark.parametrize('Δ, stable', [(+300*kHz, False), (-300*kHz, True)])
@pytest.mark.parametrize('g', [10*Hz, 40*Hz])
def test_slow_growth_is_not_called_stable(Δ, stable, g):
    """
    A weakly coupled motion grows (blue detuning) or decays (red) at half its gas and optical damping,
    (Γ + Γ_opt)/2, here some 0.01 /s: 10^8 times slower than it oscillates, 10^6 times the rounding error
    """
    Ω, κ, Γ = 300*kHz, 200*kHz, 1e-4
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', LevisimWarning)
        mtrap = MultiTrap(
            num_traps=1, Cartesian_axes_per_trap=1, cavity_kwargs=dict(Δ=Δ, κ=κ), ω_range=np.array([Ω]),
            toy_params={'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': Ω}, 'gjn_dict': {'x1': g}, 'φn_dict': {1: 0.0},
                        'use_Γ_formula': False, 'Γjn_dict': {'x1': Γ}},
        )
    Γ_opt = g**2 * κ * (1/((Δ + Ω)**2 + κ**2/4) - 1/((Δ - Ω)**2 + κ**2/4))
    assert mtrap.max_growth_rate == pytest.approx(-(Γ + Γ_opt)/2, rel=1e-3, abs=0)
    assert mtrap.is_stable is stable and bool(mtrap.unstable_modes) is not stable
    # every function that needs a steady state agrees, and the warning points at this file
    assert [w.filename for w in caught if 'unstable' in str(w.message)] == ([] if stable else [__file__])
    for covariance in (steady_state_covariance, steady_state_covariance_with_noise,
                       lambda mtrap: QuadratureSystem.from_multitrap(mtrap).steady_state_covariance()):
        if stable:
            assert np.all(np.linalg.eigvalsh(covariance(mtrap)) > 0)
        else:
            with pytest.raises(ValueError, match='is unstable'):
                covariance(mtrap)


def test_a_motion_without_damping_has_no_steady_state():
    mtrap = MultiTrap(
        num_traps=1, Cartesian_axes_per_trap=1, ω_range=np.array([0.0]),
        toy_params={'Ω_model': 'custom', 'toy_Ωjn_dict': {'x1': 300*kHz}, 'gjn_dict': {'x1': 0.0}, 'φn_dict': {1: 0.0},
                    'use_Γ_formula': False, 'Γjn_dict': {'x1': 0.0}, 'toy_n_bath': 1.0},
    )
    assert mtrap.max_growth_rate == 0.0 and mtrap.is_stable
    with pytest.raises(ValueError, match='mode without damping'):
        steady_state_covariance(mtrap)
