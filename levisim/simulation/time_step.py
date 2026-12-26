"""
The time step of a stochastic simulation: how much the integrators change a motion, and the warnings about it

An integrator of `levisim.simulation.integrators` with the time step Δt changes an oscillation of angular frequency Ω, whose
energy decays at the rate Γ, by an additional damping rate Γ_num and by a relative shift of its frequency ::

    RK_method      Γ_num          frequency shift    friction alone
    'vector_4'     +Ω⁴Δt³/12      +(ΩΔt)⁴/30         ⟨p²⟩ is 10 % too large at ΓΔt = 1.28 and diverges at 2.52
    'vector_2'     -Ω⁴Δt³/4       +(ΩΔt)²/6          ⟨p²⟩ is 10 % too small at ΓΔt = 0.57, unstable at 2
    'baoab'        0              +(ΩΔt)²/24         ⟨p²⟩ is exact, diffusion is 10 % too fast at ΓΔt = 1.1

so a thermal energy settles at kB·T·Γ/(Γ + Γ_num). 'baoab' is unstable at ΩΔt = 2, and lets a motion that is slower than the
damping (diffusion, or a trapped particle with Γ > 2Ω) run faster by (ΓΔt/2)·coth(ΓΔt/2), with the right distribution of
positions; 'vector_4' and 'vector_2' diffuse at the right rate as long as they are stable. In the rf field of a `PaulTrap` the
restoring force is that of the drive and not of the slow (secular) motion, and Ω⁴ becomes the time average of
(k(t)/m)² ≈ Ω⁴ + q²Ω_rf⁴/8, with the Mathieu parameter q (`Trap.paul_trap_report`): the damping is about 8/q² times faster
than the secular frequency suggests.

`check_time_step` warns when a run would be off by more than 10 % in an energy or by more than 1 % in a frequency, and
`check_drive` when the time step does not resolve a force that depends on time.
"""

import warnings
from typing import NamedTuple

import numpy as np

from levisim.core.units import kHz
from levisim.core.warnings import LevisimWarning, rounded_down, user_stacklevel

__all__ = [
    'Motion',
    'check_drive',
    'check_time_step',
    'numerical_damping',
    'translational_motions',
]

ENERGY_LIMIT = 0.1         # largest relative error of an energy without a warning
FREQUENCY_LIMIT = 0.01     # largest relative error of a frequency without a warning


class Scheme(NamedTuple):
    """What an integrator does to a motion at the time step Δt (see the module docstring)"""
    name: str
    damping: float         # Γ_num/(Ω⁴Δt³)
    shift: float           # relative shift of the frequency / (ΩΔt)^order
    order: int
    friction: float        # largest ΓΔt with an error of ⟨p²⟩, for BAOAB of the diffusion constant, below 10 %


SCHEMES = {
    'vector_4': Scheme('Kasdin', 1/12, 1/30, 4, 1.28),
    'vector_2': Scheme('Heun', -1/4, 1/6, 2, 0.56),
    'baoab': Scheme('BAOAB', 0.0, 1/24, 2, 1.1),
}


class Motion(NamedTuple):
    """An oscillation or a rotation that the time step has to resolve"""
    name: str
    Ω: float               # angular frequency [2π·Hz]
    Γ: float               # damping rate of its energy [2π·Hz]
    Ω4: float              # Ω⁴, or the time average of (stiffness/mass)² in an rf field [(2π·Hz)⁴]
    rotation: bool = False # a rotation: its quaternion turns at Ω/2, and its rate shifts 16 times less than a frequency Ω


def numerical_damping(method, Ω4, Δt):
    """
    Additional damping rate Γ_num of the energy of an oscillation by the integrator `method` ('vector_4', 'vector_2' or
    'baoab'); negative where the integrator heats. Ω4 is Ω⁴, or its time average in an rf field (see the module docstring)
    [2π·Hz]
    """
    return SCHEMES[method].damping * Ω4 * Δt**3


def translational_motions(traps, damping=None, coupling=None, measured=True):
    """
    Normal modes of the particles in `traps` for small displacements from the linearisation points, a list of `Motion`

    Keyword arguments:

    - damping [None]: the damping rates along x, y, z of every trap, shape (N, 3), instead of `Trap.Γj` [2π·Hz]
    - coupling [None]: stiffness blocks of the interactions, shape (N, N, 3, 3) (`Interaction.stiffness_blocks`) [N/m]
    - measured [True]: the simulation takes measured frequencies (`Trap.override_Ω_dict`) in place of the elements' forces
    """
    N = len(traps)
    K, rf = np.zeros((3 * N, 3 * N)), np.zeros(3 * N)
    masses = np.repeat([trap.bead.m for trap in traps], 3)
    for n, trap in enumerate(traps):
        own = slice(3 * n, 3 * n + 3)
        harmonic = trap._harmonic_Ωj if measured else None
        if harmonic:
            K[own, own] = np.diag(np.nan_to_num(list(harmonic.values()))**2)
            continue
        K[own, own] = np.nan_to_num(trap.stiffness_tensor) / trap.bead.m     # (nan along an axis that an rf field does not hold)
        for axis, paul, _, q, _ in trap._rf_axes():
            rf[3 * n + 'xyz'.index(axis)] += q**2 * paul.Ω_rf**4 / 8
    if damping is None:
        damping = [list(trap.Γj.values()) for trap in traps]
    if coupling is not None:
        K += np.swapaxes(coupling, 1, 2).reshape(3 * N, 3 * N) / np.sqrt(np.outer(masses, masses))
    if np.max(np.abs(K - K.T), initial=0) <= 1e-9 * np.max(np.abs(K), initial=0):
        Ω_squared, modes = np.linalg.eigh((K + K.T) / 2)
    else:       # a non-reciprocal interaction, or a force without a potential
        Ω_squared, modes = np.linalg.eig(K)
    shares = np.abs(modes)**2       # of every coordinate in the energy of every mode (a column)

    # an oscillation at the complex frequency √Ω² decays at Γ ∓ 2·Im √Ω²: take the slower one
    Ω = np.sqrt(Ω_squared.astype(complex))
    oscillates = Ω.real > 1e-6 * np.max(np.abs(Ω), initial=0)
    Γ = np.ravel(damping) @ shares - 2 * np.abs(Ω.imag)
    Ω4 = np.abs(Ω_squared)**2 + rf @ shares
    labels = np.array([axis if N == 1 else f'{axis}{n + 1}' for n in range(N) for axis in 'xyz'])
    motions = []
    for k in np.flatnonzero(oscillates):
        # the coordinates that move most, with their signs: 'y1+y2' together, 'y1-y2' against each other
        large = np.flatnonzero(shares[:, k] > np.max(shares[:, k]) / 2)
        signs = np.real(modes[large, k] / modes[large[0], k]) < 0
        name = ''.join(('-' if opposite else '+') + label for opposite, label in zip(signs, labels[large]))[1:]
        motions.append(Motion(name, float(Ω[k].real), float(Γ[k]), float(Ω4[k])))
    return motions


def _listed(entries, separator, most=4):
    """The first few of the entries as one text, with the number of the others"""
    others = f'{separator}and {len(entries) - most} more' if len(entries) > most else ''
    return separator.join(entries[:most]) + others


def check_drive(owner, method, Δt, traps, steps=20, symbol='Δt'):
    """
    Warns if the time step Δt (called `symbol` in the messages) is too long for an element whose force depends on time
    (`ForceElement.max_time_step`: 1/(20 f_rf) for a `PaulTrap`). `steps` is the number of steps per rf period that the
    integrator `method` needs; Heun shifts the secular frequency by about 1.6 % at 20 of them and needs 100.
    """
    for trap in traps:
        for element in trap.fields:
            Δt_max = element.max_time_step(trap.bead)
            if Δt_max is None:
                continue
            Δt_max *= 20 / steps
            fine = max(steps, 100) if method == 'vector_2' else steps
            Δt_fine = Δt_max * (steps / fine)
            if Δt > Δt_max:
                warnings.warn(
                    f'{owner}: {symbol} = {Δt:.4g} s does not resolve {element.label}: use {symbol} ≤ {rounded_down(Δt_fine, 4)} s'
                    f' ({fine} steps per rf period or more)', LevisimWarning, stacklevel=user_stacklevel(),
                )
            elif Δt > Δt_fine:
                warnings.warn(
                    f'{owner}: Heun (second order) shifts the secular frequency of a {element.label} by ~1.6% at 20 steps per'
                    f' rf period: use another integrator, or {symbol} ≤ {rounded_down(Δt_fine, 4)} s ({fine} steps per period)',
                    LevisimWarning, stacklevel=user_stacklevel(),
                )


def check_time_step(owner, method, Δt, duration, motions, friction=0.0, option=None, instead="RK_method='baoab'", symbol='Δt'):
    """
    Warns if the integrator `method` changes the energy of one of the `motions` by more than 10 % within the run or their
    frequency by more than 1 %, or does not resolve the largest friction rate (see the module docstring)

    Arguments:

    - owner: name of the simulation, for the messages
    - Δt, duration: the time step and the length of the run [s]
    - motions: list of `Motion`
    - friction: the largest damping rate of a momentum (or of the amplitude of a cavity mode) [2π·Hz]
    - option, instead: the argument that selected the integrator and the one that selects a better one, for the messages;
      an empty `instead` if there is none
    - symbol: what the messages call the time step

    Returns True if it warned
    """
    scheme = SCHEMES.get(method)
    if scheme is None or not Δt > 0 or not duration > 0:
        return False
    chosen = f'{owner}: {option or f"RK_method={method!r}"} ({scheme.name})'
    use = f'use {instead} or' if instead and method != 'baoab' else 'use'

    def needed(motion):
        # the numerical damping changes a stationary energy unless it is small against Γ, but any energy only if the run
        # is long enough for it to act
        return ENERGY_LIMIT * max(abs(motion.Γ), 1 / duration)

    motions = sorted(motions, key=lambda m: -m.Ω4)
    unstable_at_all = [m for m in motions if method == 'baoab' and m.Ω * Δt >= 2]
    motions = [m for m in motions if m.Γ < 2 * m.Ω]         # (an overdamped motion has no frequency; see friction below)
    affected = [m for m in motions if abs(numerical_damping(method, m.Ω4, Δt)) > needed(m)]
    if affected:
        Δt_max = min((needed(m) / abs(numerical_damping(method, m.Ω4, 1.0)))**(1/3) for m in affected)
        Δt_always = min((ENERGY_LIMIT * abs(m.Γ) / abs(numerical_damping(method, m.Ω4, 1.0)))**(1/3) for m in affected)
        limit = f'{symbol} ≤ {rounded_down(Δt_max)} s'
        if 0 < Δt_always < 0.99 * Δt_max:
            limit += f' ({rounded_down(Δt_always)} s for a run of any length)'
        unstable = [m for m in affected if m.Γ + numerical_damping(method, m.Ω4, Δt) < 0]
        rates = _listed([f'{m.name}: Γ = {m.Γ:.3g} s⁻¹, Γ_num = {numerical_damping(method, m.Ω4, Δt):.3g} s⁻¹'
                         for m in unstable or affected], '; ')
        if scheme.damping > 0:
            effect = (
                f'adds a numerical damping Γ_num ≈ Ω⁴ Δt³ / 12 that is not small against the physical damping Γ at'
                f' {symbol} = {Δt:.4g} s ({rates}). An oscillation decays at the rate Γ + Γ_num, and its thermal energy settles at'
                ' ≈ kT Γ / (Γ + Γ_num), below equipartition'
            )
        elif unstable:
            effect = (
                f'is linearly unstable at {symbol} = {Δt:.4g} s: it adds energy at the rate -Γ_num ≈ Ω⁴ Δt³ / 4, faster than the'
                f' damping Γ takes it out ({rates})'
            )
        else:
            effect = (
                f'heats the motion at {symbol} = {Δt:.4g} s: it adds energy at the rate -Γ_num ≈ Ω⁴ Δt³ / 4, not small against the'
                f' damping Γ ({rates}), so the thermal energy settles at ≈ kT Γ / (Γ + Γ_num), above equipartition'
            )
        warnings.warn(f'{chosen} {effect}; {use} {limit}', LevisimWarning, stacklevel=user_stacklevel())

    ΩΔt_max = (FREQUENCY_LIMIT / scheme.shift)**(1 / scheme.order)
    fast = unstable_at_all or [m for m in motions if m.Ω * Δt > ΩΔt_max and not m.rotation]
    if fast:
        Ω = max(m.Ω for m in fast)
        if unstable_at_all:
            effect = 'is unstable'
        else:
            effect = f'raises the frequency by about {100 * scheme.shift * (Ω * Δt)**scheme.order:.2g} %'
        frequencies = _listed([f'{m.name}: {m.Ω / kHz:.4g} kHz' for m in fast], ', ')
        warnings.warn(
            f'{chosen} {effect} at {symbol} = {Δt:.4g} s, only {2 * np.pi / (Ω * Δt):.3g} steps per period of the fastest'
            f' oscillation ({frequencies}); use {symbol} ≤ {rounded_down(ΩΔt_max / Ω)} s', LevisimWarning, stacklevel=user_stacklevel(),
        )

    ΓΔt = friction * Δt
    if ΓΔt > scheme.friction:
        if method == 'baoab':
            effect = (
                'the positions and momenta have the right distribution, but a motion slower than the damping (diffusion, or an'
                f' overdamped particle in a trap) runs {ΓΔt / 2 / np.tanh(ΓΔt / 2):.3g} times too fast'
            )
        else:
            effect = f'the variance of what it damps is wrong (by 10 % at {scheme.friction}, and it diverges for longer steps)'
        warnings.warn(
            f'{chosen} does not resolve the damping at {symbol} = {Δt:.4g} s: with Γ·{symbol} = {ΓΔt:.3g} {effect}; {use}'
            f' {symbol} ≤ {rounded_down(scheme.friction / friction)} s', LevisimWarning, stacklevel=user_stacklevel(),
        )
    return bool(affected or fast or ΓΔt > scheme.friction)
