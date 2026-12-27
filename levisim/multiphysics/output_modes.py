r"""
Covariance of propagating (filtered) cavity-output modes, jointly with the intracavity modes

`levisim.multiphysics.covariance` gives the steady state of the modes INSIDE the cavity. Light
that leaves the cavity is a continuum of frequencies, so a propagating optical mode has to be
defined by an envelope ξ (a temporal mode or, equivalently, a spectral filter)::

    a_ξ = ∫ ξ(ω) a_out(ω) dω/2π,        ∫ |ξ(ω)|² dω/2π = 1   ⇔   [a_ξ, a_ξ†] = 1

with levisim's Fourier convention O(ω) = ∫ O(t) e^{iωt} dt and a_out(ω) the detected output field
(cavity input-output a_out = √κ a − a_in, then a beam splitter of efficiency η that mixes in
vacuum). The quadratures Q_ξ = a_ξ + a_ξ† and P_ξ = i(a_ξ† − a_ξ) have the same normalisation as
every other mode in levisim (vacuum covariance = identity), so the covariance matrix of
(Q_ξ, P_ξ, X_b, P_b, ...) can be handed straight to `levisim.analysis.gaussian_states`.

Everything here works on a `QuadratureSystem`, the linear Langevin equations in real quadratures::

    du/dt = A u + B w(t),    ½〈{w(t), w(t')ᵀ}〉 = N δ(t − t')

Only the symmetrised noise correlation N matters for the symmetrised covariance of a linear system.
`QuadratureSystem.from_multitrap` takes it from a `MultiTrap`, and `stack_cavity_modes` joins
several single-cavity-mode MultiTraps that share the same mechanics into ONE system with several
cavity modes (e.g. two longitudinal modes driven by two tweezer lasers at different detunings,
as in Deplano et al., Science 394, 113 (2026)), which a single `MultiTrap` cannot describe.

Two independent routes give the filtered-mode covariance:

- `output_mode_covariance` integrates the cross-spectra of the output against the filter in the
  frequency domain (any filter shape, e.g. the flat window of `rectangular_filter`); the
  intracavity block is the exact Lyapunov solution.
- `cascade_lorentzian_filter` appends a virtual one-sided 'filter cavity' fed by the output field
  to the drift matrix; its intracavity mode IS the temporal mode with the Lorentzian envelope of
  `lorentzian_filter`, so a single Lyapunov solve gives the same covariance. The tests check the
  two routes against each other.

References
----------
- C. W. Gardiner & P. Zoller, *Quantum Noise*, 3rd ed. (Springer, 2004), Ch. 12 (*Cascaded Quantum Systems*)
- D. F. Walls & G. J. Milburn, *Quantum Optics*, 2nd ed. (Springer, 2008), Ch. 7 (*Input–Output Formulation of Optical Cavities*)
- C. Genes, A. Mari, P. Tombesi & D. Vitali, *Phys. Rev. A* **78**, 032316 (2008)
- Q. Deplano et al., *Nat. Commun.* **16**, 4215 (2025) & *Science* **394**, 113 (2026)
"""
from dataclasses import dataclass, field
from itertools import pairwise
import warnings

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from levisim.analysis.gaussian_states import _warn_unphysical
from levisim.core.warnings import LevisimWarning, user_stacklevel
from levisim.multiphysics.covariance import quadrature_drift_matrix, require_steady_state

__all__ = [
    'QuadratureSystem',
    'SpectralFilter',
    'add_mechanical_mode',
    'cascade_lorentzian_filter',
    'filter_norm',
    'lorentzian_filter',
    'output_mode_covariance',
    'rectangular_filter',
    'rectangular_filter_scan',
    'stack_cavity_modes',
]


# ----------------------------------------------------------------------------------------------
# LINEAR SYSTEM IN QUADRATURES
# ----------------------------------------------------------------------------------------------
@dataclass
class QuadratureSystem:
    """
    du/dt = A u + B w with ½〈{w(t), w(t')ᵀ}〉 = N δ(t − t'), in the quadrature basis
    u = (X_1, P_1, X_2, P_2, ...) with vacuum covariance = identity

    - A: (n, n) real drift matrix [2π·Hz]
    - B: (n, m) real noise-input matrix [√(2π·Hz)]
    - N: (m, m) real symmetric noise correlation (identity for vacuum inputs) [·]
    - labels: one label per mode (quadrature pair) of u
    - cavities: {label: (κ, (column of Q_in, column of P_in))} for every cavity mode whose output
      field can be detected; the input-noise columns are those of w that enter that cavity (for a
      cavity with several ports: the detected port, κ being that port's rate)
    - ports: {label: [(κ_j, (column of Q_in, column of P_in)), ...]} for a cavity mode with several
      Fabry-Perot ports (empty for single-port cavities)
    - filters: {label: (cavity, SpectralFilter, η)} for every mode that is a filter of a cavity's output
      (`cascade_lorentzian_filter`)
    """
    A: np.ndarray
    B: np.ndarray
    N: np.ndarray
    labels: list
    cavities: dict = field(default_factory=dict)
    ports: dict = field(default_factory=dict)
    filters: dict = field(default_factory=dict)

    def __post_init__(self):
        self.A = np.asarray(self.A, dtype=float)
        self.B = np.asarray(self.B, dtype=float)
        self.N = np.asarray(self.N, dtype=float)
        n, m = self.B.shape
        if self.A.shape != (n, n):
            raise ValueError(f'A has shape {self.A.shape}, expected {(n, n)}')
        if self.N.shape != (m, m):
            raise ValueError(f'N has shape {self.N.shape}, expected {(m, m)}')
        if len(self.labels) != n // 2:
            raise ValueError(f'{len(self.labels)} labels for {n // 2} modes')
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f'two modes have the same label in {self.labels}: give each its own')

    @classmethod
    def from_multitrap(cls, mtrap, cavity_label='cavity'):
        """
        The `MultiTrap`'s Linear Amplifier Model in quadratures

        A = T·A_c·T⁻¹ (levisim.multiphysics.covariance), B = diag(√γ_k) and N = diag(2n_k + 1) on
        both quadratures of each operator pair, so that B·N·Bᵀ is
        `covariance.quadrature_diffusion_matrix(mtrap)`. With brownian_bath=True, the noise of a
        motion enters its momentum alone, with √(2γ_k). Each pair's noise enters only its own
        mode, so the noise columns are in the same order as the modes.

        A cavity with Fabry-Perot ports (`Cavity.κ_ports`, `Cavity.κ_loss`) has one pair of noise
        columns per port and one for the loss channel, each entering the cavity with √κ_j (and the
        same N as the single port), so B·N·Bᵀ is unchanged; `ports[cavity_label]` lists
        (κ_j, columns) of every port and `cavities[cavity_label]` is the detected port. With the
        default single port, B is square and `ports` is empty.
        """
        mtrap._warn_if_edited()
        mtrap._warn_if_noise_is_missing()
        A = quadrature_drift_matrix(mtrap.drift_matrix)
        γ = np.asarray(mtrap.γ, dtype=float)
        factors = np.asarray(mtrap.quantum_factor_per_noise_operator, dtype=float)
        num_modes = len(γ) // 2
        per_mode_γ = np.array([γ[2*k] for k in range(num_modes)])
        per_mode_N = np.array([factors[2*k] + factors[2*k + 1] for k in range(num_modes)])
        labels = [cavity_label, *mtrap.labels]
        cavity = mtrap.cavity
        # the mechanical noise per mode: √γ on X and P (the rotating-wave bath), or √(2γ) on P alone
        # with MultiTrap(brownian_bath=True)
        brownian = getattr(mtrap, 'brownian_bath', False)
        mechanical_B = np.diag(np.sqrt(np.repeat(per_mode_γ[1:], 2)))
        if brownian:
            mechanical_B = np.diag(np.ravel([[0.0, np.sqrt(2 * γ_k)] for γ_k in per_mode_γ[1:]]))
        if getattr(cavity, 'has_default_ports', True):
            B = np.diag(np.sqrt(np.repeat(per_mode_γ, 2)))
            if brownian:
                B[2:, 2:] = mechanical_B
            N = np.diag(np.repeat(per_mode_N, 2))
            return cls(A, B, N, labels, cavities={cavity_label: (float(mtrap.cavity.κ), (0, 1))})
        rates = [float(κ_j) for κ_j in cavity.port_rates]
        channels = rates + ([cavity.κ_loss] if cavity.κ_loss > 0 else [])
        num_cavity_columns = 2 * len(channels)
        n = A.shape[0]
        B = np.zeros((n, num_cavity_columns + n - 2))
        N = np.zeros((num_cavity_columns + n - 2, num_cavity_columns + n - 2))
        for j, κ_j in enumerate(channels):
            B[0, 2*j] = B[1, 2*j + 1] = np.sqrt(κ_j)
            N[2*j, 2*j] = N[2*j + 1, 2*j + 1] = per_mode_N[0]
        B[2:, num_cavity_columns:] = mechanical_B
        N[num_cavity_columns:, num_cavity_columns:] = np.diag(np.repeat(per_mode_N[1:], 2))
        ports = [(κ_j, (2*j, 2*j + 1)) for j, κ_j in enumerate(rates)]
        detected = ports[cavity.detected_port]
        return cls(A, B, N, labels, cavities={cavity_label: detected}, ports={cavity_label: ports})

    @property
    def diffusion_matrix(self):
        """
        D = B·N·Bᵀ [2π·Hz]
        """
        return self.B @ self.N @ self.B.T

    def quadrature_indices(self, label):
        """
        (index of X, index of P) of a mode in u
        """
        k = self.labels.index(label)
        return 2*k, 2*k + 1

    def largest_growth_rate(self):
        """
        max Re λ over the eigenvalues λ of A; the steady state exists only if this is negative
        [2π·Hz]
        """
        return float(np.max(np.linalg.eigvals(self.A).real))

    def steady_state_covariance(self):
        """
        Solves A·V + V·Aᵀ + B·N·Bᵀ = 0 for the intracavity covariance; raises if A is unstable, and warns if no
        quantum state has this V (the noise that the damping or the couplings in A require is missing)
        """
        require_steady_state(self.A)
        V = solve_continuous_lyapunov(self.A, -self.diffusion_matrix)
        V = (V + V.T) / 2
        _warn_unphysical(V, 'B·N·Bᵀ lacks a noise that the damping or the couplings in A require, or two filters of one cavity overlap.')
        return V

    def transfer_matrix(self, ω):
        """
        G(ω)·B with G(ω) = (−iω − A)⁻¹, for an array of ω: shape (len(ω), n, m), u(ω) = G·B·w(ω)
        """
        ω = np.atleast_1d(np.asarray(ω, dtype=float))
        n = self.A.shape[0]
        M = -1j * ω[:, None, None] * np.eye(n)[None] - self.A[None]
        return np.linalg.solve(M, np.broadcast_to(self.B.astype(complex), (len(ω), *self.B.shape)))


def stack_cavity_modes(mtraps, cavity_labels, rtol=1e-9):
    """
    One `QuadratureSystem` with several cavity modes coupled to the same mechanical modes

    Each `MultiTrap` in `mtraps` describes the same particle(s) coupled to ONE cavity mode (its own
    κ, Δ and couplings); the result has the cavity modes first, in the order of `cavity_labels`,
    then the mechanical modes. The mechanical block of the drift matrix and the mechanical noise
    must be the same in every MultiTrap (checked to `rtol`), because they describe the same
    mechanics. Cavity modes interact only through the mechanics (no direct mode-mode coupling),
    which is the linearised coherent-scattering model with well-separated cavity modes.
    """
    systems = [QuadratureSystem.from_multitrap(mtrap, label) for mtrap, label in zip(mtraps, cavity_labels, strict=True)]
    K = len(systems)
    first = systems[0]
    # the noise columns of each system: those entering its cavity mode (one pair per port and loss
    # channel), then the mechanical ones; for single-port cavities these are columns (0, 1) and 2:
    cavity_columns = [np.flatnonzero(np.any(system.B[:2] != 0, axis=0)) for system in systems]
    mech_columns = [np.setdiff1d(np.arange(system.B.shape[1]), columns) for system, columns in zip(systems, cavity_columns)]
    for system, columns, mech in zip(systems, cavity_columns, mech_columns):
        if np.any(system.B[2:][:, columns]):
            raise ValueError('a cavity noise column also drives the mechanics')
        if np.any(system.B[:2][:, mech]):
            raise ValueError('a mechanical noise column also drives the cavity')
    first_mech = mech_columns[0]
    for system, mech in zip(systems[1:], mech_columns[1:]):
        if system.labels[1:] != first.labels[1:]:
            raise ValueError('the MultiTraps have different mechanical modes')
        for name, a, b in (('drift', system.A[2:, 2:], first.A[2:, 2:]),
                           ('noise input', system.B[2:][:, mech], first.B[2:][:, first_mech]),
                           ('noise', system.N[np.ix_(mech, mech)], first.N[np.ix_(first_mech, first_mech)])):
            if a.shape != b.shape:
                raise ValueError(f'the MultiTraps have different mechanical {name} matrices')
            scale = max(np.abs(b).max(), 1e-300)
            if np.abs(a - b).max() > rtol * scale:
                raise ValueError(f'the MultiTraps have different mechanical {name} matrices')
    num_mech = first.A.shape[0] - 2
    num_cavity_noise = sum(len(columns) for columns in cavity_columns)
    n = 2*K + num_mech
    m = num_cavity_noise + len(first_mech)
    A = np.zeros((n, n))
    B = np.zeros((n, m))
    N = np.zeros((m, m))
    A[2*K:, 2*K:] = first.A[2:, 2:]
    B[2*K:, num_cavity_noise:] = first.B[2:][:, first_mech]
    N[num_cavity_noise:, num_cavity_noise:] = first.N[np.ix_(first_mech, first_mech)]
    cavities, ports = {}, {}
    offset = 0
    for k, (system, label, columns) in enumerate(zip(systems, cavity_labels, cavity_columns)):
        c = slice(2*k, 2*k + 2)
        w = slice(offset, offset + len(columns))
        new_column = {int(old): offset + i for i, old in enumerate(columns)}
        A[c, c] = system.A[:2, :2]
        A[c, 2*K:] = system.A[:2, 2:]
        A[2*K:, c] = system.A[2:, :2]
        B[c, w] = system.B[:2][:, columns]
        N[w, w] = system.N[np.ix_(columns, columns)]
        κ, (iQ, iP) = system.cavities[label]
        cavities[label] = (κ, (new_column[iQ], new_column[iP]))
        if label in system.ports:
            ports[label] = [(κ_j, (new_column[q], new_column[p])) for κ_j, (q, p) in system.ports[label]]
        offset += len(columns)
    return QuadratureSystem(A, B, N, [*cavity_labels, *first.labels[1:]], cavities, ports)


def add_mechanical_mode(system, label, Ω, couplings, heating, damping):
    """
    The system with one more mechanical mode, coupled to cavity modes like levisim's dimensions
    with a real coupling G = g (dP_c/dt ∋ 2g·X, dp/dt ∋ 2g·Q_c)

    This is for motion that couples to the cavity through the SAME quadrature as the transverse
    modes at a node, e.g. the tweezer-axis motion projected onto a slightly tilted cavity axis. A
    `MultiTrap` z dimension instead couples with G = i·g, the node coherent-scattering phase.

    Ω: frequency [2π·Hz]; couplings: {cavity label: g} [2π·Hz]; heating: phonon heating rate
    [2π·Hz]; damping: bath damping of both quadratures, larger than 0 [2π·Hz] (the bath occupation
    is then heating/damping, as in levisim's own baths)
    """
    n, m = system.B.shape
    A = np.zeros((n + 2, n + 2))
    B = np.zeros((n + 2, m + 2))
    N = np.zeros((m + 2, m + 2))
    A[:n, :n] = system.A
    B[:n, :m] = system.B
    N[:m, :m] = system.N
    X, P = n, n + 1
    A[X, X] = A[P, P] = -damping/2
    A[X, P] = Ω
    A[P, X] = -Ω
    for cavity, g in couplings.items():
        iQ, iP = system.quadrature_indices(cavity)
        A[iP, X] += 2*g
        A[P, iQ] += 2*g
    B[X, m] = B[P, m + 1] = np.sqrt(damping)
    N[m, m] = N[m + 1, m + 1] = 2*heating/damping + 1
    return QuadratureSystem(A, B, N, [*system.labels, label], dict(system.cavities), dict(system.ports), dict(system.filters))


# ----------------------------------------------------------------------------------------------
# FILTERS (ENVELOPES OF PROPAGATING MODES)
# ----------------------------------------------------------------------------------------------
@dataclass
class SpectralFilter:
    """
    Envelope ξ(ω) of a propagating mode a_ξ = ∫ ξ(ω) a_out(ω) dω/2π = ∫ ξ̃(t) a_out(t) dt, with the temporal
    envelope ξ̃(t) = ∫ ξ(ω) e^{iωt} dω/2π

    - ξ: callable of an array of ω [2π·Hz] returning complex values [1/√(2π·Hz)]
    - support: list of (ω_lo, ω_hi) intervals outside which ξ = 0, or None for a filter without
      compact support
    - breakpoints: frequencies where ξ or its derivative jumps inside the support (integration
      panels end there)
    - description: the name of the filter in warnings
    - center, scale: for a filter without compact support, the whole real axis is integrated over
      θ ∈ (−π/2, π/2) with ω = center + scale·tan θ, so no tail is cut off [2π·Hz]
    - causal: True if the temporal envelope ξ̃(t) vanishes for t > 0 (required for equal-time
      commutation [a_ξ, b(0)] = 0 with intracavity modes), False if non-causal (e.g. a flat
      frequency window), or None if unspecified
    """
    ξ: object
    support: list = None
    breakpoints: tuple = ()
    description: str = ''
    center: float = 0.0
    scale: float = None
    causal: bool | None = None

    def __call__(self, ω):
        return self.ξ(np.asarray(ω, dtype=float))


def rectangular_filter(center, width):
    """
    Flat window ξ(ω) = √(2π/Γ_ξ) for abs(ω − center) < Γ_ξ/2, else 0 (normalised: ∫ abs(ξ)² dω/2π = 1)

    center, width [2π·Hz]. With levisim's Fourier convention a cavity mode of detuning Δ responds
    at ω = −Δ, so the Stokes sideband of a blue-detuned drive (Δ ≈ +Ω) is selected by center = −Ω.

    Note: a flat frequency window has temporal envelope ξ̃(t) ∝ e^{+i·center·t}·sinc(Γ_ξ t / 2),
    which is non-causal (half of its weight lies at t > 0). Because [a_out(t), b(0)] ≠ 0 for t > 0,
    combining it with equal-time intracavity modes at t = 0 can violate V + iΩ ≥ 0 and produce
    spurious entanglement; use `lorentzian_filter` or `cascade_lorentzian_filter` for a causal
    joint state (Genes et al., Phys. Rev. A 78, 032316 (2008)).
    """
    amplitude = np.sqrt(2*np.pi / width)
    lo, hi = center - width/2, center + width/2

    def ξ(ω):
        return np.where((ω > lo) & (ω < hi), amplitude, 0.0).astype(complex)

    return SpectralFilter(ξ, support=[(lo, hi)], description=f'rectangular(center={center:.6g}, width={width:.6g})',
                          causal=False)


def lorentzian_filter(center, width):
    """
    ξ(ω) = √γ / (γ/2 − i(ω − center)) with γ = width (normalised: ∫ abs(ξ)² dω/2π = 1)

    This is the envelope of the intracavity mode of a one-sided filter cavity of linewidth γ fed by
    the output field, da_f/dt = (−i·center − γ/2) a_f + √γ a_out (see `cascade_lorentzian_filter`):
    ξ̃(t) = √γ·e^{(i·center + γ/2)·t} for t < 0 and 0 for t > 0, i.e. a causal filter.
    center, width [2π·Hz]
    """
    def ξ(ω):
        return np.sqrt(width) / (width/2 - 1j*(ω - center))

    return SpectralFilter(ξ, support=None, description=f'lorentzian(center={center:.6g}, width={width:.6g})',
                          center=center, scale=width/2, causal=True)


def _resolved(edges, poles, points_per_panel):
    """
    The panel edges, with panels halved until `points_per_panel` Gauss-Legendre points resolve the poles of the integrand

    A mechanical line can be thousands of times narrower than the filter. For a pole at m + z·h, seen from a panel with the
    middle m and the half-length h, the error of the rule falls as ρ^(−2·points) with ln ρ = Re arccosh z (L. N. Trefethen,
    SIAM Rev. 50, 67 (2008)). A panel is short enough when that is below rounding error, exp(−37) = 1e-16; the panels then
    become shorter and shorter towards each line, and their number grows only as the logarithm of the line's width.
    """
    while True:
        middles, halves = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
        ln_ρ = np.arccosh((np.asarray(poles)[:, None] - middles) / halves).real
        coarse = 2 * points_per_panel * ln_ρ.min(axis=0) < 37
        coarse &= halves > 4 * np.spacing(np.abs(middles))      # floating-point numbers cannot resolve a narrower line
        if not coarse.any():
            return edges
        edges = np.sort(np.concatenate([edges, middles[coarse]]))


def _gauss_legendre_nodes(intervals, points_per_panel, panels_per_interval, poles=()):
    """
    Composite Gauss-Legendre nodes and weights over a list of intervals, on panels that resolve the given poles
    """
    x, w = np.polynomial.legendre.leggauss(points_per_panel)
    nodes, weights = [], []
    for lo, hi in intervals:
        edges = np.linspace(lo, hi, panels_per_interval + 1)
        if len(poles):
            edges = _resolved(edges, poles, points_per_panel)
        for a, b in pairwise(edges):
            nodes.append((b - a)/2 * x + (a + b)/2)
            weights.append((b - a)/2 * w)
    return np.concatenate(nodes), np.concatenate(weights)


def _merge_intervals(intervals):
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for lo, hi in intervals[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [tuple(interval) for interval in merged]


def _split_at(intervals, points):
    out = []
    for lo, hi in intervals:
        cuts = sorted({p for p in points if lo < p < hi})
        edges = [lo, *cuts, hi]
        out.extend(pairwise(edges))
    return out


def _tan_mapping(spectral_filter):
    """
    (center, scale) of the mapping ω = center + scale·tan θ for a filter without compact support
    """
    if spectral_filter.scale is None:
        raise ValueError('a filter without compact support needs ω_limits or a scale')
    return float(spectral_filter.center), float(spectral_filter.scale)


def _tan_mapped_nodes(center, scale, limits, breakpoints, points_per_panel, panels, poles=()):
    """
    Nodes ω = center + scale·tan θ and their weights between two frequencies `limits`, which may be infinite

    Gauss-Legendre panels in θ, so that nothing of the tails of a filter without compact support is cut off.
    """
    def θ(ω):
        with np.errstate(divide='ignore', invalid='ignore'):         # a pole at center ± i·scale is infinitely far away in θ
            return np.arctan((np.asarray(ω) - center) / scale)

    θ_poles = np.concatenate([θ(poles) + shift for shift in (-np.pi, 0, np.pi)])       # tan θ has the period π
    nodes, weights = _gauss_legendre_nodes(_split_at([tuple(θ(limits))], θ(breakpoints)), points_per_panel, panels,
                                           θ_poles[np.isfinite(θ_poles)])
    return center + scale * np.tan(nodes), weights * scale / np.cos(nodes)**2


def _filter_nodes(spectral_filter, ω_limits, points_per_panel, panels, poles=()):
    """
    Nodes and weights over the support of a filter; without compact support over ω_limits or, if None, over the whole axis
    """
    if spectral_filter.support is None and ω_limits is None:
        return _tan_mapped_nodes(*_tan_mapping(spectral_filter), (-np.inf, np.inf), spectral_filter.breakpoints,
                                 points_per_panel, panels, poles)
    intervals = spectral_filter.support if spectral_filter.support is not None else [tuple(ω_limits)]
    return _gauss_legendre_nodes(_split_at(intervals, spectral_filter.breakpoints), points_per_panel, panels, poles)


def filter_norm(spectral_filter, ω_limits=None, points_per_panel=64, panels=200):
    """
    ∫ abs(ξ(ω))² dω/2π, which is 1 for a properly normalised envelope

    The integral runs over the support of the filter. For a filter without compact support it runs over ω_limits, or by
    default over the whole axis through its tan mapping (`SpectralFilter.scale`), as in `output_mode_covariance`.
    """
    ω, weights = _filter_nodes(spectral_filter, ω_limits, points_per_panel, panels)
    return float(np.sum(weights * np.abs(spectral_filter(ω))**2) / (2*np.pi))


def _warn_shared_output(system, cavity, modes, spectral_filter, η, ω_limits=None):
    """
    Warns when one of `modes` is a filter of the same cavity's output as `spectral_filter` and the two overlap by 1 % or more

    Both filters receive the whole output field, so [a_1, a_2†] = √(η_1·η_2)·∫ ξ_1(ω) ξ_2*(ω) dω/2π instead of 0.
    """
    for label in modes:
        filtered_cavity, other, η_other = system.filters.get(label, (None, None, None))
        if filtered_cavity != cavity:
            continue
        ω, weights = _filter_nodes(spectral_filter, ω_limits, 32, 16, [other.center + 1j*other.scale])
        overlap = np.sqrt(η * η_other) * np.abs(np.sum(weights * spectral_filter(ω) * np.conjugate(other(ω)))) / (2*np.pi)
        if overlap < 0.01:
            continue
        warnings.warn(
            f'{spectral_filter.description or "this filter"} receives the same output field of {cavity!r} as the filter '
            f'{label!r}, and their modes overlap: |[a_1, a_2†]| = {overlap:.2g}, not 0 as for independent modes. Their joint '
            'covariance can violate V + iΩ >= 0 and show entanglement that does not exist, even for an empty cavity. Each '
            'filter alone with the intracavity modes is right; for the two together choose filters whose distance is much '
            'larger than their widths.',
            LevisimWarning,
            stacklevel=user_stacklevel(),
        )


# ----------------------------------------------------------------------------------------------
# COVARIANCE OF PROPAGATING AND INTRACAVITY MODES
# ----------------------------------------------------------------------------------------------
def _output_transfer(system, cavity, ω, η, *, return_transfer=False):
    """
    Detected output quadratures (Q_out, P_out)(ω) = R(ω)·(w, v) of one cavity, shape (len(ω), 2, m + 2)

    a_out = √η (√κ a − a_in) + √(1 − η) a_v, i.e. in quadratures y = √η(√κ u_c − w_c) + √(1 − η) v,
    with v the two quadratures of the loss vacuum (appended after the m system noise columns).
    When ``return_transfer=True``, returns ``(R, GB)`` so callers reuse ``system.transfer_matrix(ω)``.
    """
    κ, (iQ_in, iP_in) = system.cavities[cavity]
    iQ, iP = system.quadrature_indices(cavity)
    GB = system.transfer_matrix(ω)
    m = system.B.shape[1]
    R = np.zeros((len(GB), 2, m + 2), dtype=complex)
    R[:, :, :m] = np.sqrt(η) * np.sqrt(κ) * GB[:, [iQ, iP], :]
    R[:, 0, iQ_in] -= np.sqrt(η)
    R[:, 1, iP_in] -= np.sqrt(η)
    R[:, 0, m] = np.sqrt(1 - η)
    R[:, 1, m + 1] = np.sqrt(1 - η)
    return (R, GB) if return_transfer else R


def _filtered_rows(spectral_filter, ω):
    """
    Rows h(ω) with (Q_ξ, P_ξ) = ∫ h(ω)·(Q_out, P_out)(ω) dω/2π, shape (len(ω), 2, 2)

    a_out(ω) = (Q + iP)/2 and a_out†(ω) = (Q − iP)/2 (transforms of the Hermitian quadratures), so
    with ξ̄(ω) = ξ*(−ω): Q_ξ = ∫ [½(ξ + ξ̄) Q + ½i(ξ − ξ̄) P], P_ξ = ∫ [−½i(ξ − ξ̄) Q + ½(ξ + ξ̄) P].
    """
    ξ = spectral_filter(ω)
    ξ_bar = np.conjugate(spectral_filter(-ω))
    h = np.empty((len(ω), 2, 2), dtype=complex)
    h[:, 0, 0] = (ξ + ξ_bar) / 2
    h[:, 0, 1] = 1j * (ξ - ξ_bar) / 2
    h[:, 1, 0] = -1j * (ξ - ξ_bar) / 2
    h[:, 1, 1] = (ξ + ξ_bar) / 2
    return h


def output_mode_covariance(system, cavity, spectral_filter, η=1.0, modes=None, ω_limits=None,
                           points_per_panel=32, panels=16, extra_breakpoints=(), *, warn_noncausal=True):
    """
    Joint covariance of the filtered output mode of `cavity` and intracavity modes

    Returns V for u = (Q_ξ, P_ξ, X_1, P_1, ...) with the intracavity modes `modes` (labels of
    `system`, default: all modes except `cavity`) after the filtered mode; vacuum = identity.

    - intracavity block: exact Lyapunov solution (`QuadratureSystem.steady_state_covariance`)
    - filtered-mode block and its cross-correlations with the intracavity modes:
      V_kl = ∫ Re[r_k(ω)* N r_l(ω)ᵀ] dω/2π with r the transfer rows from the noise to each
      observable, by composite Gauss-Legendre quadrature over the filter's support and its mirror
      image (ξ*(−ω) enters P_ξ and Q_ξ). Equal-time intracavity quadratures have r = e_i·G(ω)·B.
      The panels resolve every line of the system, however narrow it is compared with the filter.

    - η: detection efficiency (the losses mix vacuum into the detected field) [·]
    - ω_limits: (ω_lo, ω_hi) to integrate over when the filter has no compact support; by default
      such a filter is integrated over the whole axis through its tan mapping (`SpectralFilter.scale`) [2π·Hz]
    - points_per_panel, panels: Gauss-Legendre points per panel, and panels per interval between breakpoints before the
      lines of the system divide them further
    - extra_breakpoints: frequencies to start new integration panels at, for structure of the filter itself (the lines of
      the system need none)
    - warn_noncausal: emit a `LevisimWarning` when a non-causal filter (`spectral_filter.causal is False`,
      such as `rectangular_filter`) is combined with equal-time intracavity modes, since temporal
      weight at t > 0 breaks [a_ξ, b(0)] = 0 and can violate V + iΩ ≥ 0
    """
    if modes is None:
        modes = [label for label in system.labels if label != cavity]
    V_cavity = system.steady_state_covariance()
    state_indices = np.ravel([system.quadrature_indices(label) for label in modes]).astype(int)
    _warn_shared_output(system, cavity, modes, spectral_filter, η, ω_limits)
    if warn_noncausal and len(state_indices) > 0 and spectral_filter.causal is False:
        warnings.warn(
            f'output_mode_covariance: {spectral_filter.description or "spectral_filter"} is non-causal '
            '(has temporal support at t > 0 where [a_out(t), b(0)] != 0), so the equal-time joint '
            'covariance with intracavity modes can violate V + iΩ >= 0 and report spurious entanglement; '
            'use lorentzian_filter or cascade_lorentzian_filter for a physical joint state '
            '(pass warn_noncausal=False to silence).',
            LevisimWarning,
            stacklevel=user_stacklevel(),
        )

    poles = 1j * np.linalg.eigvals(system.A)            # of G(ω) = (−iω − A)⁻¹: a line at ±Im λ with the half-width abs(Re λ)
    base_points = [*spectral_filter.breakpoints, *extra_breakpoints]
    points = [*base_points, *[-p for p in base_points]]
    if spectral_filter.support is not None:
        intervals = list(spectral_filter.support) + [(-hi, -lo) for lo, hi in spectral_filter.support]
        # Preserve every raw support endpoint (and its mirror) as a panel boundary BEFORE merging
        # so overlapping support/mirror intervals (e.g. |center| < width/2) never integrate across
        # interior step discontinuities.
        for lo, hi in spectral_filter.support:
            points.extend((lo, hi, -lo, -hi))
        intervals = _split_at(_merge_intervals(intervals), points)
        ω, weights = _gauss_legendre_nodes(intervals, points_per_panel, panels, poles)
    elif ω_limits is not None:
        intervals = _split_at([tuple(ω_limits)], points)
        ω, weights = _gauss_legendre_nodes(intervals, points_per_panel, panels, poles)
    else:
        center, scale = _tan_mapping(spectral_filter)
        c = abs(center)
        # The axis is split at ω = 0, so that ξ(ω) and its mirror image ξ̄(ω) = ξ*(−ω), centred at ±c, are each resolved
        # by their own tan mapping.
        halves = [(-c, (-np.inf, 0.0)), (c, (0.0, np.inf))] if c > 0 else [(0.0, (-np.inf, np.inf))]
        parts = [_tan_mapped_nodes(c_half, scale, limits, [c_half, *points], points_per_panel, panels, poles)
                 for c_half, limits in halves]
        ω, weights = (np.concatenate(part) for part in zip(*parts))

    m = system.B.shape[1]
    R, GB = _output_transfer(system, cavity, ω, η, return_transfer=True)
    r_filtered = np.einsum('wij,wjk->wik', _filtered_rows(spectral_filter, ω), R)
    r_state = np.zeros((len(ω), len(state_indices), m + 2), dtype=complex)
    r_state[:, :, :m] = GB[:, state_indices, :]

    N_total = np.zeros((m + 2, m + 2))
    N_total[:m, :m] = system.N
    N_total[m:, m:] = np.eye(2)

    def integrate(r_k, r_l):
        integrand = np.conjugate(r_k) @ N_total @ r_l.transpose(0, 2, 1)
        return np.einsum('w,wij->ij', weights, integrand).real / (2*np.pi)

    V_ff = integrate(r_filtered, r_filtered)
    V_fs = integrate(r_filtered, r_state)
    V_fs_mirror = integrate(r_state, r_filtered).T
    V_fs = (V_fs + V_fs_mirror) / 2

    num = 2 + len(state_indices)
    V = np.zeros((num, num))
    V[:2, :2] = (V_ff + V_ff.T) / 2
    V[:2, 2:] = V_fs
    V[2:, :2] = V_fs.T
    V[2:, 2:] = V_cavity[np.ix_(state_indices, state_indices)]
    return V


def rectangular_filter_scan(system, cavity, center, widths, η=1.0, modes=None, points_per_panel=16, max_panel_width=None,
                            *, warn_noncausal=True):
    """
    `output_mode_covariance` for rectangular windows of several widths around one center, at the
    cost of one evaluation of the transfer matrix

    The flat window has amplitude √(2π/Γ_ξ), so its filtered-mode block scales as 2π/Γ_ξ and the
    cross-correlations as √(2π/Γ_ξ) times integrals of the unit window. Those integrals are summed
    panel by panel, with a panel edge at every window edge center ± Γ_ξ/2, and reused for every width.
    Returns an array of shape (len(widths), 2 + 2·len(modes), 2 + 2·len(modes)), in the order of
    `widths`. max_panel_width: longest panel [2π·Hz] (default: an eighth of the smallest width); the panels
    around the lines of the system are as short as these need. A window that reaches ω = 0, where it would
    overlap with its mirror image, raises a ValueError.

    Note: rectangular frequency windows are non-causal (temporal weight at t > 0), so combining
    them with equal-time intracavity modes can violate V + iΩ ≥ 0; pass ``warn_noncausal=False``
    to silence the warning.
    """
    widths = np.atleast_1d(np.asarray(widths, dtype=float))
    if not np.all(widths > 0):
        raise ValueError('widths must be positive')
    if modes is None:
        modes = [label for label in system.labels if label != cavity]
    half_max = widths.max() / 2
    if not abs(center) > half_max:
        raise ValueError('the window and its mirror image overlap (|center| <= largest width/2)')
    if max_panel_width is None:
        max_panel_width = widths.min() / 8
    V_cavity = system.steady_state_covariance()
    state_indices = np.ravel([system.quadrature_indices(label) for label in modes]).astype(int)
    _warn_shared_output(system, cavity, modes, rectangular_filter(center, widths.max()), η)
    if warn_noncausal and len(state_indices) > 0:
        warnings.warn(
            'rectangular_filter_scan: rectangular frequency filters are non-causal '
            '(temporal support at t > 0 where [a_out(t), b(0)] != 0), so the equal-time joint '
            'covariance with intracavity modes can violate V + iΩ >= 0 and report spurious entanglement; '
            'use lorentzian_filter or cascade_lorentzian_filter for a physical joint state '
            '(pass warn_noncausal=False to silence).',
            LevisimWarning,
            stacklevel=user_stacklevel(),
        )
    m = system.B.shape[1]

    offsets = np.unique(np.concatenate([[0.0], widths/2, -widths/2]))
    # the lines lie at ±Im λ, in pairs, so the panels that resolve them in the window also do in its mirror image
    poles = 1j * np.linalg.eigvals(system.A) - center
    panels = []
    for lo, hi in pairwise(offsets):
        num = max(1, int(np.ceil((hi - lo) / max_panel_width)))
        panels.extend(pairwise(_resolved(np.linspace(lo, hi, num + 1), poles, points_per_panel)))
    panels = np.array(panels)                       # offsets from the center
    x, w = np.polynomial.legendre.leggauss(points_per_panel)
    nodes = (panels[:, 1:2] - panels[:, 0:1])/2 * x[None] + panels.mean(axis=1)[:, None]
    weights = (panels[:, 1:2] - panels[:, 0:1])/2 * w[None]
    num_panels = len(panels)

    N_total = np.zeros((m + 2, m + 2))
    N_total[:m, :m] = system.N
    N_total[m:, m:] = np.eye(2)

    # per panel: the window part (ξ = 1 at center + offset) and its mirror (ξ̄ = 1 at −center − offset)
    I_ff = np.zeros((num_panels, 2, 2))
    I_fs = np.zeros((num_panels, 2, len(state_indices)))
    for sign in (+1, -1):
        ω = (sign * (center + nodes)).ravel()
        R, GB = _output_transfer(system, cavity, ω, η, return_transfer=True)
        ξ = np.ones_like(ω, dtype=complex) if sign > 0 else np.zeros_like(ω, dtype=complex)
        ξ_bar = 1 - ξ
        h = np.empty((len(ω), 2, 2), dtype=complex)
        h[:, 0, 0] = (ξ + ξ_bar) / 2
        h[:, 0, 1] = 1j * (ξ - ξ_bar) / 2
        h[:, 1, 0] = -1j * (ξ - ξ_bar) / 2
        h[:, 1, 1] = (ξ + ξ_bar) / 2
        r_filtered = np.einsum('wij,wjk->wik', h, R)
        r_state = np.zeros((len(ω), len(state_indices), m + 2), dtype=complex)
        r_state[:, :, :m] = GB[:, state_indices, :]
        ww = weights.ravel()
        ff = np.conjugate(r_filtered) @ N_total @ r_filtered.transpose(0, 2, 1)
        fs = np.conjugate(r_filtered) @ N_total @ r_state.transpose(0, 2, 1)
        sf = (np.conjugate(r_state) @ N_total @ r_filtered.transpose(0, 2, 1)).transpose(0, 2, 1)
        I_ff += (ww[:, None, None] * ff).reshape(num_panels, points_per_panel, 2, 2).sum(axis=1).real
        I_fs += (ww[:, None, None] * (fs + sf) / 2).reshape(num_panels, points_per_panel, 2, -1).sum(axis=1).real

    out = np.zeros((len(widths), 2 + len(state_indices), 2 + len(state_indices)))
    middles = panels.mean(axis=1)
    for i, width in enumerate(widths):
        inside = np.abs(middles) < width/2
        amplitude = np.sqrt(2*np.pi / width)
        V_ff = amplitude**2 * I_ff[inside].sum(axis=0) / (2*np.pi)
        V_fs = amplitude * I_fs[inside].sum(axis=0) / (2*np.pi)
        out[i, :2, :2] = (V_ff + V_ff.T) / 2
        out[i, :2, 2:] = V_fs
        out[i, 2:, :2] = V_fs.T
        out[i, 2:, 2:] = V_cavity[np.ix_(state_indices, state_indices)]
    return out


def cascade_lorentzian_filter(system, cavity, center, width, η=1.0, label='filter'):
    """
    The system plus a virtual one-sided filter cavity driven by the detected output of `cavity`

    da_f/dt = (−i·center − γ/2) a_f + √γ a_out with γ = width and
    a_out = √η(√κ a − a_in) + √(1 − η) a_v: the filter cavity does not act back on the system (it is
    cascaded), and in the steady state a_f is exactly the propagating mode with the envelope
    `lorentzian_filter(center, width)`. Its covariance with the intracavity modes then follows from
    one Lyapunov solve of the returned (larger) system, with the filter mode last, labelled `label`.
    center, width [2π·Hz]

    A second filter on the same cavity receives the same whole output field as the first. Two such modes are independent
    only as far as their envelopes are orthogonal: [a_1, a_2†] = √(η_1·η_2)·∫ ξ_1 ξ_2* dω/2π, whose modulus is
    √(η_1·η_2·γ_1·γ_2)/abs((γ_1 + γ_2)/2 + i(center_1 − center_2)). From 1 % on, a `LevisimWarning` gives this overlap,
    because the joint covariance of overlapping filters can show entanglement even for an empty cavity. (Filters in series,
    the second fed by the light that leaves the first, would be independent, but the first filter would then shape the
    second mode and the result would depend on their order.) Filters on different cavities are always independent.
    """
    spectral_filter = lorentzian_filter(center, width)
    _warn_shared_output(system, cavity, system.labels, spectral_filter, η)
    κ, (iQ_in, iP_in) = system.cavities[cavity]
    iQ, iP = system.quadrature_indices(cavity)
    n, m = system.B.shape
    γ = width
    A = np.zeros((n + 2, n + 2))
    B = np.zeros((n + 2, m + 2))
    N = np.zeros((m + 2, m + 2))
    A[:n, :n] = system.A
    B[:n, :m] = system.B
    N[:m, :m] = system.N
    N[m:, m:] = np.eye(2)
    # filter cavity in quadratures: d(Q_f, P_f)/dt = [[-γ/2, center], [-center, -γ/2]]·(Q_f, P_f) + √γ·y
    A[n:, n:] = [[-γ/2, center], [-center, -γ/2]]
    A[n, iQ] = np.sqrt(γ * η * κ)
    A[n + 1, iP] = np.sqrt(γ * η * κ)
    # y also contains -√η·(input quadratures of the cavity), i.e. -√η times those rows of B·w
    B[n, :m] = -np.sqrt(γ * η) * _input_rows(system, iQ_in)
    B[n + 1, :m] = -np.sqrt(γ * η) * _input_rows(system, iP_in)
    B[n, m] = np.sqrt(γ * (1 - η))
    B[n + 1, m + 1] = np.sqrt(γ * (1 - η))
    filters = {**system.filters, label: (cavity, spectral_filter, η)}
    return QuadratureSystem(A, B, N, [*system.labels, label], dict(system.cavities), dict(system.ports), filters)


def _input_rows(system, column):
    """
    Unit row selecting one input-noise column of w
    """
    row = np.zeros(system.B.shape[1])
    row[column] = 1.0
    return row
