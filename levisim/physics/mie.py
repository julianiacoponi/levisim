"""
Mie theory for spheres beyond the dipole limit (optional backend: ``pip install levisim[mie]``)

levisim's particles use the quasi-static (Rayleigh) dipole polarisability with the radiation
reaction, α_eff = α/(1 - i k³α/(6πε0)), which is accurate while the field is uniform across the sphere,
outside and inside: the size parameter x = k r and ``|n| x`` (n the refractive index of the sphere) must
both be small. For silicon and metals the second is the stricter condition, and the absorption fails
first (gold of 40 nm at 1064 nm: x = 0.24, ``|n| x`` = 1.7, σ_abs half of the exact value). Most of what the
dipole model leaves out there is absorbed by the magnetic dipole b₁, in a metal by the eddy currents that
the magnetic field of the light drives: for ``|n| x → 0`` it is ``x²|εr + 2|²/90`` of the absorption by the
electric dipole, 2.3 % for gold of 5 nm.
For larger spheres this module evaluates the exact Mie solution with the `miepython` package
(Prahl, MIT licence, https://github.com/scottprahl/miepython) and gives

- the extinction, scattering and absorption cross sections σ = Q π r² (summing all multipoles)
- the dipole-equivalent polarisability from the electric-dipole Mie coefficient a₁ ::

      α_Mie = 6πi ε0 a₁ / k³

  which includes the radiation reaction exactly and reduces to α_eff for x → 0
  (a₁ ≈ -i(2x³/3)(εr - 1)/(εr + 2) + ...). It is the polarisability that sets the gradient force on
  a sphere in a weakly focused beam as long as the higher multipoles (b₁, a₂, ...) are negligible.

Conventions: C. F. Bohren & D. R. Huffman, *Absorption and Scattering of Light by Small Particles*
(Wiley, 1983), Ch. 4 (Mie scattering by a sphere), with levisim's e^{-iωt} time dependence, so an
absorbing material has Im εr > 0 and Im α > 0. miepython takes the refractive index as m = n - iκ,
so the conjugate of levisim's index is passed; the time dependence of the coefficients it returns
depends on its version and settings and is detected (`mie_coefficients`). The sphere is in vacuum
(or a dilute gas).

Agreement with the dipole model for the default bead (r = 60.1 nm, εr = 1.98, λ = 1064 nm,
x ≈ 0.355): see `compare_with_dipole` and the "Particles and materials" concepts page.
"""
from dataclasses import dataclass

import numpy as np

from levisim.core.constants import ε0, π
from levisim.physics.material import _as_permittivity_value

__all__ = [
    'MieComparison',
    'compare_with_dipole',
    'dipole_cross_sections',
    'mie_available',
    'mie_coefficients',
    'mie_cross_sections',
    'mie_dipole_polarisability',
]

_INSTALL_HINT = 'the Mie backend needs miepython: pip install "levisim[mie]" (or pip install miepython)'


def _miepython():
    try:
        import miepython
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(_INSTALL_HINT) from error
    return miepython


def mie_available():
    """Whether the optional Mie backend (miepython) can be imported [bool]"""
    try:
        _miepython()
    except ImportError:
        return False
    return True


def _refractive_index(εr):
    """√εr with Im n ≥ 0 (levisim's e^{-iωt}) for a scalar εr; anisotropic and gain materials are refused"""
    if np.ndim(εr) != 0:
        raise ValueError('Mie theory is for isotropic spheres; this material has a tensor permittivity')
    n = np.sqrt(complex(_as_permittivity_value(εr)))
    return n if n.imag >= 0 else -n


def mie_coefficients(r, εr, λ, n_max=None):
    """
    The Mie coefficients (a_n, b_n), n = 1, 2, ..., of a sphere of radius r [m] and relative
    permittivity εr in vacuum at vacuum wavelength λ [m], in Bohren and Huffman's convention for
    e^{-iωt} (Re a_n ≥ 0 and Re b_n ≥ 0 for passive spheres). n_max truncates the series (default:
    miepython's Wiscombe criterion, about x + 4x^(1/3) + 2 terms).
    [·]
    """
    miepython = _miepython()
    n = _refractive_index(εr)
    x = 2*π * float(r) / float(λ)
    a, b = miepython.coefficients(np.conj(n), x, n_pole=0 if n_max is None else int(n_max))
    a, b = np.atleast_1d(np.asarray(a, dtype=complex)), np.atleast_1d(np.asarray(b, dtype=complex))
    # miepython returns the coefficients for e^{-iωt} before version 3.4 and their conjugates (e^{+iωt}) from
    # 3.4 on, unless its set_time_convention switches back. The sign of Im a_1 of a small lossless sphere,
    # negative for e^{-iωt} (a_1 ≈ -i(2x³/3)(m² - 1)/(m² + 2)), tells which one is active
    if np.ravel(miepython.coefficients(1.5 + 0j, 0.1)[0])[0].imag > 0:
        a, b = np.conj(a), np.conj(b)
    return a, b


def mie_cross_sections(r, εr, λ):
    """
    Extinction, scattering and absorption cross sections of the sphere from all Mie multipoles ::

        σ_ext = (2π/k²) Σ (2n + 1) Re(a_n + b_n),   σ_sca = (2π/k²) Σ (2n + 1)(|a_n|² + |b_n|²)

    Returns {'σ_ext', 'σ_sca', 'σ_abs'} [m²].
    """
    a, b = mie_coefficients(r, εr, λ)
    k = 2*π / float(λ)
    order = 2 * np.arange(1, a.size + 1) + 1
    σ_ext = 2*π / k**2 * float(np.sum(order * (a + b).real))
    σ_sca = 2*π / k**2 * float(np.sum(order * (np.abs(a)**2 + np.abs(b)**2)))
    return {'σ_ext': σ_ext, 'σ_sca': σ_sca, 'σ_abs': σ_ext - σ_sca}


def mie_dipole_polarisability(r, εr, λ):
    """
    Dipole-equivalent polarisability of the sphere from the electric-dipole Mie coefficient,
    α_Mie = 6πi ε0 a₁/k³ (radiation reaction included)
    [complex Fm²]
    """
    a, _ = mie_coefficients(r, εr, λ, n_max=1)
    k = 2*π / float(λ)
    return complex(6j * π * ε0 * a[0] / k**3)


def dipole_cross_sections(α_eff, λ):
    """
    Cross sections of a point dipole with effective polarisability α_eff [Fm²] at vacuum wavelength
    λ [m] ::

        σ_ext = k Im(α_eff)/ε0,   σ_sca = k⁴|α_eff|²/(6π ε0²)

    (equal for a lossless particle once α_eff includes the radiation reaction, the optical theorem).
    Returns {'σ_ext', 'σ_sca', 'σ_abs'} [m²].
    """
    k = 2*π / float(λ)
    σ_ext = k * float(np.imag(α_eff)) / ε0
    σ_sca = k**4 * float(np.abs(α_eff))**2 / (6*π * ε0**2)
    return {'σ_ext': σ_ext, 'σ_sca': σ_sca, 'σ_abs': σ_ext - σ_sca}


@dataclass(frozen=True)
class MieComparison:
    """
    Mie theory against levisim's dipole model for one sphere (`compare_with_dipole`)

    - r, λ, εr, x = k r: the sphere and the light
    - α_dipole: Clausius-Mossotti with radiation reaction (`Particle.polarisability_tensor`) [Fm²]
    - α_mie: 6πi ε0 a₁/k³ [Fm²]
    - mie, dipole: the cross sections {'σ_ext', 'σ_sca', 'σ_abs'} [m²]
    - multipole_fraction: the share of σ_sca not in the electric dipole a₁,
      ``1 - 3|a₁|²/Σ(2n+1)(|a_n|²+|b_n|²)`` [·]

    The ratios are those of the dipole model to Mie theory. For a metal look at `absorption_ratio` too: with
    gold of 20 nm at 1064 nm the polarisability and the scattering agree to 1 and 2 %, but the dipole
    model absorbs 26 % less.
    """
    r: float
    λ: float
    εr: complex
    x: float
    α_dipole: complex
    α_mie: complex
    mie: dict
    dipole: dict
    multipole_fraction: float

    @property
    def polarisability_ratio(self):
        """Re α_dipole / Re α_Mie, the ratio that sets the trap stiffness [·]"""
        return self.α_dipole.real / self.α_mie.real

    @property
    def scattering_ratio(self):
        """σ_sca(dipole)/σ_sca(Mie), the ratio that sets the recoil heating [·]"""
        return self.dipole['σ_sca'] / self.mie['σ_sca']

    @property
    def extinction_ratio(self):
        """σ_ext(dipole)/σ_ext(Mie), the ratio that sets the scattering force of a small sphere [·]"""
        return self.dipole['σ_ext'] / self.mie['σ_ext']

    @property
    def absorption_ratio(self):
        """σ_abs(dipole)/σ_abs(Mie), the ratio that sets the heating by the light (NaN for a lossless sphere) [·]"""
        return self.dipole['σ_abs'] / self.mie['σ_abs'] if self.εr.imag else np.nan


def compare_with_dipole(sphere, λ=None):
    """
    Compares Mie theory with levisim's dipole model for a `Sphere` (at its λ by default)
    [MieComparison]
    """
    λ = sphere.λ if λ is None else float(λ)
    εr = sphere.material.εr(λ)
    α_dipole = complex(np.asarray(sphere.polarisability_tensor(λ, radiation_reaction=True))[0, 0])
    a, b = mie_coefficients(sphere.r, εr, λ)
    order = 2 * np.arange(1, a.size + 1) + 1
    total = float(np.sum(order * (np.abs(a)**2 + np.abs(b)**2)))
    return MieComparison(
        r=sphere.r,
        λ=λ,
        εr=complex(εr),
        x=2*π * sphere.r / λ,
        α_dipole=α_dipole,
        α_mie=mie_dipole_polarisability(sphere.r, εr, λ),
        mie=mie_cross_sections(sphere.r, εr, λ),
        dipole=dipole_cross_sections(α_dipole, λ),
        multipole_fraction=1 - 3 * float(np.abs(a[0]))**2 / total,
    )
