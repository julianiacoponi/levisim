"""
The focus of a lens as a trap, with all three components of its light (VectorialTweezer)

`Tweezer` describes the light of a focus by a Gaussian with two waists, polarised across the beam. A
`VectorialTweezer` takes the field of a `FocussingOptics`, which solves Maxwell's equations for a lens of
any NA. It is the element for radially and azimuthally polarised light, whose focus no Gaussian describes: on
the axis the first is polarised along the beam, and the second is dark.

References:

- Focal fields of radially and azimuthally polarised beams: K. S. Youngworth & T. G. Brown, *Opt. Express* **7**,
  77 (2000).
- Force on a dipole in any field: P. C. Chaumet & M. Nieto-Vesperinas, *Opt. Lett.* **25**, 1065 (2000).
- Photon recoil of a dipole in a focus: V. Jain et al., *Phys. Rev. Lett.* **116**, 243601 (2016);
  F. Tebbenjohanns, M. Frimmer & L. Novotny, *Phys. Rev. A* **100**, 043821 (2019).
- A silica nanoparticle in a radially polarised trap, feedback-cooled in high vacuum: F. Almeida, M. Rademacher,
  J. M. H. Gosling & P. F. Barker, arXiv:2609.31068 (2026).
"""

import numpy as np

from levisim.core.constants import ħ, ε0, π
from levisim.core.units import mW, nm, μm
from levisim.core.utils import state_token
from levisim.physics.fields.base import ForceElement
from levisim.physics.focussing_optics import FocussingOptics

__all__ = ['VectorialTweezer']


class VectorialTweezer(ForceElement):
    """
    An optical trap made of the full focal field of a lens, for linear, radial or azimuthal polarisation::

        light = FocussingOptics(polarisation='radial', Power=1*Watt, λ=1064*nm, NA=0.77)
        trap = Trap(fields=[VectorialTweezer(light)], particle=Bead(r=70*nm))

    A sphere much smaller than the wavelength is a dipole p = α_eff E in the light. The cycle-averaged force ::

        F_i = ½ Re(p_j* ∂_i E_j) = ¼ Re(α_eff) ∂_i |E|² + ½ Im(α_eff) Im(E_j* ∂_i E_j)

    is a gradient force and a scattering force (radiation pressure).

    Keyword arguments:

    - optics [FocussingOptics()]: the lens and its light. The beam travels along +z, and linear light is polarised
      along x (that of a `Tweezer` along y)
    - scattering_force [False]: whether `force` contains the scattering force. As with a `Tweezer`, it is left out
      by default. It moves the equilibrium downstream (`Trap.find_equilibrium`)

    Photon recoil (`noise`) is part of the simulations, `Trap.theory` and `Trap.T_eff`, unlike that of a `Tweezer`,
    unless the attribute noise_in_simulation is set to False; `photon_recoil_heating_rates` gives its rates. The
    quantities that `Trap` derives from the waists of a Gaussian beam (`Trap.tweezer`, `U_depth`, `z_eq`, ...) do
    not exist for this element.

    What the model leaves out:

    - The size of the particle; `Trap` gives a LevisimWarning for k·r > 1. The exact (Lorenz-Mie) frequencies of a
      sphere of index 1.45 in radial light (NA 0.77) are 1 % lower across the beam and 2 % higher along it at
      k·r = 0.5, and 7 % lower and 6 % higher at k·r = 1.
    - Other particles than spheres of an isotropic material: they raise a ValueError, since the light would
      also turn them.
    """

    noise_in_simulation = True
    _state_children = ('optics',)

    def __init__(self, optics=None, scattering_force=False):
        if optics is None:
            optics = FocussingOptics()
        if not isinstance(optics, FocussingOptics):
            raise TypeError(f'optics must be a FocussingOptics instance, not {type(optics).__name__}')
        self.optics = optics
        self.scattering_force = bool(scattering_force)

    @property
    def is_conservative(self):
        """Whether `force` is the gradient force alone, minus the gradient of `potential` [bool]"""
        return not self.scattering_force

    @property
    def finite_difference_step(self):
        """
        1e-4 of the wavelength in the medium
        [m]
        """
        return 1e-4 * 2*π / self.optics.k

    def missing_physics(self, particle):
        """A message if the particle is too large for a point dipole, k·r > 1 with r the radius of its volume, else ''"""
        try:
            r = (3 * particle.V / (4*π))**(1/3)
        except ValueError:  # a TabulatedParticle without a volume
            return ''
        kr = self.optics.k * r
        if kr <= 1:
            return ''
        return (
            f'the particle has k·r = {kr:.3g} > 1 in the light of the {self.label} (r = {r / μm:.3g} μm), but its forces'
            ' and photon recoil are those of a point dipole, valid for k·r ≪ 1'
        )

    def effective_polarisability(self, particle):
        """
        Scalar polarisability of the particle in the medium of the lens, with the radiation reaction
        (`FocussingOptics.effective_polarisability_tensor`); a ValueError if it depends on the direction
        [complex Fm²]
        """
        state = state_token(particle), state_token(self.optics)
        cached = self.__dict__.get('_polarisability_cache')     # (in __dict__: the state of the element stays the same)
        if cached is None or cached[0] is not particle or cached[1] != state:
            α = self.optics.effective_polarisability_tensor(particle)
            if not np.allclose(α, α[0, 0] * np.eye(3), rtol=1e-9, atol=1e-9 * abs(α[0, 0])):
                raise ValueError(
                    f'{self.label} describes spheres of an isotropic material only, but the polarisability of this'
                    f' {type(particle).__name__} depends on the direction'
                )
            cached = self.__dict__['_polarisability_cache'] = particle, state, complex(α[0, 0])
        return cached[2]

    def potential(self, r, particle):
        """
        Cycle-averaged energy of the dipole in the light, ``-(Re α_eff/4) |E(r)|²``, whose gradient is the gradient force
        [J]
        """
        E = self.optics._E0_components(*r)
        return -self.effective_polarisability(particle).real / 4 * float(np.vdot(E, E).real)

    def force(self, r, t, particle):
        """
        Force on the particle at r (t is not used): the gradient force, and the scattering force if `scattering_force` is set
        [N]
        """
        α = self.effective_polarisability(particle)
        E_dE = self.optics._E0_dot_gradient(*r)
        F = α.real / 2 * E_dE.real
        return F + α.imag / 2 * E_dE.imag if self.scattering_force else F

    def noise(self, particle):
        """
        Photon-recoil force noise of the light that a particle at the focus scatters and absorbs, two-sided ::

            S_ij = ½ ħ Im(α_eff) Re(∂_i E·∂_j E*) + ħ k⁵ |α_eff|²/(60π ε0 ε_r) · (2 δ_ij |E|² - Re(E_i E_j*))

        The first term comes from the photons taken from the beam, whose momenta are spread over the
        directions within the lens; the second from the emission pattern of the dipole, which is weakest along
        the dipole. A dark focus has only the first. For linear polarisation and a small NA this is `Tweezer.noise`.
        [N²/Hz]
        """
        optics, α = self.optics, self.effective_polarisability(particle)
        E, gradient = np.array(optics._E0_components(0.0, 0.0, 0.0)), optics._E0_gradient(0.0, 0.0, 0.0)
        taken = ħ / 2 * α.imag * np.real(gradient @ gradient.conj().T)
        emitted = 2 * np.vdot(E, E).real * np.eye(3) - np.real(np.outer(E, E.conj()))
        return taken + ħ * optics.k**5 * abs(α)**2 / (60*π * ε0 * optics.εr) * emitted

    def photon_recoil_heating_rates(self, particle, Ωj):
        """
        Rates at which the photon recoil heats the motion at the frequencies Ωj = {'x': Ωx, ...}, as `Trap.Ωj` gives
        them: S_jj/(2 m ħ Ωj) with the force noise S of `noise`
        [phonons/s]
        """
        S = dict(zip('xyz', np.diag(self.noise(particle))))
        with np.errstate(divide='ignore'):   # inf along an axis without a trap frequency
            return {axis: S[axis] / (2 * particle.m * ħ * np.float64(Ω)) for axis, Ω in Ωj.items()}

    def __repr__(self):
        optics = self.optics
        return (
            f'VectorialTweezer({optics.polarisation} polarisation, Power={optics.Power / mW:.6g} mW, λ={optics.λ / nm:.6g} nm, '
            f'NA={optics.NA:.6g}, f0={optics.f0:.3g}, scattering_force={self.scattering_force})'
        )
