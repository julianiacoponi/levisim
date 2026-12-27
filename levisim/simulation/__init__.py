"""
levisim.simulation
==================
Stochastic time-domain simulations

- `StochasticSimulation` (base.py): time axis, seeding, chunked noise, integrators, recording
- `FreeSpaceSimulation` (free_space.py): a bead in a free-space tweezer trap
- `MultiParticleFreeSpaceSimulation` (multi_particle.py): several free-space traps whose particles
  interact (levisim.physics.interactions)
- `RigidBodySimulation` (rigid_body.py): translation and rotation of one rigid particle (quaternion
  orientation, torques, rotational gas damping and noise)
- `CavitySimulation` (cavity.py): particles in a cavity, exact linear or nonlinear split-step model,
  with output records
- `NonlinearCavityModel` (nonlinear_cavity.py): full nonlinear cavity-optomechanical drift & equilibrium
- records.py: `Homodyne`, `Heterodyne`, `PhotonNumber`, `Position`, and the detection realism
  `PhaseNoise`, `VoltageConversion`
- integrators.py: Kasdin stochastic RK4 ('vector_4'), Heun ('vector_2'), and symplectic BAOAB ('baoab')
- time_step.py: what the integrators do to an oscillation at a given time step, and the warnings about it
"""

__all__ = [
    'CavitySimulation',
    'FreeSpaceSimulation',
    'Heterodyne',
    'Homodyne',
    'MultiParticleFreeSpaceSimulation',
    'NonlinearCavityModel',
    'PhaseNoise',
    'PhotonNumber',
    'Position',
    'RigidBodySimulation',
    'StochasticSimulation',
    'VoltageConversion',
]

from levisim.simulation.base import StochasticSimulation
from levisim.simulation.free_space import FreeSpaceSimulation
from levisim.simulation.multi_particle import MultiParticleFreeSpaceSimulation
from levisim.simulation.records import (
    Heterodyne,
    Homodyne,
    PhaseNoise,
    PhotonNumber,
    Position,
    VoltageConversion,
)
from levisim.simulation.rigid_body import RigidBodySimulation

_LAZY_CAVITY_EXPORTS = {
    'CavitySimulation': 'levisim.simulation.cavity',
    'NonlinearCavityModel': 'levisim.simulation.nonlinear_cavity',
}


def __getattr__(name):
    """Lazily resolve cavity simulations to break the `simulation <-> multiphysics` cycle."""
    if name in _LAZY_CAVITY_EXPORTS:
        import importlib
        mod = importlib.import_module(_LAZY_CAVITY_EXPORTS[name])
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
