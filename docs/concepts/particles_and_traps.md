# Particles, traps & interactions

The single-particle and pairwise physics building blocks of `levisim`: bulk materials and
non-spherical shapes, composable force-element traps, inter-particle interactions, and
six-degree-of-freedom rigid-body rotational dynamics.

```{toctree}
:maxdepth: 1

particles_and_materials
traps_as_fields
interactions
rotation
```

- [Particles and materials](particles_and_materials.md): `Material` properties (dispersion,
  absorption, birefringence, diamagnetism), `Particle` shapes (`Sphere`/`Bead`, `Spheroid`,
  `Ellipsoid`, `Dumbbell`), polarisability tensors, and exact Mie theory.
- [Traps as sums of fields](traps_as_fields.md): composing a `Trap` from modular
  `ForceElement`s (optical tweezers, Paul traps, magnetic traps, gravity, feedback, kicks,
  photon recoil).
- [Interactions](interactions.md): pairwise inter-particle forces and couplings (`Coulomb`,
  `NewtonianGravity`, `Casimir`, and full Green-tensor `OpticalBinding`).
- [Rotational dynamics](rotation.md): quaternions, Euler angles, optical alignment and spin
  torques, finite-size torques, rotational gas damping, and libration recoil heating.
