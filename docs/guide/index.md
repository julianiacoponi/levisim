# User guides

Task-focused guides for running `levisim`'s frequency-domain, time-domain, and quantum-state
calculations. For the underlying derivations see the **Physics & theory** section; for plotting,
styling, units, and logging see **Utilities & workflow**.

```{toctree}
:maxdepth: 1

cavity_spectra
stability
cavity_simulations
stochastic_simulations
paul_traps
magnetic_levitation
../two_tone_entanglement/README
../two_tone_entanglement/polarisation_and_two_particles
```

## Cavity optomechanics & stability

- [Spectra of several particles in one cavity](cavity_spectra.md): building a `MultiTrap`, and
  calculating and cross-checking its optical and mechanical spectra across the seven QLT methods.
- [Linear stability of a system](stability.md): the stability report of a `MultiTrap`, which
  ready-made systems are unstable, and the window of tweezer phases that destabilises the default
  two-particle system.
- [Time traces of particles in a cavity](cavity_simulations.md): `CavitySimulation` and
  `MultiTrap.simulate`, the exact linear and nonlinear models, homodyne/heterodyne/photon-flux
  records, and their validation against `MultiTrap` spectra.

## Free-space, electric & magnetic traps

- [Stochastic simulations of a bead in a free-space tweezer](stochastic_simulations.md): the
  Langevin simulator (`FreeSpaceSimulation`), its spectral estimates (`SpectralDensityEstimate`),
  and their comparison with analytical theory (`SpectralDensityTheory`).
- [Paul and hybrid traps](paul_traps.md): the `PaulTrap` element (full RF force and secular
  stiffness), Mathieu parameters and the exact stability region, micromotion, sag and stray fields,
  electrode noise and heating, and hybrid Paul-optical traps in `Trap` and `MultiTrap`.
- [Magnetic levitation](magnetic_levitation.md): the `MagneticTrap` element for a diamagnetic
  particle in a static field, field sources (local expansion, multipoles, coils, magnets,
  `MeissnerImagePlane`), levitation conditions, eddy-current damping, and time-domain simulations.

## Two-tone entanglement studies

- [Steady-state entanglement with a two-tone drive](../two_tone_entanglement/README.md): whether a
  second, blue-detuned tweezer tone can entangle one particle's $x$ and $y$ motions, at the
  parameters of Deplano et al. (2025).
- [Two-tone traps: polarisation, mech-mech coupling, the node, and a second particle](../two_tone_entanglement/polarisation_and_two_particles.md):
  the follow-up study, with traps built from the Richards–Wolf focal field of each tone.
