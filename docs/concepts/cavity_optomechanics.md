# Cavity optomechanics & QLT

The theoretical foundations of `levisim`'s multiparticle coherent-scattering cavity solver:
notation and Hamiltonian conventions, the seven quantum-linear-theory (QLT) calculation routes,
eigenvalue stability of non-reciprocally coupled modes, and static cavity-field frequency shifts.

```{toctree}
:maxdepth: 1

conventions
calculation_methods
stability
static_cavity_shifts
```

- [The system and its conventions](conventions.md): Hamiltonian, quantum Langevin equations,
  Fourier and susceptibility conventions, and angular-frequency units.
- [Calculation methods](calculation_methods.md): how all seven QLT methods map physical
  parameters to optical and mechanical spectra, their algebraic pathways, and their trade-offs.
- [Eigenvalue stability of coupled resonators](stability.md): drift-matrix eigenvalues,
  non-reciprocal phase coupling, exceptional points, and instability windows.
- [Static cavity shifts](static_cavity_shifts.md): mean-field dipole shifts from the coherent
  scattered intracavity field.
