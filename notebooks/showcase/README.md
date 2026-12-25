# Showcase

Self-contained notebooks that explore fundamental-physics questions across `levisim`'s toolkit,
cross-checking independent analytical, covariance, and time-domain routes. Outputs are kept in git
(`"keep_output": true`), including **live GitHub-playable animated GIFs** rendered via `PillowWriter`
and displayed with `IPython.display.Image`.

- [`animated_cavity_spectra_and_hybridisation`](animated_cavity_spectra_and_hybridisation.ipynb):
  **live animated GIFs** of multi-particle cavity optomechanical hybridisation — sweeping cavity
  detuning $\Delta$ to watch a broad collective bright mode and sharp dark mode separate alongside
  complex drift-matrix eigenvalue trajectories, and sweeping relative tweezer phase $\phi_2$ across
  the non-reciprocal Hopf instability boundary (~25 s).
- [`animated_kick_and_cross_correlation`](animated_kick_and_cross_correlation.ipynb): **live
  animated GIFs** of impulse and directional force sensing in `FreeSpaceSimulation` — a calibrated
  $45^\circ$ `Kick` jolting a cold-damped nanosphere in 2D phase space and ringing down, followed by
  a $360^\circ$ rotating directional force compass showing the quadrant sign flip of the cross-spectrum
  $C_{xy}(\omega)$ verified against `SpectralDensityEstimate` (~30 s).
- [`many_particles_one_cavity`](many_particles_one_cavity.ipynb): a comb of 100 levitated particles
  coupled to one cavity mode, solved exactly in the linearised quantum theory and cross-checked by
  independent routes (LAM, TNT and the closed form for the spectra; the Lyapunov equation against
  the integrated spectra for the occupations; an exact sum rule; an analytic instability threshold).
  It shows the comb turning collective - one superradiant mode, the rest subradiant - once the
  particles' summed cooling rate exceeds the spread of their frequencies, and what that costs in
  phonons (~105 s).
- [`quantum_gravity_horizon`](quantum_gravity_horizon.ipynb): can two levitated spheres entangle
  through gravity? Compares `NewtonianGravity`, `Casimir`, `OpticalBinding`, `Coulomb` and magnetic
  dipole forces, uses `DecoherenceBudget` and `MeissnerImagePlane` to contrast optical vs.
  superconducting magnetic levitation, cross-checks dynamical vs. steady-state gravitational
  entanglement (`log_negativity`), and maps the 2D $(R, d)$ quantum-gravity window of particles
  without a magnetic moment (~6 s).
- [`nonreciprocal_exceptional_points_and_chaos`](nonreciprocal_exceptional_points_and_chaos.ipynb):
  broken Newton's third law, second-order exceptional points (eigenvector coalescence and $2\pi$
  Riemann-sheet mode swapping in `MultiTrap`), Hopf bifurcation where linear theory breaks down,
  and the route from limit cycles through quasi-periodic orbits to narrow windows of chaos in
  `NonlinearCavityModel`, with converged maximal Lyapunov exponents (needs `numba`; ~30 s).
- [`beating_the_standard_quantum_limit`](beating_the_standard_quantum_limit.ipynb): the Heisenberg
  imprecision–back-action trade-off and exact Standard Quantum Limit (SQL), ponderomotive squeezing
  and variational readout (`quadrature_squeezing`), degradation by detection efficiency and phase
  noise, and sub-SQL matched-filter detection of a calibrated recoil `Kick` in `CavitySimulation`
  (~7 s).
- [`quantum_to_classical_boundary`](quantum_to_classical_boundary.ipynb): a decoherence waterfall
  across $30\text{ nm}$–$2\,\mu\text{m}$ radii (`DecoherenceBudget`), Mie scattering and recoil
  sweet spots beyond the dipole limit, Continuous Spontaneous Localization (CSL) bounds, and
  watching stationary light–mechanics entanglement (`cascade_lorentzian_filter`, `log_negativity`)
  vanish across the classical boundary (~6 s).
- [`nanoscale_gyroscopes_and_rotation`](nanoscale_gyroscopes_and_rotation.ipynb): shape anisotropy
  and depolarisation factors (`Spheroid`, `Dumbbell`, `Rod`, `Disk`), the hysteretic transition from
  libration to spinning in elliptically polarized light (`RigidBodySimulation`), the precession and
  nutation of a spinning dumbbell, and non-equilibrium rotational thermodynamics with `recoil_torque_noise`
  (~25 s).
