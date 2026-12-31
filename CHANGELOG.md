# Changelog

All notable changes to `levisim` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Within 1.x the public API only grows: nothing is
removed from it before 2.0.

## [Unreleased]

### Added
- **Docs of every version:** <https://julianiacoponi.github.io/levisim/> now describes the release that pip installs,
  and no longer the code on `main`. The docs of each older release, from 1.0 on, stay in a folder with its number
  (`1.0/`), and those of `main` are in `dev/`. A switch in the sidebar leads to the same page of another version. In
  the docs of a release, links to the code lead to the files of that release, and `[source]` to the line on GitHub.

### Fixed
- **Docs, icons at the top of a page:** "View this page" and "Edit this page" led nowhere on the pages of the API and
  of the notebooks. "View this page" now leads to the module, or to the notebook. "Edit this page" is only in the docs
  in development, and not on the pages of notebooks. (#232)
- **Docs build:** it no longer fails when the site of Python or NumPy cannot be reached. (#233)

## [1.0.0] - 2026-12-29

The 1.0 release of `levisim`: a complete Python (and Fortran 2008) simulation
platform for levitated optomechanics. The notes compare it with `1.0.0rc1`. If you come from 0.1.x, read the
section on `1.0.0rc1` too, because its changed defaults change results of 0.1.x.

### Highlights since `1.0.0rc1`
- **Web labs, boxes that move:** every box of a lab (controls, tools and each tool panel, the robot's speech bubble,
  schematic, command palette, whiteboard markers, and the windows that already did) is dragged by its title bar, and a
  double click puts a docked one back. Three.js r188; the frame rate beside "Physics: in browser" on the telemetry
  window and the sign; on the landing page, timelines with an arrowhead and years from old to new, lab tags in their
  lab's colour, a title whose letters swell under the pointer, and a logo whose cursor deletes `sim` and types `labs`.
- **Web labs, new robot guides:** the six levibots have more detailed models and larger portraits that move, and their
  flights between the hangar and the bench are shown in one wide view. They work at the bench with their own tools,
  wheels, legs and force fields. A click on a levibot during a flight opens its portrait after the landing.
- **Brand identity & favicon:** added the `|levisim█⟩` SVG/PNG logos, favicon suite,
  animated ident (`levisim_idents.gif`), `docs/brand/make_brand_assets.py`, `docs/check_favicons.py`,
  and `tests/test_brand.py`.
- **Six interactive 3D Three.js optical-bench web labs (`levisim-labs` & GitHub Pages `/labs/`):**
  Coherent-Scattering Cavity, Free-Space Optical Tweezer, Two-Tone Entanglement Cavity, Quadrupole
  Paul Trap, Diamagnetic Magnetic Trap (with Slezak 2018 & Hsu 2016 `MultipoleField` presets), and
  Structured Dark-Focus Tweezer (Almeida 2023 optical bottle beam). Includes free-arrangement plot
  windows with pop-outs and spectrograms, cleanroom Light/Dark lighting modes, paper-style bench
  schematics, a curated Papers library with DOIs, six tool panels (operating-point maps, missions,
  pin-and-compare, guided tours, command palette, audio listen), interactive LEVIBOTS guides, and
  an in-lab geometric-algebra seminar timetable.
- **Geometric algebra (`levisim.ga`, `pip install "levisim[ga]"`):** optional `numga` subpackage
  restating eleven pieces of `levisim`'s physics in geometric algebra, written in the oriented style
  of numga's articles (fields as bivectors, positions and forces as antivectors, readings as
  regressive pairings), backed by `tests/test_ga.py` and an eleven-scene interactive page
  (`docs/ga/index.html`, deployed to `/ga/`) with parameter drawers and working-point maps. The
  eleventh scene, "Entangled by gravity" (`gravity_entanglement`), follows Krisnanda et al., npj
  Quantum Inf. 6, 12 (2020) in Cl(3, 2) and is tested against `MultiTrap` with `NewtonianGravity`.
  `libration.torque` now takes a typed response and field (with an optional wavenumber for the
  recoil torque); `algebra.I`, `relative` and `relative_wedge` are gone.
- **More for the web labs:** ground-state presets for the cavity lab (Delić 2020 and
  Piotrowski 2023) with a phonon readout from the Lyapunov equation, first-author institutions and
  research groups in the papers library, lab logos and favicons, the g∧a logo and idents, and robot
  shows in the character select.
- **Notebooks:** one reproduction notebook per paper (23 papers), linked from each paper in the web
  labs' papers library and the landing page; animated GitHub-rendered showcases; and two Fortran
  notebooks beside `fortran/benchmark.ipynb`.
- **Directional-noise analysis (`levisim.analysis.spectral_estimates`):** `block_spectra` (windowed
  one-shot PSDs and CSD of every block of two traces), `force_matrix_fit` (the in-plane force
  matrix of a directional bath from co-, quadrature or combined spectra, after Gosling et al.,
  PRR 6, 013129, 2024) and `principal_axis`.
- **Directional forces from measured spectra (`levisim.analysis.measured_spectra`):** loaders for
  spectra stored as text, a `MeasuredSpectra` container (`band`, `interpolated`), `fit_lorentzian_psd`,
  `force_matrix_in_thermal_units` and `rank_one_cross_scale` (the calibration of a cross channel in an
  arbitrary unit, assuming one directed force on isotropic thermal noise); see
  `docs/guide/measured_spectra.md`.
- **Structured dark-focus trapping (`DarkFocusTweezer`):** optical bottle-beam potential, quartic
  anharmonic well analysis, non-Gaussian Boltzmann PDFs, and excess kurtosis.
- **Radially and azimuthally polarised light:** `FocussingOptics(polarisation='radial')` and `'azimuthal'` give the
  focal field of a doughnut beam (E, H, their gradient, Poynting vector and forces), and
  `FocussingOptics.transmission` the part of the beam that passes the lens. The new force element
  `VectorialTweezer` makes a trap of any `FocussingOptics`, linear light included: gradient force, radiation
  pressure on request, and photon recoil, in `Trap`, `MultiTrap` and the simulations in free space. The force on a
  small sphere agrees with the exact Lorenz-Mie one (see `docs/guide/vector_beams.md`). `FocalExpansion` and
  `levisim.ga.tweezer_focus`, which describe linear polarisation, raise a `ValueError` for the new beams. Results
  for linear light are unchanged.
- **Modern Fortran 2008 C-ABI engine (`fortran/`):** double-precision multi-particle cavity QLT and
  free-space stochastic integrators with `ctypes` bindings (`levisim_fortran.py`) and self-tests.
- **Streamlined 1.0 documentation & README:** consolidated Sphinx site into a flat researcher
  reference with interactive Plotly showcase figures, prominent 6-lab and GA links, fixed
  homodyne/heterodyne conventions and Numba threshold docs, condensed `DISCLAIMER.md`, and clean
  GitHub Pages builds (excluding `.doctrees`).

### The physics audit before 1.0.0 (#208–#223)

Every formula, sign, unit and default was checked once more before the release: derived again, compared
with exactly solvable cases, and compared between the implementations (Python, numba, Fortran, the browser
labs and `levisim.ga`). Errors were also planted in copies of the code to see whether the tests notice: 308
of 615 passed every test before the audit, none does now. The sixteen issues hold the derivations.

#### Results that change

"Before" is 1.0.0rc1, or `main` just before the audit (†) for what 1.0.0rc1 did not have.

| What, and why | Example | Before | Now |
|---|---|---|---|
| Cooled phonon numbers of a `Dimension` include photon recoil and the backaction of the light (#214) | x1, y1 of one bead in the shelf's cavity, 1e-6 mbar | 42.9, 51.1 | 46.5, 53.5 |
| | the same at 1e-9 mbar | 0.043, 0.051 | 3.7, 2.5 |
| Frequencies when only some axes are measured: the others keep their static cavity shift (#220) | Ωz/2π at Φ = π/4 with `override_Ω_dict={'x': ...}` | 35.06 kHz † | 41.78 kHz |
| Photon recoil along the beam (#208) | `Trap()` | 3.38e5 /s | 3.10e5 /s |
| Torque noise of a particle that absorbs light (#209) | gold sphere of 40 nm radius in the default tweezer | 0 | 2.7e-55 N²m²/Hz |
| Librations with `finite_size_torque` (#209) | dumbbell of two spheres of 136 nm radius | 157.9, 205.1 kHz | 152.5, 200.9 kHz |
| `Gas.from_damping` for particles that are not spheres (#209) | disc with semi-axes of 5 and 200 nm, 1 kHz | 0.90 mbar † | 0.15 mbar |
| Momentum that a `Kick` delivers, in units of K p_th (#212) | the default kick; one of 10 ns between two time steps | 1.25; 0 | 1; 1 |
| Temperature from the variance along an rf axis of a `PaulTrap` (#210) | gas of 300 K, \|q\| = 0.3 and 0.6 | 319, 423 K | 300 K |
| Tweezer 1 μm beside the centre of a `PaulTrap`: displacement and micromotion (#210) | 150 charges, 900 V at 20 kHz | 5.4 nm, 810 nm | −0.09 nm, 13.5 nm |
| Rotation of a conductor in a magnetic field, `EddyCurrentDamping` in `RigidBodySimulation` (#211) | bismuth sphere at 0.5 T, 100 rad/s at the start, after 0.2 s | 100 rad/s | 32.4 rad/s |
| Escape barrier of a magnetic trap between pole pieces (#211) | `magnetic_trap_report` | up to 69 % too high | |
| Couplings that a `Dimension` reports at a nonlinear equilibrium (#220) | gxy, gxz, gyz at Φ = π/4 | −911, −1507, −1615 Hz | −1042, −1035, −1109 Hz |
| Decoherence budget of a hot particle: new row `gas_hot_surface` (#220) | x1 with `T_internal=1000`, gas | 2.9e5 /s | 2.9e5 + 3.1e5 /s |
| Output modes of the cavity with the default quadrature (#218) | two beads, two axes, 20 kHz Lorentzian, 1e-9 mbar | E_N = 0.77 | E_N = 0.26 |
| `two_tone_traps` with several tweezers: every particle feels the light of all of them (#218) | phonons along x, y of a particle at a node, the other at Φ = π/4 | 28, 23 | 292, 413 |
| Uncertainties of `SpectralDensityEstimate.fit_PSD` (#217) | | 3 to 16 times too small | |
| Photon records in volts, `VoltageConversion` (#219) | shot noise at 1064 nm with 0.7 A/W | 18 % too low | |
| `DarkFocusTweezer`: the light is averaged over the sphere (#215) | Almeida preset: depth; corner frequencies along x, z | 121 k_BT; 11, 22 Hz † | 17 k_BT; 23, 4.5 Hz |
| Two-tone lab: the exact periodic state, not the rotating-wave model (#221) | E_N with the opening settings | 0.192 † | 0.130 |

- **Seeded runs** with correlated noise (`RigidBodySimulation`, `CavitySimulation`, `'baoab'` with a directed force)
  change their numbers once, not their statistics: they no longer depend on the LAPACK library.
- **On `main` since 1.0.0rc1, before the audit:** `Trap.τx` is 1/Γx (it was 2π/Γx), the mean free path at 1 mbar is 67
  μm (it was 0.65 nm), `Gas.KE` is 3/2 k_BT (it was 15 % less), and `T_eff` of a particle that is not a sphere takes
  the damping of each axis (spheroid of 120 and 60 nm, feedback of 1 kHz, 1 mbar: 153.8, 153.8 and 121.1 K, it was
  135.5, 135.5 and 165.9 K).

#### What existing scripts may need to change

- `FocussingOptics.F_scattering(x, y, z)` takes a position and returns the force as a vector. It took an intensity S
  and returned σ_ext S/c, which is 19 % too high on the axis of a lens of NA 0.77.
- `SpectralDensityEstimate.fit_PSD` has lost `A0`, `ftol` and `maxfev`; `fit_params` has the white floor as a fourth
  entry; `Γ` is `Γfit`. Lines that the segments do not resolve give a warning and `None`.
- `Experiment` takes the traces of `.bin` files as counts unless `volts_per_count` is given. `Experiment` and
  `SpectralDensityEstimate` raise a `TypeError` for unknown keywords. So do `Trap`, `Tweezer`, `Bead`, `Gas`,
  `Cavity` and `MultiTrap`, which ignored them up to 1.0.0rc1.
- Two `MagneticTrap` or two `EddyCurrentDamping` elements in one `Trap` raise a `ValueError`, since energy and
  friction are quadratic in the total field. Pass one element with the sum of the sources.
- `brownian_bath=True` works with the three linear-amplifier methods. The other methods, and the functions that they
  are built from, raise `NotImplementedError` instead of returning the result of the rotating-wave bath.
- Input that was misread or ignored raises a `ValueError`: toy parameters with unknown labels, frequencies of zero or
  below, or a `g_direct` pair in both orders; invalid entries of `override_Ω_dict`; `detection_floor` for an unknown
  trace; an unknown `simulation_group`; an `X0` of the wrong shape; covariance matrices of the wrong size, and unknown
  labels in them (these gave a `KeyError`).
- Own integrators need an argument `impulse=None`: `drift(t, X)` no longer contains the kicks, which the simulations
  add as impulses. A `Trap` subclass that overrides `kick_force` must override `kick_impulse(t0, t1)` too.
- `a`, `b` and `c` of a `Spheroid` are read-only (set `a_axial` and `b_equatorial`). Positions, fields and stiffnesses
  given as arrays are copied, so editing the array later has no effect.
- An interaction that uses the traps, such as `OpticalBinding`, is copied by every system it is given to: read
  `system.interactions`, not the object that was passed in.
- Gone: `DarkFocusTweezer.mie_overlap_factor` (see `mean_intensity`), `nonlinear_cavity.lyapunov_sample`,
  `backends.MIN_PARTICLES_TO_THREAD` and the argument `num_particles` of `choose_threading`.
- Gone since 1.0.0rc1, before the audit: `levisim.core.elk` with the `elk` extra and the `levisim-logs` command,
  `levisim.core.testing`, `levisim.multiphysics.utils.comparison`, the stored pickles of the power series and
  `Trap.Sψψ`. `find_kicks` and its companions moved from `levisim.core.utils` to `levisim.physics.kick`.
- Fewer names at the top level since 1.0.0rc1: `from levisim import *` gives 166 of them instead of 335. Most of the
  others are still in their modules, such as `two_tone_drive` in `levisim.multiphysics.two_tone`.
- `pip install levisim` no longer installs sympy (the `notebooks` extra does), and the extras `notify` and `video` are
  gone. The `fast` extra needs numba 0.60 or newer.
- The command of the web labs is `levisim-labs` instead of `levisim-web`.

#### Fixed

- **Optics and particles (#208):** the scattering force of a strong focus; the polarisability of tabulated, complex
  and birefringent particles in `FocussingOptics` (some gave nan); the sign of Re α with every miepython from 3.0 on;
  `Spheroid` and `Dumbbell` whose dimensions are edited in place; the depolarisation factors of dumbbells, so that
  they work in a `MagneticTrap`; sourced diamagnetic susceptibilities for diamond, silicon, gold, vaterite and the
  default silica. A permittivity with gain is refused.
- **Gas and rotation (#209):** gas damping of flat ellipsoids (up to 27 % low for a 1:200 disc), and of a
  `TabulatedParticle` in another gas; `RigidBodySimulation` includes the directed noise β; `SpectralDensityTheory.γxy`
  takes the noise of each axis. `Gas` refuses meaningless pressures, temperatures and accommodation coefficients.
- **Equilibrium and Paul traps (#210):** `Trap.find_equilibrium` no longer fails on roots that are exact to rounding.
  The static balance beside an rf field uses the exact time average of its force. Spectra along an rf axis give the
  right temperature (300 K read 341 K at |q| = 0.3).
- **Magnetic traps (#211):** the torque of a field gradient on rods and discs; sources that follow parameters assigned
  later; second derivatives far from a source; eddy currents in anisotropic conductors such as graphite; the sign of
  the guide's levitation condition, and its Meissner example, which now levitates.
- **Kicks and interactions (#212):** overlapping kicks add up; the nonlinear cavity simulation applies kicks;
  `OpticalBinding` follows `tweezer_phase_sign_convention=-1` (g12 and g21 were interchanged); compiled runs stop
  where two particles touch, as the NumPy ones do; systems no longer change each other through a shared interaction.
- **Fortran (#213):** neighbouring seeds give independent runs; NaN input, overflows and failures of LAPACK are
  reported instead of ending the Python process or giving NaN; impossible options of the command-line program
  are refused, and so are traps with a force of their own, which the engine would leave out.
- **Calculation methods (#214):** one stability criterion everywhere; `to_toy_params` exports masses and phases, so
  that the rebuilt system has the same spectra; an edit of a tweezer, bead or gas after the construction of a
  `MultiTrap` is reported instead of ignored; librations with a flipped polarisation no longer raise a `KeyError`.
- **Dark focus (#215):** the trap depth is the lowest pass out of the trap; positions, kurtosis and corner frequencies
  are those of the coordinates that a detector sees; metals are pushed out of the dark core; open beams and spheres
  too large for the bottle are reported as such.
- **Geometric algebra (#216):** `mode_eigenvalues` finds every mode once or raises; entanglement by gravity at any
  squeezing (it was inf or 0 from r = 4.5 on); `axial_force_ratio` at low aperture (up to 3 times too low); tweezers
  in a dense medium; the page's graphite, bismuth, feedback and gravity scenes agree with levisim.
- **Spectral estimates (#217):** fits of lines narrower than the bins ran for hours or gave negative temperatures;
  `temperature_via_area` counted the detection floor as motion; `averaging_time` counted overlapping samples more than
  once; overflow of 16-bit traces; phonon numbers from a grid that is not ascending.
- **Quantum states (#218):** `dimension_covariance` returned the next dimension when the cavity mode was left out;
  `gaussian_discord` and the entropies lost their digits near pure states; `is_entangled` and `is_physical` misjudged
  strongly squeezed states.
- **Simulations (#219):** the time step is checked for every trap and simulator, not for tweezers only (at 1e-2 mbar
  and 0.1 μs the default integrator leaves 21 % of the thermal energy at 156 kHz, in silence for a
  `HarmonicPotential`); the compiled loops respect overridden methods; forces of user-written elements act in every
  simulation; `'baoab'` refuses forces that it would leave out; librations are recorded in rad; saved runs of a
  `RigidBodySimulation` are named after their description.
- **MultiTrap (#220):** the recoil of all beams, also away from the focus; damping and noise of eddy currents and
  electrodes; an equilibrium is never a saddle; the time-averaged rf force in the nonlinear model;
  `static_cavity_shift` holds the cavity's part only; direct couplings of the axes that are left out are reported.
- **Web labs (#221):** the modulator and the waveplate on the bench change the physics, not only the labels; narrow
  lines are drawn to their full height; one verdict on stability, with advice that lowers the growth rate; comb
  presets open stable; the Piotrowski 2023 preset has the parameters of the paper; the Paul lab draws the exact
  spectra of Hill's equation; the magnetic lab counts margin and depth between the pole pieces only, and damps
  graphite with currents across its layers; the runs of the Python server scatter about the curves on the page.

#### Added

- `Trap.libration_modes`, `Trap.kick_impulse`, `Gas.knudsen_number`, `Particle.medium_polarisability_tensor`,
  `FocussingOptics.effective_polarisability_tensor`, `MieComparison.extinction_ratio` and `absorption_ratio`.
- `PaulTrap.static_force`, `static_stiffness`, and `extra_stiffness` for its micromotion; conductivity tensors for
  `EddyCurrentDamping`, with `rigid_body_friction_tensor`; `bounds` for the escape barrier of a magnetic trap.
- `DarkFocusTweezer.mean_intensity`, `radiation_pressure_cross_section` and `scattering_force_estimate`;
  `Casimir(T=...)`; `common_cavity_field` for `two_tone_traps`.
- `SpectralDensityEstimate.effective_averages`, `floor_fit`; `Dimension.backaction_heating_rate`, `Γ_gas` and
  `element_heating_rate`; `covariance.require_steady_state` and `missing_quantum_noise`;
  `levisim.ga.array_modes.bath_occupancies`.
- `MultiTrap` accepts traps without a tweezer in a cavity. A cavity's waist and mirrors can be assigned later.

#### Warnings

levisim advises where it used to be silent. Each `LevisimWarning` names the cause and a way out, and points at the
line of your script. The new ones say when

- **a model leaves its range:** particles too large for a point dipole, in a tweezer or in optical binding; a gas too
  dense for free-molecular damping; an elongated focus; radiation pressure in a dark focus; Casimir forces at distances
  where the temperature matters; coupled librations; a power series that cancels; a charge given in coulombs;
- **something that matters is left out:** photon recoil in a run without a cavity, noise of a trap's elements, kicks
  in the linear cavity model, direct couplings of an axis that is not modelled, options that the nonlinear model does
  not use, an edit after the construction of a `MultiTrap`;
- **a run cannot be trusted:** steps too long for the oscillation, the damping, the rotation or an rf field; a run
  that diverged; a start state beyond the harmonic part of the trap; a saved run that is overwritten;
- **a trap does not hold the particle:** a repulsive axis, a Paul trap outside its stability regions, drag that
  weakens the pseudopotential, forces that balance at a saddle;
- **a result is no quantum state:** covariance matrices below the uncertainty relation, a non-reciprocal coupling
  without the noise that it brings, output filters that overlap, spectra below the vacuum level.

#### Tests, notebooks and documentation (#222, #223)

- The tests refuse comparisons whose default absolute tolerance hides the result, and compare every control of the
  labs in both engines. CI runs all optional parts on Python 3.11 and 3.13 and allows no skipped test there. The
  release workflow can pass again: one of its tests read a file that no installed package has.
- All notebooks were checked, corrected and run again. CI compares what they print with the stored output
  (`notebooks/check_outputs.py`; the zoo of phase-dependent functions is stored without output). Conclusions that
  rested on one random seed or a short run now have the statistics they need, numbers that change with the rounding of
  the processor (chaotic orbits) are no longer quoted as results, and differences from published numbers are stated
  with their likely cause.
- The examples on every documentation page run, and figures whose stored data no longer came from the present code
  were drawn again. The API pages no longer cut the description of a property at its first colon.

### Fixed (found in the first audit before 1.0.0)
- **Paul trap stability (#168):** `PaulTrap` stability and β cover every Mathieu stability region, not
  only the first, so hybrid Paul + tweezer traps no longer report "unstable" with NaN frequencies
  (Python, the Paul web lab and `levisim.ga`).
- **BAOAB correlated noise (#169):** the BAOAB integrator keeps the correlated (directed) force noise
  in Python, numba and Fortran (the absolute 1e-30 tolerance on a ~1e-45 covariance is gone).
- **Kasdin numerical damping (#170):** a warning when the default `vector_4` (Kasdin) integrator's
  numerical damping would swamp the gas damping at high vacuum; `vector_4` stays the default.
- **Stale caches (#171):** `Trap` stiffness and `MultiTrap` spectra follow in-place parameter edits.
- **Warnings (#172):** user-facing warnings go through the `warnings` module (`LevisimWarning`), so
  they are shown by default; `set_console_level` sets the level asked for instead of DEBUG.
- **Web labs (#173):** free-space live traces use the exact stepper (no NaN above 159 kHz), the
  mislabelled Paul presets are fixed, the server computes with the library, and Python, the web labs
  and Fortran share the CODATA 2022 constants.
- **Fortran cavity preset (#174):** `build_physical_cavity_system`, a different model from the web lab
  and `MultiTrap`, is removed; the Fortran engine solves systems built in Python.
- **Non-spherical gas damping (#175):** honours `Gas(vth=...)`.
- **Small correctness and docs fixes (#177):** among them a broken docs snippet and cross-reference,
  stale test-file names and notebook counts, agreeing notebook runtimes, the docs version read from
  the package, and a `preferred-citation` in `CITATION.cff`.

### Changed
- **More comes with `pip install levisim`:** the web labs, as before, now with the command `levisim-labs` (it was
  `levisim-web`), and new the source of the Fortran engine and 21 notebooks (the tutorials, the showcases, 5 on
  focal fields, dark-focus, Paul and magnetic traps and optical binding, and 2 on the Fortran engine).
  `levisim-examples` copies them to a new folder. The notebooks come without their figures, which
  they draw when they run, so that the download stays below 4 MB.
- **README and metadata:** levisim is described as a simulation platform for levitated-particle
  physics, with its origins in three levitated cavity optomechanics papers; each lab's
  robot sticker is in the labs table; geometric algebra has its own section.
- **CI hardening (#176):** node calls in the tests time out (one shared `run_node` helper), every
  workflow job has a time limit, pushes run CI on `main` only, the full-optional job installs the
  pinned `three` package so the 3D scene tests run, the notebook lint runs on Python 3.13, and the
  release gate installs the built wheel and sdist into clean environments and tests them.

## [1.0.0rc1] - 2026-11-27

The first release candidate of levisim 1.0 ("round 5"). levisim now simulates levitated particles
beyond one bead in one optical tweezer: time-domain cavity simulations with output-light records,
interactions between particles, Paul and magnetic traps and their hybrids with tweezers,
non-spherical particles and materials, and rigid-body rotation. Install the pre-release with
`pip install --pre levisim` (add `[fast]` for the compiled numba kernels).

### Changed defaults (results of 0.1.x change unless the opt-out is passed)
- `MultiTrap(static_cavity_shifts=True)` with physical parameters (opt-in in 0.1.1): the trap
  frequencies include the static stiffness of the cavity field. `static_cavity_shifts=False` gives
  the numbers of 0.1.x. `cavity_wavenumber` stays off by default.
- The static cavity field includes the tweezer phases e^{iφn} (`static_cavity_phases`), the
  dynamical coupling of the cavity dispersive term and the static cavity pull of the detuning
  (`cavity_dispersive_coupling`), the cavity mode envelope (`cavity_envelope`), and the
  radiation-reaction corrected Re α_eff in every cavity term (`cavity_effective_polarisability`;
  −5.4 × 10⁻⁵ on every cavity coupling, also at the node). All four keywords off together with
  `static_cavity_shifts=False` reproduce 0.1.1 bit for bit.
- Measured frequencies (`override_Ω_dict`) receive neither the static cavity shift nor the
  interaction self-stiffness (`interaction_frequency_shifts='all'` restores the latter).
- `MultiTrap` adds the intra-trap off-diagonal stiffness of combined force elements
  (`intra_trap_couplings`) and uses the exact Floquet frequencies for hybrid traps with one Paul
  trap (`paul_exact_frequencies`). Plain tweezer traps are unchanged.
- `Trap.Utw`, `U_depth` and `Tweezer.potential` are the cycle-averaged potential −(Re α/4)|E|², half
  the previous values (a factor-2 bug); `v_escape` and `p_escape` fall by √2. Forces, frequencies and
  spectra are unchanged.
- `Trap(fields=...)` defaults to directed force noise β = 0 (the tweezer shorthand `Trap()` keeps
  √2).
- `finite_size_torque=True` for non-spherical particles (spheres unchanged).
- `backend='auto'` (numba installed) compiles free-space runs from 2¹⁴ steps (was 2¹⁵) and the linear
  cavity model up to state dimension 384 (was 128), re-measured on a quiet machine
  (`benchmarks/auto_backend_thresholds.py`); it now also compiles Paul, magnetic, harmonic and
  electric force elements, optical binding and pair interactions. Seeded runs then differ from NumPy
  at round-off; `backend='numpy'` is the reference. An explicit `backend='numba'` for a configuration
  without a compiled kernel raises `UnsupportedBackendError` instead of running NumPy.
- `OpticalBinding` uses each tweezer's Jones polarisation (`polarisation='y'` for the old
  assumption).
- `magnetic_trap_report` takes the trap depth from a saddle-point search
  (`trap_depth_method='rays'` gives the previous ray estimate).
- `Sphere.α` of an anisotropic material is the scalar projection on the tweezer polarisation, as
  for every other shape; the tensor is `α_tensor`. Isotropic spheres are unchanged.
- `BISMUTH` has an electrical conductivity, so `magnetic_trap_report` includes its eddy-current
  damping (`BISMUTH.replace(conductivity=None)` for the previous report).
- `Simulation` is a deprecated alias of `FreeSpaceSimulation`, to be removed in 2.0.

### Added
- Simulations (`levisim.simulation`): `StochasticSimulation` base with integrator objects, seeding
  and chunked noise; `FreeSpaceSimulation`; optional numba backend (`levisim[fast]`) with a threading
  policy; per-run NumPy force dispatch (30-42 % faster per step).
- `CavitySimulation` (`MultiTrap.simulate`): time traces of the cavity output and the particle
  positions. `model='linear'` is exact (Van Loan discretisation); `model='nonlinear'` integrates the
  full optical potential and the cavity amplitude (split step, `NonlinearCavityModel` with Newton
  equilibrium and Jacobian). Records `Homodyne`, `Heterodyne`, `PhotonNumber`, `Position`
  (sample-averaged or `sampling='instantaneous'`), detection efficiency, LO phase noise and an
  opt-in static carrier, electronic floor, voltage conversion; Fabry-Perot ports
  (`Cavity(κ_ports=..., κ_loss=...)`); ensembles; theory spectra of every record;
  `SpectralDensityEstimate` with an ensemble axis.
- Force elements: a `Trap` is a sum of elements (`Tweezer`, `HarmonicPotential`, `Gravity`,
  `Feedback`, `PhotonRecoil`, `PaulTrap`, `UniformElectricField`, `MagneticTrap`,
  `EddyCurrentDamping`, `MeissnerImagePlane`), each with force, torque, potential, stiffness, noise
  and damping.
- Paul traps: ring/endcap and linear presets, Mathieu analysis (lowest, next and exact Floquet
  secular frequencies, stability, growth rates), trap depth, micromotion, electrode-noise heating;
  hybrid Paul-optical traps.
- Magnetic levitation: field sources (`CurrentLoop`, `CoilPair`, `CuboidMagnet`, `MultipoleField`,
  `LocalFieldExpansion`, `FieldSum`, `CallableField`), diamagnetic and magneto-gravitational traps
  with demagnetisation, eddy-current damping, saddle-point trap depth, and magnets above
  superconductors (`MeissnerImagePlane`).
- Interactions between particles (`levisim.physics.interactions`): `Coulomb`, `NewtonianGravity`,
  `Casimir` (Casimir-Polder and proximity-force limits) and `OpticalBinding` (full dipole Green
  tensor, Gouy phase, first-order and self-consistent fields); `MultiTrap(interactions=[...])` with
  general (also non-reciprocal) mechanical coupling matrices, `MultiParticleFreeSpaceSimulation`, and
  entanglement outputs (logarithmic negativity).
- Materials and particles: `Material` and a cited materials library; `Particle` with `Sphere` (and
  `Bead`), `Ellipsoid`, `Spheroid`, `Cylinder`/`Rod`/`Disk`, `Dumbbell`,
  `TabulatedParticle`; anisotropic polarisability tensors, orientation, gas damping for any convex
  shape (Martinetz 2018), optional Mie backend (`levisim[mie]`, which also installs numba).
  Refractive-index tables with interpolation (`RefractiveIndexTable`) for `SILICON`, `DIAMOND` and
  `GOLD`, each with its cited source (values at 1064 and 1550 nm unchanged); cited NdFeB recoil
  permeability and grades N35-N55 (`ndfeb_grade`), and electrical conductivities of bismuth and
  pyrolytic graphite (anisotropic); the eddy-current damping formula is verified against Xiong et
  al., Commun. Phys. 8, 80 (2025) and an independent numerical solution; `Particle.α_tensor`;
  sphere and tabulated-particle gas diffusion for any accommodation γs.
- Rotation: `RigidBodySimulation` (quaternions, torques from every element), librations in
  `MultiTrap` (`Dimension.is_libration`), Jones-vector tweezer polarisation, finite-size torque.
- `MultiTrap.from_nonlinear_equilibrium()` (linearisation at the true equilibrium with static
  cavity forces, recoil, gravity and pair forces), opt-in Brownian bath for ultrastrong direct
  coupling, and a warning when a dropped axis couples to the light.
- Paper reproductions (notebooks/papers): Penny 2023 (on `PaulTrap`), Krisnanda 2020, Conangla
  2020, Dania 2024, Rieser 2022, Reisenbauer 2024, Slezak 2018, Hoang 2016, Reimann 2018, Ahn 2020,
  van der Laan 2021, Pontin 2023, Kamba 2023, Vinante 2020; docs pages for every feature, and a
  cavity-output squeezing figure with the parameters of Deplano et al. 2025.

## [0.1.1] - 2026-11-25

### Added
- `MultiTrap(cavity_wavenumber=True)`: the cavity standing wave, and so the couplings
  gx, gy, gxy, gxz, gyz, uses the cavity wavenumber `Cavity.k` = (ωtw - Δ)/c instead of the
  tweezer's (a relative change of |Δ|/ωtw ~ 6 × 10⁻¹⁰). The axial factor kz = k - 1/zR keeps the
  tweezer wavenumber. New `Dimension.standing_wave_k`.
- `MultiTrap(static_cavity_shifts=True)`: the trap frequencies include the static stiffness of
  the cavity field, i.e. the cotrapping (diagonal) terms of the coherent-scattering potential and
  the dispersive potential of the cavity intensity (which also adds to gxy). The shifted
  frequencies are used throughout: mechanical susceptibilities and drift matrix, zero-point
  fluctuations (and so every coupling), thermal occupancies and photon-recoil heating rates.
  Measured frequencies (`override_Ω_dict`) are not shifted again. New
  `MultiTrap.static_cavity_hessians`, `MultiTrap.static_shifted_Ωj`,
  `Dimension.mechanical_frequency`, `Dimension.static_cavity_shift`.
- `levisim.physics.coherent_scattering`: the full (un-linearised) optical potential of a bead in
  its tweezer and the static cavity field (`optical_potential`), its static Hessian
  (`static_cavity_hessian`) and force (`static_cavity_force`), with tests against finite
  differences of the potential. Documentation page "Cavity wavenumber and static cavity shifts".

Both keywords are off by default: every result of 0.1.0 is unchanged unless they are passed.

### Changed
- README figures for the quickstart and the stochastic simulations redrawn and extended: an
  annotated homodyne spectrum with the displacement spectrum of each motion, a cavity-detuning sweep
  of the spectrum and of the phonon occupancies, the simulated traces, and a 200 ms simulation
  (was 40 ms) for smoother spectra, with the co-spectrum's statistical band and the window leakage
  shown as a ratio to theory.
- Installation instructions for the PyPI release (upgrade, version check, editable install of a
  clone with `pip install -e ".[dev]"`, running the notebooks against a release tag), badges in the
  README, the PyPI link in `CITATION.cff`, and the release notes for the `testpypi` environment.

## [0.1.0] - 2026-11-20

First release on PyPI. Compared with the code before October 2026:

### Added
- Packaging that ships every subpackage, declared dependencies with tested minimum versions
  (Python 3.10 with numpy 2.0, scipy 1.13, matplotlib 3.8, sympy 1.12, loguru 0.7, tqdm 4.60), optional
  extras (`elk`, `notify`, `video`, `notebooks`, `docs`, `dev`) and the `levisim-logs` command.
- A test suite (pytest), including a comparison against the Fortran reference implementation.
- A documentation site (Sphinx, MyST): user guide, calculation methods with a flowchart,
  conventions, logging, API reference, and a gallery of notebooks.
- Logging: WARNING-level console output by default, a rotating JSON-lines log file, an optional
  Elasticsearch sink, and `levisim-logs` to run Elasticsearch and Kibana without Docker.
- Covariance-matrix dynamics, multi-tone (Floquet) drives, Gaussian-state entanglement measures,
  and two-tone trap construction from the focal field.
- `MultiTrap` options: `tweezers=`, `beads=`, `trap_kwargs=` and `φn_dict=` in physical mode;
  `photon_recoil` (recoil heating in the quantum linear theory, on by default in physical mode);
  `cavity_drive_tweezer` / `cavity_drive_field_ratio` trap options, for a particle that scatters
  another tweezer's light into the cavity; more than 26 dimensions;
  couplings of either sign; stitched frequency ranges; `ΩModel` toy frequency models.
- Free-space `Simulation` options: `seed=`, `detection_floor=` on the recorded traces,
  photon recoil, gravity, Malitson SiO2 permittivity, stored momenta and radial traces, and a working
  second-order (Heun) integrator.
- A linear-stability report on `MultiTrap` (`drift_eigenvalues`, `max_growth_rate`, `is_stable`,
  `unstable_modes`, shown in `info`), a table of which presets are stable, a concepts page on the
  eigenvalue stability of coupled resonators, and a warning when a system is unstable or when
  `toy_params` contain keys nothing reads.
- Output-field quadrature covariance and squeezing (`levisim.multiphysics.quadrature_squeezing`) and
  the covariance of filtered cavity-output modes (`levisim.multiphysics.output_modes`).
- A README and docs showcase of three of the author's papers (PRR 5, 6 and 8), with rendered
  schematics and interactive (Plotly) figures on the documentation site.
- Curated notebooks: demos, a 100-particle showcase, and reproductions of Delić et al. (2020),
  Piotrowski et al. (2023), Vijayan et al. (2024), Pontin et al. (2025, a strongly coupled pair),
  Pontin et al. (2026, optical squeezing) and Deplano et al. (2026, stationary entanglement).

### Changed
- `MultiTrap` is now a package (`levisim.multiphysics.multitrap`): a base class holding the
  construction and the method dispatch, and three mixins for the linear-amplifier,
  hybridisation and analytic methods; the 11,294 arrays compared before and after the split
  (71 systems, all seven methods) are bit-identical.
- Physical-mode `MultiTrap`s include photon-recoil heating unless built with
  `photon_recoil=False`, which raises their occupations (e.g. one x motion at the defaults from
  44.0 to 47.3 phonons); the drift matrix, and so stability and mode frequencies, are unchanged.

### Fixed
- The analytic (closed-form) calculation methods now agree with the others for unequal tweezer
  phases and for particles off the cavity node (intra-particle couplings).
- Latent NameErrors, a doubled `info` property, single-precision complex susceptibilities in the
  Fortran reference, the free-space PSD fit normalisation, the detection floor feeding back into the
  dynamics, a stale-property hazard in `Cavity`, the cavity wavelength defaulting to 1064 nm for
  other tweezer wavelengths, and the homodyne quadrature of `homodyne_and_heterodyne_spectra`.
