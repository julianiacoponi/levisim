# Changelog

All notable changes to `levisim` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (0.x and pre-releases such as 1.0.0rc1: the API may still change;
from 1.0.0 the public API is stable within a major version).

## [Unreleased]

### Changed
- `levisim.ga` is rewritten in the oriented style of numga's articles "Why orientation" and
  "Complementarity", at the suggestion of numga's author. Every quantity is typed by grade and
  orientation (`Field` and `Rate` as `Bivector+`, wavefronts and readouts as `Vector+`, positions,
  dipoles and forces as `Antivector-`, excitations, torques and Gaussian states as intrinsic
  elements of complementary grade); the electric field is never a vector but the field read on the
  patch a direction sweeps in time; scalars are regressive pairings, extrinsic factor first; the
  metric enters only through named duality maps (`vacuum`, a moment's `dual`). Energy and flow come
  from the stress-energy map, the Paul saddle is a quadric, the noise spectrum a covariance map
  carried forward by an adjugate, the array's coupling a readout, and a Hamiltonian a generator
  paired with the state it carries. Numerical results are unchanged (the exported page data are
  the same to rounding); `algebra.I`, `relative`, `relative_wedge`, the plane lists and the
  `*_bivector` names of `gravity_entanglement` are gone, and `libration.torque` now takes a typed
  response and field. Tests gain mirror tests of the readings, of the torque's power and of the
  state's energy.

### Added
- `levisim.ga.gravity_entanglement` and an eleventh scene of `docs/ga/index.html`, "Entangled by
  gravity": two masses coupled by the second-order term of their gravity, as in Krisnanda et al.,
  npj Quantum Inf. 6, 12 (2020). The ten quadratic Hamiltonians of two modes are the bivectors of
  Cl(3, 2), a Gaussian state is a bivector, the motion is a rotor sandwich, and the logarithmic
  negativity is read from the square of the partially transposed state. A closed form for equal
  masses in equal squeezed thermal states holds down to η of 10⁻²⁰, with gas heating and released
  masses. Tested against `MultiTrap` with `NewtonianGravity`, `multiphysics.covariance` and the
  paper's results. The scene has presets from Krisnanda et al., Bose et al. (2017) and Weiss et al.
  (2021), a step-by-step picture of the separability test, working-point maps and a comparison
  with Coulomb and Casimir couplings; the door timetable of the web labs lists it.
- `docs/ga/index.html`: the controls of each scene sit beside its picture. A row above the picture
  holds what the picture shows, with the flow tracers (which now switch off in every view), and
  three tabs that open a drawer beside it: Parameters, Numbers and Presets. Parameters has two
  drop-downs listing every slider of the scene; the two chosen appear as sliders above a map of
  the pair, whose regions a legend names, followed by the scene's other choices. Every scene has
  such a map and at least four sliders (new: laser power and liquid temperature for the dark focus,
  sphere radius for the diamagnetic trap, trap strength and gas pressure for the four traps,
  detuning and bead radius for coherent scattering, y frequency and gas pressure for the noise
  bath, polarisation angle and power ratio for optical binding, laser power and gas temperature
  for libration). Choices that belong to a plot sit under that plot. "reset" is a small link under
  the play symbol. Under each picture a line gives its time scale (how much the light, the
  particle or the run is slowed or sped up, and where two motions are on different clocks) and a
  note describes the view now chosen; the same descriptions open each scene's explanation.
  Oscillating particles leave a faint trail, and the sphere of the dark focus is drawn at a running
  average of its Brownian path. The trap scenes are in the order tweezer, Paul trap, diamagnetic
  trap, dark focus (on the page, in the four-traps tiles, in the READMEs and on the door timetable
  of the web labs). The main picture is never taller than the room under the bar; on wide windows
  it stays beside the text. Below the picture only the plots fold away.
- `docs/guide/scripts/ga/export_scenes.py`: `radius_scaling` exports how levisim's couplings change
  with the bead's radius, for the radius slider of the coherent-scattering scene.
- `levisim.ga`, an optional subpackage (`pip install "levisim[ga]"`) that restates ten pieces of
  levisim's physics in geometric algebra with [numga](https://github.com/EelcoHoogendoorn/numga):
  `tweezer_focus`, `coherent_scattering`, `directional_noise`, `array_modes`, `dark_focus`,
  `paul_trap`, `diamagnetic`, `optical_binding` and `libration`, on the shared `algebra`.
  `tests/test_ga.py` checks each against the existing code (`FocussingOptics`,
  `scattering_amplitude`, `SpectralDensityTheory`, `MultiTrap.drift_matrix`, `DarkFocusTweezer`,
  `PaulTrap`, `MagneticTrap`, the optical-binding Green function and `optical_torque`).
  `levisim/ga/README.md` gives the mathematics.
- `docs/ga/index.html`, an interactive page of ten scenes built on `levisim.ga`, copied into the
  documentation site at `ga/` and linked from the showcase and the README; a film of each scene in
  `docs/ga/media/`; and the scripts that export its data and record the films
  (`docs/guide/scripts/ga/`).
- On the geometric-algebra page: the bead's thermal motion in the tweezer focus, from
  `tweezer_focus.trap_frequencies`; three ways of cooling (parametric feedback, cold damping, a
  cavity) shown acting on each trap's well; stability warnings for the dark focus, the Paul trap,
  the diamagnetic trap and unstable arrays; and "lose a random particle" in the array scene, solved
  in the page with `array_modes.output_spectrum` and `homodyne_spectrum`, closed forms that equal
  levisim's spectra. Working-point maps and criterion plots for the four traps, with
  `tweezer_focus.trap_depth` and `axial_force_ratio` for the tweezer. A second colour palette. A pressure slider in the trap scenes quotes levisim's gas damping of the sphere.
- A timetable of the ten geometric-algebra scenes taped to the door of every web lab
  (`shared/ga_timetable.js`): a click opens it to read, and each row opens its scene in a new tab.
  The page links back to the lab for each scene.
- `levisim.analysis.spectral_estimates`: `block_spectra` (the one-shot, one-sided PSDs and CSD of
  every block of two traces, windowed, by default with a four-term Blackman-Harris window, and cut to
  a band), `force_matrix_fit` (the 2x2 in-plane force spectrum of a directional noise bath from
  band-averaged spectra, with the cross term fitted from the co-spectrum, the quadrature spectrum or
  both) and `principal_axis` (its direction and directed and isotropic strengths). These are the
  analysis of the directional-force chapter of the author's thesis (after Gosling et al., PRR 6,
  013129, 2024), moved into the package; `tests/test_spectral_estimates.py` covers them.
- A logo and a favicon. The logo is the word inside a ket with a terminal cursor, `|levisim█⟩`: its
  `v` is a focusing tweezer with a silica sphere at its waist, and the favicon is that `v`. The logo
  heads the README, the PyPI page, the landing page and sidebar of the documentation and the portal
  of the web labs. Every page of <https://julianiacoponi.github.io/levisim/> links the favicon
  (documentation pages, web labs and any standalone page), and `levisim-web` serves it, also at
  `/favicon.ico`.
- `docs/brand/make_brand_assets.py` draws every brand file (`docs/_static/brand/`, with copies of
  the favicon and the full logos in `levisim/web/static/`, which ship in the wheel), and
  `docs/brand/README.md` lists them. Regenerating needs `cairosvg` and `pillow`; installing,
  testing and building the documentation do not.
- `docs/check_favicons.py`, run by the docs workflow after each build: fails if a page of the built
  site has no favicon link or links an icon file that is not there. `tests/test_brand.py` checks
  the same for the packaged web lab pages, that every file under `levisim/web/static/` is covered by
  the package-data globs, and that the tracked brand files are what the generator draws.
- Five animated logos ("idents") under the badges of the README, one after another in a 47 s loop,
  each ending on `|levisim⟩`: a push-in from an optical table through a chamber port (Avenir), cavity
  mirrors that squeeze the word and fold into the ket (Computer Modern), tilted tweezers that trap a
  thermal bath of letters into italics (Baskerville Italic), a laser that types the word (DejaVu Sans
  Mono) and a font superposition collapsed by a probe beam, landing on the logo
  (`docs/_static/brand/idents/levisim_idents.gif`, rendered with Mitsuba 3).
- Web labs, round H: the labs' own logo, `|levilabs⟩`, with one spectrum across its letters (tilted a
  little, the v lit in its own colour) and a soft bloom; on the landing page it is `|levisim⟩` until
  the pointer is on it, when 'sim' is lifted away on red tweezer beams and 'labs' lowered in on
  beams of the spectrum, as in the idents. The levibots logo has its letters in the spectrum and a
  white v; the geometric-algebra page has `|levig∧a⟩`, g ∧ a set as mathematics with the v and the
  wedge in orange (`docs/brand/make_lab_logos.py`, whose `--options` themes are blended in OKLab).
  Every lab's favicon is the focus-v in the spectrum. The levibots button stands in its own box
  between the toolbar's two; the Labs menu shows each lab's levibot sticker. In the character
  select each robot has its own show (Freida rolls, twirls and hops on her jets; Ali runs along his
  rail, his hoist bouncing, pulling faces on a screen twice the size; Quentin's cables bend as he
  lifts his hands to the jacks on his head, a jolt and sparks as they click in, then he loses his
  particle; Magnus splays his legs and hovers; Anti & Stokes apparate, then their top half spins
  twice round, carrying the heads round at half the rate like a spin-½, and vanishes and reappears
  with the heads swapped; Nyx beats its wings high and turns its head right round), the robots are
  bigger, and the Visit/Call button sits in the robot's story. The robots stand bigger on the
  benches. Papers and research groups carry the institution of the group or the paper's first
  author, with the groups first. The two-tone lab shows its combined beam from the beamsplitter to
  the cavity, and ENTANGLED in purple or SEPARABLE in orange on its sign and at the focus. The
  cavity lab gives the steady-state phonon number of each motion (Lyapunov equation, in the browser
  and in the Python engine) and two ground-state presets: Delić 2020 (1D) and Piotrowski 2023 (2D),
  added to the papers. The door's 'Timetable' mentions its scenes' data visualisation.
- Web labs: the monitor's plots are chosen freely instead of from fixed combinations. A **Plots**
  button arranges any subset of a lab's plots into tabs (up to four plots a tab, in any order, with
  single curves switched on and off); tabs can be clicked on the 3D screen, and every tab can be
  popped out into its own 2D window, several at a time. New plots: the field `|B|(y)` (magnetic),
  a zoom on the secular lines (Paul), motional spectra per axis and the drift eigenvalues as a
  plot of their own (cavity).
- Magnetic-trap web lab: presets from Slezak et al., New J. Phys. 20, 063028 (2018) and Hsu et al.,
  Sci. Rep. 6, 30125 (2016), with a pole-piece field model (three multipoles, `MultipoleField`) in
  the browser engine and in `/api/magnetic/spectra` (`field_model='multipole'`), giving the papers'
  three distinct frequencies. The ideal quadrupole remains for the illustrative presets.
- Web labs: bench schematics redrawn as paper-style optics diagrams (own glyphs, in the style of
  ComponentLibrary), on a sticker at the front of the table with the stability sign behind it.
- Web labs: a furnished lab around the optical table, shared by every lab
  (`shared/lab_room.js`): an electronics rack, a whiteboard and a shelf of optics, the door of the
  laser controlled area with a LASER ON lamp and goggles, a cable tray, a turbo pump cart, a gas
  cylinder, a background optical table, and a ceiling with light panels and filter units. It adds
  about 5k triangles, follows the Dark/Light theme, and stays behind or beside the table, out of
  every camera bookmark's view of the experiment and the monitor.
- Web labs: six tool panels in a column on the left of every lab (operating-point map, missions,
  pin and compare, guided tour, command palette, listen), shown or hidden from a Tools box that also
  minimises the column; the controls drawer on the right can be minimised to its title bar.
- Web labs: the cavity lab's schematic follows the number of trapped particles, with one laser split
  into N tweezers (a tweezer-array icon) and one particle per trap; beams on every schematic run
  unbroken from laser to detector.

- Web labs: a Robot guide in the Tools box (off until chosen): each lab has its own robot (Freida,
  Ali, Quentin, Magnus, Anti & Stokes and Nyx) that arrives on a free spot of the table, does a job on
  the bench and leads a tutorial of the lab's physics in speech bubbles, with live numbers from the
  lab's engine and a joke at every step.
- Web labs: a colourful landing page with a rendered preview of every lab, whose particles move in
  a short loop while the mouse is over its card (or it has keyboard focus), and a Papers section
  listing each paper the labs are built on with its DOI (`shared/references.js`).
- Web labs: a menu of the labs in the toolbar; stability, telemetry and plots in floating windows
  that can be moved and resized; clicking the monitor opens a plot window with its own tabs, a
  settings panel (plots, curves, spectrogram, screen type) and a button for another window.
- Web labs: a text size menu ("Aa", beside the theme icon) with four sizes; the default is a little
  larger than before. The 3D view does not move when the text size changes.
- Web labs: the Dark Focus Tweezer lab has the same chrome, tool panels (maps, missions, a guided
  tour, Listen) and robot guide as the other labs.
- Web labs: a paper inbox in the room (a letter tray on the back-wall shelf, one stack per paper)
  and a Papers window: each lab's papers in three kinds (Experiments, Proposals, Foundations, in
  the colours of the colour zones), with what the lab takes from each, the abstract of papers
  published under CC BY and a short summary of the others.
- Web labs: a LEVIBOTS dock in the room where the six lab robots wait. The lab's robot flies
  from it to the bench and back on little drone rotors, on a path planned round the monitor and
  the bench; clicking the dock (or "Meet the LEVIBOTS" in the Labs menu) zooms in to a character
  select, from which any robot takes you to its lab. The robots' text moves on only when clicked.
- Web labs: a whiteboard for each lab, with that lab's physics; click it to draw on it (pens, eraser,
  restore), which lasts until you leave the lab.
- Web labs: a PAPERS in-tray on the front right of the optical table and a Papers button in the
  toolbar open the papers window; Go to lists every clickable place (the tray, whiteboard,
  LEVIBOTS dock, schematic sticker and stability alarm); clicking the warning sign opens the
  stability window.
- Web labs: a vacuum pump station in the room with gauges and valves, its line running under the
  table to the experiment's chamber, and levisim stickers on the back of the monitor.
- Web labs: a telemetry screen under the warning sign shows the lab's readouts at all times; the
  cavity lab's mode-orientation arrows at the focus carry floating labels, with arcs marking the
  dynamic (Θ_dyn) and static (Θ_CS) twists of the mode axis and their true angles; every vacuum
  chamber has a glass porthole in its top flange; Freida fires little jet thrusters to take off
  and land.
- Web labs, papers: the papers behind the labs, 62 of them (DOIs checked against Crossref), are now
  mostly the levitated-optomechanics work since 2010 (Vienna, Zurich, Barcelona and Innsbruck, UCL,
  King's, Florence, Warwick, Southampton and the US groups) with the foundations of optical trapping,
  cavity cooling, magnetic levitation and entanglement. A Research groups list links twelve groups'
  own pages, in each lab's Papers window and on the landing page, whose paper chips and Papers
  section `scripts/build_landing_papers.mjs` now regenerates from `shared/references.js`.
- Web labs: a trophy podium on the shelf above the whiteboard, three steps for a lab's three
  missions, with a levisim trophy (the logo's red cone and its trapped pearl) and a plaque naming the
  achievement for each mission done. It is in the Go to menu, and a click on it opens the Missions.
- Web labs: the levibots logo, `|levibots⟩`, in levisim's own font and style (light and dark,
  `docs/brand/make_levibots_logo.py`), its 'o' a robot's head; the character select is now a
  turntable of the robots, the one at the front under a spotlight, turned by ‹ › buttons, the arrow
  keys or a drag, with each robot's story shown when it is clicked.
- Free-space tweezer lab: a Time Trace panel. The live trace can be paused; a recording fills the
  time-trace plot over its whole duration and then stays frozen on it until 'Resume live trace'.
- Web labs: the levisim logo heads the toolbar, and the descriptors under a lab's name link to where
  the documentation explains them, or to the paper they cite.
- Web labs: the levibots live in a hangar of twelve bays (six to spare) in the laser-enclosure frame
  at the back on the right, and every lab opens on an overview from above and to the left of the
  table that takes it in; the first robot of a visit is watched flying from it before the view comes
  down to the bench (Go to ▸ Overview goes back). The character select is now a foreground over the
  lab, which goes out of focus, with the spotlight coming down from the ceiling.
- Web labs: missions are bronze, silver and gold, and their trophies are made of the medal's metal,
  with a cup in the lab's own colour and handles that float beside it on a crackle of current.
  Restart now works (its buttons were rebuilt on every update and missed clicks); with trophies won
  it asks before it resets the lab's missions and takes the trophies off the podium.
- Web labs: the papers fold away by kind with a click on the kind's chip, and each kind runs as a
  timeline, oldest first, on the landing page, in the controls drawer and in the papers window.
- Web labs: the character select's robots are their own models, live, moving as they do in the
  hangar, with the hangar plainer to see behind them; a 'levibots hangar' button in the toolbar (in
  place of Schematic, which still opens from the sticker or Go to); the Go to menu in sections (the
  experiment, around the room, the lab and the levibots); Escape leaves the whiteboard.

### Changed
- `DISCLAIMER.md` is now a short summary of which LLM did what; the detail is in the commit and
  pull-request history.
- Web labs: the character select starts below the toolbar, which stays in use (a view, place or lab
  picked there leaves the select); the robots' names sit on pills that hold in light mode; the
  podium's gold bands sit below its step tops, which no longer flicker; on the landing page the
  research groups come before the papers.
- Web labs: papers run newest first; a mission's Restart resets that mission alone (warning that its
  trophy goes, if it was won); the whole hangar takes a click, not only its sign; the plot window's
  tabs narrow to fit, with a count, so none is out of sight; 'Physics: …' is on the telemetry screens
  (the Status window and the sign) instead of the toolbar; the PAPERS tray holds a stack per kind of
  paper with a sticky note in the kind's colour, and is deeper.
- Coherent-scattering cavity lab: the phase and polarisation are set per tweezer (the standalone
  polarisation and second-phase sliders are gone, even for one trap); with one particle, Cavity Focus
  looks straight down on it, against a dark plate and without the porthole's glass.
- Web labs: 'Physics: …' has an island of its own in the middle of the toolbar; the title at its top
  left is plain text again (no logo, no link); Nyx, picked in the character select, beats its wings
  and turns its head right round and back on a perch that stays still.
- Web labs: Anti and Stokes have their red and blue heads back (with the frost and the fire), each
  head names itself under the pointer, and their lines in a speech bubble are in their colours; the
  levibots are written in lower case everywhere; the stickers end each robot's name with levisim's
  red cursor, with new mottos for Freida, Ali and Nyx; the plot window has a rule between its tabs
  and its buttons; Magnus's field lines reach the floor when he is off the table; and the Status
  window looks like the sign's screen on the table, dark or light with the theme.
- Web labs: every plot is ranged from its data, so curves are no longer cut off by the frame; the
  frequency grids of the magnetic and Paul labs are refined around each resonance, so narrow lines
  are drawn to their full height; the tweezer lab's frequency window follows its three lines.
- Web labs: Light Mode is a studio-lit cleanroom (neutral backdrop, brushed-aluminium table, opaque
  beams, lower exposure) instead of a brighter darkroom, with a matching high-contrast interface.
- Web labs: the "bench" view is framed to include the front edge of the table and is centred in the
  part of the window that the controls drawer leaves free; in a narrow window the camera zooms out
  to keep the same width of table in view.
- Web labs: the toolbar is gathered into groups: the theme icon beside the title, Reset view
  (instead of "Bench"), Go to and Chamber menus, one Plots button; the panels always sit below it,
  however many rows it takes. The tool panels are in two groups, "Guides & missions" and
  "Explore & measure". Subscripts (E_N, θ_hom, G_+ ...) are drawn as real subscripts.
- Web labs: each lab cites the papers it is built on. The Paul trap lab cited only a paper on gas
  damping; it now cites Dania 2024 and Leibfried 2003. Houlton 2018, Melo 2020, Simon 2000, Duan
  2000 and Vidal 2002 were added where the labs use them.
- Web labs: the robots' opening lines stay up long enough to read, with buttons to step between
  them; the plot windows' settings button is labelled; the ceiling is hidden when the camera is
  above it.
- Web labs: the physics badge says where the physics runs ("Physics: in browser" or "Physics:
  Python levisim + browser") instead of "60 FPS JS", which read as a frame rate.
- Web labs: Record Trace in the tweezer lab records live into the time-trace plot (an exact discretisation
  of the damped, thermally driven oscillator) and can be stopped; it called a function that no longer
  existed.
- Web labs: stability and telemetry share one Status window (closed until asked for); the PAPERS
  tray is as big as the schematic sticker and stands in the table's front-right corner, and the
  bench view pulls back to show the whole front of the table; each lab opens with the controls
  drawer and the tool column open and only the robot guide shown; of the LEVIBOTS dock only the
  robots and the sign take a click; the robots' speech bubbles hold still under the pointer and
  stay clear of the controls drawer; Ali stands as tall as the cavity's beamsplitter; the default
  text size is the former "Extra large", with two smaller and two larger sizes.
- Web labs: the stability sign is one screen, the state (a green-lit STABLE with a tick, or
  CAUTION: UNSTABLE) and its reason in the state's colour above the telemetry; plot windows resize
  from any corner, export their tab as PNG, JPEG or WebP, and set the plots' text size; the robots'
  speech bubbles have a close box, and clicking the robot brings them back where they were; in the
  cavity lab the first tweezer's top lens fades when looked down on through the chamber's new top
  porthole (Go to ▸ Above the first trap), and the mode angles are shown for one trap only by
  default; Magnus levitates on his field lines, Nyx swoops in on her wings to a perch that rises out
  of the table, and Anti (frosted, cold) & Stokes (molten, hot) travel by quantum jump; LEVIBOTS
  has a logo in the style of levisim's, and each lab's robot has two stickers on the monitor's back.
- Web labs: every cable plugs into its connectors. On the bench, the detectors, feedback box, rf
  resonator and gap controller are cabled to BNC inputs on the monitor and to feedthroughs on the
  chamber's flange, with plugs on each end, lying on the table in between (the magnetic trap's gap
  controller has a cable of its own); in the room, the tray's cables come out of the wall and go
  into the rack and the vacuum cart, the pumps are joined by bellows, and the fibre, the nitrogen
  hose and the lamp's conduit end on their devices. Detectors that faced away from their beam now
  face it. `tests/test_web_cables.py` checks that every cable ends on its ports and passes through
  nothing.

## [1.0.0rc1] - 2026-11-26

The first release candidate of levisim 1.0 ("round 5"). levisim now simulates levitated particles
beyond one bead in one optical tweezer: time-domain cavity simulations with output-light records,
interactions between particles, Paul and magnetic traps and their hybrids with tweezers,
non-spherical particles and materials, and rigid-body rotation. Install the pre-release with
`pip install --pre levisim` (add `[fast]` for the compiled numba kernels). The public API may still
change before 1.0.0; from 1.0.0 it follows semantic versioning.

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
  `Bead`, kept permanently), `Ellipsoid`, `Spheroid`, `Cylinder`/`Rod`/`Disk`, `Dumbbell`,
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
