# Interactive 3D web labs

`levisim` includes photorealistic Three.js optical-bench laboratories that compute live motional
and optical spectra directly on an in-game RF spectrum analyzer monitor.

## Launching locally (with live Python `levisim` backend)

```sh
levisim-web                      # opens http://127.0.0.1:8765/ (lab portal)
levisim-web --lab tweezer        # open directly to the free-space tweezer lab
levisim-web --lab cavity         # open directly to the coherent-scattering cavity lab
levisim-web --lab paul           # open directly to the quadrupole Paul trap lab
levisim-web --lab magnetic       # open directly to the diamagnetic magnetic trap lab
levisim-web --lab two_tone       # open directly to the two-tone entanglement lab
levisim-web --lab dark_focus     # open directly to the structured dark focus tweezer lab
python -m levisim.web --no-open  # serve without launching a browser tab
```

When served through `levisim-web`, the browser computes interactive 60 FPS previews using exact
JavaScript ports of `levisim`'s equations (cross-checked against Python in `tests/test_web_free_space.py`
and `tests/test_web_cavity.py`) and synchronises with the live Python `levisim` server
(`/api/tweezer/spectra`, `/api/tweezer/simulate`, and `/api/cavity/spectra`) for exact `Trap`,
`FreeSpaceSimulation`, and `MultiTrap` calculations.

## GitHub Pages (zero install)

Every build of this documentation copies `levisim/web/static/` to `labs/`:

```{raw} html
<ul>
  <li><a href="labs/index.html">Interactive Labs Portal</a></li>
  <li><a href="labs/free_space_tweezer/index.html">Free-Space Optical Tweezer Lab</a> (<code>Trap</code>, <code>SpectralDensityTheory</code>, <code>SpectralDensityEstimate</code>, Gosling 2024)</li>
  <li><a href="labs/coherent_scattering_cavity/index.html">Coherent-Scattering Cavity Trap Lab</a> (<code>MultiTrap</code>, QLT, Pontin 2023 &amp; Iacoponi 2026)</li>
  <li><a href="labs/paul_trap/index.html">Quadrupole Paul Trap Lab</a> (<code>PaulTrap</code>, Mathieu Floquet stability &amp; micromotion)</li>
  <li><a href="labs/magnetic_trap/index.html">Diamagnetic Magnetic Trap Lab</a> (<code>MagneticTrap</code>, Slezak 2018 &amp; Hsu 2016 presets, gravity sag &amp; eddy damping)</li>
  <li><a href="labs/two_tone_entanglement/index.html">Two-Tone Entanglement Cavity Lab</a> (<code>two_tone</code>, RWA Lyapunov &amp; PPT entanglement)</li>
  <li><a href="labs/dark_focus_tweezer/index.html">Structured Dark Focus Tweezer Lab</a> (<code>DarkFocusTweezer</code>, optical bottle beam, non-Gaussian PDF &amp; Almeida 2023)</li>
</ul>
```

## Free-space optical tweezer lab

Models a 1064 nm elliptical Gaussian optical tweezer inside a darkroom quantum optics lab with a
sapphire-viewport UHV vacuum chamber, opposing NA 0.77 aspheric objectives, four radial feedback
and directional-force electrodes (Gosling 2024), N-BK7 glass PBS and 50/50 beam-splitter cubes, balanced
forward-scattering $x$/$y$ photodetectors, and a benchtop RF spectrum analyzer monitor:

- **Direct 3D diegetic controls**: drag the trapping laser head ($P$), the $\lambda/2$ waveplate
  ($w_{x0}$ ellipticity), the four-electrode ring (directed-force angle $\psi$), the vacuum gauge
  ($P_\mathrm{gas}$), or the feedback controller ($\Gamma_\mathrm{fb}$); click the in-game
  monitor to focus the camera onto it.
- **In-game monitor**: switch between **RF Analyzer**, **`levisim` `xmgrace`**, and **Quantum OLED**
  themes; toggle the physical monitor power **ON/OFF**. The plots are arranged with the **Plots**
  button (see [Monitor plots, tabs and pop-out windows](#monitor-plots-tabs-and-pop-out-windows)).
- **Spectra**: one-sided motional PSDs $S_{xx}, S_{yy}, S_{zz}$, directional cross-spectra
  $C_{xy}, Q_{xy}$ (showing the quadrant sign-flip across $\psi = \pm 45^\circ$), optional overlaid
  simulated periodogram points, and optical balanced-detector spectra in shot-noise units.

## Coherent-scattering cavity trap lab

Models a high-finesse Fabry-Pérot optical cavity with thick fused-silica curved HR mirrors, copper
piezo flexure stages, a volumetric intracavity standing wave whose brightness tracks $|\alpha|^2$,
a toggleable UHV sapphire vacuum chamber, $N = 1\text{–}8$ vertical high-NA tweezer traps, a
downstream N-BK7 50/50 beam-splitter balanced homodyne stage, and a benchtop RF spectrum analyzer:

- **Direct 3D diegetic controls**: drag the right cavity mirror piezo (detuning $\Delta/2\pi$),
  the left mirror standing-wave stage ($\Phi$), the $\lambda/2$ polarisation waveplate ($\theta$),
  the electro-optic phase modulator ($\phi_2$), the local-oscillator piezo mirror ($\theta_\mathrm{hom}$),
  or the UHV vacuum gauge ($P_\mathrm{gas}$); click the monitor to zoom straight in.
- **Live QLT & stability**: computes full $(2N+2)\times(2N+2)$ Linear Amplifier Model homodyne
  $S_{hh}(\omega)$, heterodyne $S_\mathrm{het}(\omega)$, hybridised position PSDs $S_{x_n x_n}, S_{y_n y_n}$,
  and cross-spectra $\mathrm{Re}\,S_{x_1 y_1}(\omega)$ alongside exact complex drift-matrix
  eigenvalues $\lambda$ on a live stability plot — flagging non-reciprocal instability
  ($\phi_2 \in [54.4^\circ, 125.6^\circ]$ or blue detuning $\Delta > 0$) both on screen and in 3D.
- **Presets**: Quickstart $2\times 2$ ($\phi_2 = 30^\circ$ stable and $90^\circ$ unstable),
  Pontin 2023 node / cancellation point ($\Phi = 0.248\pi$) / off-node with 3D normal-mode orientation
  vectors, and Iacoponi 2026 4- and 8-particle mechanical mode combs.

## Magnetic trap lab

Models the magneto-gravitational trap of Slezak et al., New J. Phys. 20, 063028 (2018),
[doi:10.1088/1367-2630/aacac1](https://doi.org/10.1088/1367-2630/aacac1), and its predecessor Hsu et
al., Sci. Rep. 6, 30125 (2016), [doi:10.1038/srep30125](https://doi.org/10.1038/srep30125): a
diamagnetic particle between four pole pieces, held up against gravity by the field gradient.

- **Field models**: the *pole-piece trap* is the papers' own local model, the quadrupole $(2,-2)$,
  hexapole $(3,1)$ and octupole $(4,-4)$ solid harmonics of the magnetic scalar potential
  (`MultipoleField`) about the trap centre. Gravity pulls the particle below the field zero, where
  the three frequencies differ: transverse $x$, vertical $y$ and a weak axial $z$. The *ideal linear
  quadrupole* $\mathbf{B} = (b'x, -2b'y, b'z)$ is kept for the illustrative presets.
- **Presets from experiments**: *Slezak 2018*, a silica sphere of diameter 1.54 μm, at the
  pressure of the thermal calibration ($10^{-4}$ Torr) and in ultra-high vacuum
  ($2\times10^{-10}$ Torr); the lab returns the measured $(59.6, 96.9, 7.01)$ Hz. Slezak et al. print
  no multipole coefficients, so the lab uses the fit to their frequencies made in the notebook
  [2018_slezak_magneto_gravitational_trap_njp](https://github.com/julianiacoponi/levisim/blob/main/notebooks/papers/magnetic_and_superconducting/2018_slezak_magneto_gravitational_trap_njp.ipynb)
  ($a_2 = -0.79363$ T, $a_3 = 0.007238$ T, $a_4 = 0.22319$ T at $y_0 = 75$ μm). *Hsu 2016*, a 28 pg
  nanodiamond cluster with the published coefficients ($-1.3$, $0.018$, $0.72$ T), which give
  $(106.1, 130.3, 9.56)$ Hz against the published $(104, 130, 9.6)$ Hz, the difference being the
  two-figure rounding of the coefficients.
- **Plots**: motional spectra $S_{xx}, S_{yy}, S_{zz}$, the potential well $U(y)$ and the field
  $\lvert\mathbf{B}\rvert(y)$ on the vertical axis. Lines narrower than 0.05 Hz are drawn 0.05 Hz
  wide (in ultra-high vacuum the gas-limited width is far below anything a screen can show); the gas
  damping itself is in the telemetry.

## Dark focus tweezer lab

Models the structured dark focus tweezer (optical bottle beam) of Almeida et al., Phys. Rev. Lett.
131, 163601 (2023), [doi:10.1103/PhysRevLett.131.163601](https://doi.org/10.1103/PhysRevLett.131.163601):
a 780 nm superposition of a Gaussian $(\ell=0, p=0)$ and a Laguerre-Gauss $(\ell=0, p=1)$ mode
modulated by a spatial light modulator (SLM) with relative phase $\theta = \pi$, trapping a
low-refractive-index $\mathrm{SiO}_2$ microsphere ($R = 575$ nm, $n_p = 1.45$) immersed in clove oil
($n_m = 1.53$, $m = n_p/n_m < 1$) via repulsive optical gradient forces.

- **Direct 3D diegetic controls**: drag the 780 nm laser head ($P_0$), the Holoeye SLM (relative
  phase $\theta$ with live Mode-Monitor CCD profile), the trapping objective ($\mathrm{NA}$), or the
  clove-oil sample cuvette ($n_m$).
- **Optical shielding & trap loss**: toggle the passing microdumbbell to see repulsive optical
  shielding by the bright bottle barrier; switch to the *Pure LG01 Mode* or *Silica in Water*
  ($n_p > n_m$) presets to observe trap loss when the dark core fills in or the gradient force turns
  attractive.
- **Plots**: overdamped QPD position PSD $S_{xx}(f), S_{zz}(f)$ with effective corner frequency
  $f_{c,\mathrm{DFT}} \approx 13.4$ Hz, anharmonic bottle potential $V(\rho, 0) \propto \rho^4$ vs
  axial $V(0, z) \propto z^2$, non-Gaussian Boltzmann PDF $P(x)$ (platykurtic, excess kurtosis
  $\kappa \approx -0.81$) against a matched Gaussian, and bottle intensity profiles $I(x), I(z)$.

## Monitor plots, tabs and pop-out windows

Every lab has a catalogue of plots, and the **Plots** button arranges any of them on the monitor:

- **Tabs**: a tab holds any subset of the catalogue, up to four plots, in any order (one plot fills
  the screen, two are stacked, three and four form a grid). Tabs can be added, renamed and removed,
  and are also clickable on the 3D screen itself.
- **Curves**: each curve of a plot can be switched off and on; the axes rescale to what is shown.
- **Pop-out windows**: every tab can be opened in its own 2D window, so several can be open at once.
  The windows follow the live data, can be dragged and resized, and show a cursor read-out of every
  curve.
- **Spectrogram**: a rolling heat map of a tab's first plot, as one more plot on the tab.
- The layout is remembered per lab in the browser's local storage; **Reset** restores the defaults.

The axes are ranged from the data, so that no curve leaves its frame: limits passed by a lab are a
minimum window that the data always widen, logarithmic axes end on whole decades, and legends and
reference labels are placed outside the curves. In a browser console `__LEVISIM_PLOT_AUDIT__()`
returns, for every tab, the fraction of plotted samples outside each frame (all zeros).

## Light Mode and the bench schematic

**Tool panels.** A column on the left of every lab holds six tools: an **operating-point map**
(drag the point across a map of the lab's figure of merit), **missions** (targets to reach with the
lab's own controls), **pin and compare** (ghost curves and a table of differences against a pinned
state), a **guided tour**, a **command palette** (Ctrl/⌘ K, or `/`) and **listen** (the spectrum as
sound). The Tools box at the top of the column shows or hides each panel, and its "–" minimises the
column to that box; the choice is remembered. `?ux=map,tour` in a lab's address shows just those
panels at first, and `?ux=none` none of them. The controls drawer on the right has its own "–",
which folds it to its title bar, so that the bench behind it is in full view.

**Mode: Light** switches the lab from the darkroom to a studio-lit cleanroom: a neutral grey sweep,
a brushed-aluminium table, black hardware and a white `xmgrace` screen, with a single key light and
a tone curve that keeps colours saturated. Laser beams are drawn opaque there instead of additively,
since light added to a pale table only bleaches.

Each table carries a **schematic sticker** at the front, right of the experiment, with the lab's
stability sign standing just behind it. The schematics are drawn in the style of the optics diagrams
of the field's papers (that of Alexander Franzen's
[ComponentLibrary](http://www.gwoptics.org/ComponentLibrary/) for Inkscape and Illustrator); the
icons are levisim's own canvas drawings (`shared/optics_icons.js`), and none of that library's
artwork is included, because its CC BY-NC licence does not fit this GPL package. Every beam on a
sheet runs unbroken from its laser into the components it reaches. The cavity lab's sheet follows
its **Trapped Particles N** slider: one laser split into N tweezers, through one objective, holds N
particles along the cavity axis, and the sheet (and its pop-out, if open) is redrawn when N changes.
