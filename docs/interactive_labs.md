# Interactive 3D web labs

`levisim` includes **six** interactive Three.js optical-bench laboratories that compute live
motional and optical spectra directly on an in-lab RF spectrum analyser monitor.

## Launching locally or in the browser

Run locally with the live Python `levisim` backend. The labs are a separate distribution,
`levisim-labs`, so that the library itself stays small:

```sh
pip install "levisim[labs]"      # from a clone: pip install -e . -e levisim/web
levisim-web                      # http://127.0.0.1:8765/ (lab portal)
levisim-web --lab cavity         # Coherent-Scattering Cavity Trap
levisim-web --lab tweezer        # Free-Space Optical Tweezer
levisim-web --lab two_tone       # Two-Tone Entanglement Cavity
levisim-web --lab paul           # Quadrupole Paul Trap
levisim-web --lab magnetic       # Diamagnetic Magnetic Trap
levisim-web --lab dark_focus     # Structured Dark-Focus Tweezer
python -m levisim.web --no-open  # serve without opening a browser tab
```

In the browser, interactive previews run JavaScript ports of `levisim`'s physics engines; when
served by `levisim-web`, the server synchronises exact Python calculations over
`/api/cavity/spectra`, `/api/tweezer/spectra`, `/api/tweezer/simulate`, `/api/paul/spectra`,
`/api/magnetic/spectra`, `/api/two_tone/state`, and `/api/dark_focus/state`.

Every documentation build also publishes the six browser-only labs directly on GitHub Pages
(**zero installation**):

```{raw} html
<ul>
  <li><a href="labs/index.html"><strong>Interactive Labs Portal</strong></a></li>
  <li><a href="labs/coherent_scattering_cavity/index.html">Coherent-Scattering Cavity Trap Lab</a> (<code>MultiTrap</code>, QLT, Pontin 2023 &amp; Iacoponi 2026)</li>
  <li><a href="labs/free_space_tweezer/index.html">Free-Space Optical Tweezer Lab</a> (<code>Trap</code>, <code>FreeSpaceSimulation</code>, Gosling 2024)</li>
  <li><a href="labs/two_tone_entanglement/index.html">Two-Tone Entanglement Cavity Lab</a> (<code>two_tone</code>, exact periodic state &amp; PPT entanglement)</li>
  <li><a href="labs/paul_trap/index.html">Quadrupole Paul Trap Lab</a> (<code>PaulTrap</code>, Mathieu stability &amp; micromotion)</li>
  <li><a href="labs/magnetic_trap/index.html">Diamagnetic Magnetic Trap Lab</a> (<code>MagneticTrap</code>, Slezak 2018 &amp; Hsu 2016 multipoles &amp; eddy damping)</li>
  <li><a href="labs/dark_focus_tweezer/index.html">Structured Dark-Focus Tweezer Lab</a> (<code>DarkFocusTweezer</code>, optical bottle beam &amp; Almeida 2023)</li>
</ul>
```

## The six laboratories

### Coherent-scattering cavity trap
Fabry-Pérot cavity with $N = 1\text{–}8$ vertical tweezers, volumetric standing wave, balanced
homodyne stage, and live $(2N+2)\times(2N+2)$ Linear Amplifier Model QLT spectra ($S_{hh}$,
$S_\text{het}$, $S_{x_n x_n}$, $S_{y_n y_n}$, $\mathrm{Re}\,S_{x_1 y_1}$) plus exact drift
eigenvalues flagging non-reciprocal ($\phi_2 \in [54.4°, 125.6°]$) and blue-detuned instabilities.
Presets cover the quickstart $2\times 2$ pair, Pontin 2023 cancellation point ($\Phi = 0.247\pi$)
with 3D normal-mode arrows, and Iacoponi 2026 4- and 8-particle mode combs.

### Free-space optical tweezer
1064 nm elliptical Gaussian tweezer between NA 0.77 objectives and four directional-force electrodes
(Gosling 2024). Computes one-sided motional PSDs $S_{xx}, S_{yy}, S_{zz}$, directional
cross-spectra $C_{xy}, Q_{xy}$ (quadrant sign-flip across $\psi = \pm 45°$), balanced-detector
shot-noise spectra, and live recorded stochastic time traces with Bartlett/Welch periodograms.

### Two-tone entanglement cavity
Simultaneous red- and blue-detuned cavity drives (`two_tone`, `gaussian_states`) coupling two
transverse modes into a two-mode squeezed steady state. The verdict and the read-outs (logarithmic
negativity $E_N$, smallest symplectic eigenvalue $\tilde\nu_-$ of the partial transpose, phonon numbers,
purity, Duan ratio) belong to the exact periodic state, averaged over a period of the drive. The curves
against the drive ratio $G_+/G_-$ use the rotating-wave approximation, which gives $E_N = 0.19$ instead of
0.13 at the opening settings, and are shaded where they have no steady state: from $G_+ = G_-$ on, or much
earlier when the intensity beat of the tones modulates the trap. The cooperativity 4.83 quoted there is
what an ideal reservoir needs; at the default linewidth and coupling entanglement needs 6.2.

### Quadrupole Paul trap
Ring and linear RF quadrupole traps (`PaulTrap`), with presets for a stable linear trap, a high-$q$
trap near the stability edge ($q \approx 0.85$), a Mathieu-unstable trap ($q > 0.91$), a 3D ring
trap and stray-field micromotion. Maps the
Mathieu $(a, q)$ stability diagram and characteristic exponents $\beta_j$ and plots the motional PSDs:
the exact response of Hill's equation to the gas and electrode voltage noise, with the secular lines at
their natural width and their micromotion sidebands at $\Omega_\text{RF} \pm \omega_j$, so that the area
under them is $\langle x^2\rangle$ at every pressure and up to the stability edge. A stray field along
$x$ and the particle's weight (along $y$ in the linear trap, along the axis $z$ in the ring trap) push it
off the rf null; the lab shows this shift and the excess micromotion that it drives, a line of area
amplitude²/2 at $\Omega_\text{RF}$ that is drawn 3 % wide. An unstable axis has no line and no frequency.

### Diamagnetic magnetic trap
Magneto-gravitational levitation (`MagneticTrap`) supporting both the three-harmonic pole-piece
model (`MultipoleField`) and an ideal linear quadrupole, with gas and eddy-current damping.
Presets reproduce **Slezak et al., *New J. Phys.* 20, 063028 (2018)** (field fitted to the measured
$(59.6, 96.9, 7.01)$ Hz in [`2018_slezak_magneto_gravitational_trap_njp.ipynb`](https://github.com/julianiacoponi/levisim/blob/main/notebooks/papers/magnetic/2018_slezak_magneto_gravitational_trap_njp.ipynb))
and **Hsu et al., *Sci. Rep.* 6, 30125 (2016)** (measured $(104, 130, 9.6)$ Hz; the field that they
publish gives $(106.1, 130.3, 9.56)$ Hz in the lab). The levitation margin is the largest upward force between
the pole pieces over the weight, and the trap depth the energy that takes the particle out of the cube between them,
$\lvert x\rvert, \lvert y\rvert, \lvert z\rvert \le r_0$, by the cheapest way. Plots the potential well $U(y)$, the field
$\lvert\mathbf{B}\rvert(y)$ and the motional PSDs, averaged over a resolution bandwidth of 0.05 Hz as by a
spectrum analyser: a narrower line levels off in height, but the area under it is
$\langle x^2\rangle = k_B T / (m\Omega^2)$ at every pressure.

### Structured dark-focus tweezer
Optical bottle beam (`DarkFocusTweezer`) reproducing **Almeida et al., *PRL* 131, 163601 (2023)**:
a 780 nm $\text{LG}_{00} + \text{LG}_{01}$ superposition ($\theta = \pi$) trapping a low-index
silica microsphere ($n_p = 1.45$) in clove oil ($n_m = 1.53$) via repulsive gradient forces, with
optical-shielding toggle, quartic potential $V(\rho, 0) \propto \rho^4$, non-Gaussian Boltzmann PDF
(excess kurtosis $\kappa \approx -0.81$), and overdamped QPD spectra.

## Shared lab interface features

- **Diegetic 3D controls & camera views:** drag lasers, waveplates, mirrors, electrodes, or vacuum
  gauges directly on the optical table, or use the right-hand controls drawer and *Go to* menu.
- **Flexible plot windows:** arrange up to 4 plots per tab, toggle curves, add rolling 2D
  spectrograms, pop out multiple resizable 2D windows, and export PNG/JPEG/WebP.
- **Six tool panels:** operating-point map, physics missions (with shelf trophies), pin-and-compare
  ghost curves, guided tour, command palette (`Ctrl`/`⌘` `K`), and spectrum audio synthesis
  (`?ux=none` hides panels on load).
- **Lighting, schematics & literature:** toggle darkroom / cleanroom Light mode, inspect clickable
  paper-style bench schematics, browse the curated Papers library with DOIs, or summon the lab's
  interactive LEVIBOT guide.
