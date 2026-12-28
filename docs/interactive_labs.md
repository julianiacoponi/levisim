# Interactive 3D web labs

`levisim` includes **six** interactive Three.js optical-bench laboratories that compute live
motional and optical spectra directly on an in-lab RF spectrum analyser monitor.

## Launching locally or in the browser

To run the labs on your own computer, with the Python library computing behind them, install the
`labs` extra (`pip install levisim` alone leaves them out) and start them with `levisim-labs`:

```sh
pip install "levisim[labs]"
levisim-labs
```

This serves the lab portal at <http://127.0.0.1:8765/> and opens it in your browser. `--no-open` serves
without opening it, and `--lab` opens one lab directly:

| Command | Lab |
|---|---|
| `levisim-labs --lab cavity` | Coherent-Scattering Cavity Trap |
| `levisim-labs --lab tweezer` | Free-Space Optical Tweezer |
| `levisim-labs --lab two_tone` | Two-Tone Entanglement Cavity |
| `levisim-labs --lab paul` | Quadrupole Paul Trap |
| `levisim-labs --lab magnetic` | Diamagnetic Magnetic Trap |
| `levisim-labs --lab dark_focus` | Structured Dark-Focus Tweezer |

The pages load Three.js from the internet. To run them offline, pass a local copy of the `three` package
with `--three-dir`. From a clone, `pip install -e . -e levisim/web` installs the library and the labs.

In the browser, interactive previews run JavaScript ports of `levisim`'s physics engines; when
served by `levisim-labs`, the server synchronises exact Python calculations over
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
homodyne stage, and live Linear Amplifier Model QLT spectra ($S_{hh}$, $S_\text{het}$, $S_{x_n x_n}$,
$S_{y_n y_n}$, $\mathrm{Re}\,S_{x_1 y_1}$). With $d = 1\text{–}3$ modelled axes per particle the drift
matrix is $(2Nd+2)\times(2Nd+2)$, 10×10 for two particles in x and y. Its exact eigenvalues flag
non-reciprocal ($\phi_2 \in [54.4°, 125.6°]$ and $[234.4°, 305.6°]$ for the quickstart pair) and
blue-detuned instabilities. The static cavity field can also push a particle out of its trap: the page
then names the axis, whether or not its motion is modelled, and gives no growth rate or phonon number.
The mode tilt is the direction of the x-like normal mode of the first particle, from the eigenvector
of the drift matrix. Every line has points of its own on the frequency axis, so that weakly damped
motions are drawn to their full height.
Presets cover the quickstart $2\times 2$ pair, Pontin 2023 cancellation point ($\Phi = 0.247\pi$)
with 3D normal-mode arrows, and Iacoponi 2026 4- and 8-particle mode combs, which have given
frequencies and are heated by the gas alone. Two presets have the stated parameters of ground-state
cooling experiments: Delić 2020 ($\bar n_x$ = 0.50 here, 0.43 measured) and Piotrowski 2023, whose own
coupling formula gives 2.5 and 2.1 times the couplings fitted there, and so 0.22 and 0.28 phonons where
0.83 and 0.81 were measured. The page says this beside the preset.

### Free-space optical tweezer
1064 nm elliptical Gaussian tweezer between NA 0.77 objectives and four directional-force electrodes
(Gosling 2024). Computes one-sided motional PSDs $S_{xx}, S_{yy}, S_{zz}$, directional
cross-spectra $C_{xy}, Q_{xy}$ (quadrant sign-flip across $\psi = \pm 45°$), balanced-detector
shot-noise spectra, and live recorded stochastic time traces with Bartlett/Welch periodograms.
The frequency grid has extra points on the three lines, so that each is drawn to its full height,
$S_{FF}/(m\Gamma\Omega)^2$, at any pressure.

The page opens with feedback damping on all three axes: 2.1, 2.5 and 0.2 kHz on $x$, $y$ and $z$
(a `Trap()` has the first two and none on $z$). At 4 × 10⁻³ mbar the gas damps the motion at 4.3 Hz, so
the 0.2 kHz cool $z$ from 300 K to 6.4 K. *Photon recoil* moves the bead along the beam to the balance
of the scattering and gradient forces, $z_\mathrm{eq}$, and heats it there: the recoil noise is in the
spectra and temperatures and lowers the coherence $\gamma_{xy}$ of the two motions, from 0.50 to 0.39
at 10⁻⁷ mbar.

The lines are those of a harmonic trap and a classical motion, and the telemetry says where this ends.
*Trap depth* is the energy that the bead needs to leave the trap over $k_B$ times the highest of its three
temperatures; with photon recoil it is the lower barrier on the side to which the light pushes, which
shrinks from 64 % of the depth of the well at a radius of 60 nm to 0.4 % at 95 nm. Below 10 the page warns
that the bead can escape. A temperature below the zero-point energy, $k_B T_\mathrm{eff} < \hbar\Omega/2$,
is marked too: the feedback of the model adds no noise, that of a real one keeps the bead above it. If the
light pushes the bead out of the focus, the sign on the table and the page say so.

With a local server, *Run Python Simulation* integrates the Langevin equation of the trap
(`FreeSpaceSimulation`, BAOAB) and draws the spectra of the run as dots. The run starts in the
stationary state, includes the recoil heating if it is switched on, and lasts 12 ms, or 80 ms where
the damping is weak. The area of a line still scatters by about $\sqrt{2/\Gamma T}$ from run to run,
which the page states after each run.

A recorded trace needs no server. Its samples are the motion plus the white noise of the detector, so
that the estimated spectra level off at the detection floor; the $\sigma_x$ below them is that of the
motion alone. Close to a line every frequency bin is a dot, and farther away a dot is the average of the
bins around it. Overlapping segments share data: $T_\mathrm{avg}$ is the time that they cover, and a bin
scatters as with $K_\mathrm{eff}$ independent segments. A recording belongs to its settings and is
dropped when one of them changes. The page warns if a line lies above half the sample rate, where it
would appear at a wrong frequency.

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
Optical bottle beam (`DarkFocusTweezer`) after **Almeida et al., *PRL* 131, 163601 (2023)**:
a 780 nm $\text{LG}_{00} + \text{LG}_{01}$ superposition ($\theta = \pi$) trapping a low-index
silica microsphere ($n_p = 1.45$) in clove oil ($n_m = 1.53$) via repulsive gradient forces. The sphere
feels the light averaged over its volume: a sphere much smaller than the bottle has a flat-floored,
quartic well and a non-Gaussian Boltzmann PDF (excess kurtosis $-0.41$ at 100 nm radius and 120 mW), one of
250 nm a nearly harmonic trap, and one of 650 nm no wall at all. Plots the potential with its escape
barrier, the bottle profile, the PDF and the overdamped QPD spectra, and shows how large the
radiation pressure is that the model leaves out.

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
