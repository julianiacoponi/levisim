```{image} _static/brand/levisim_logo_light.svg
:alt: levisim
:class: only-light
:width: 460px
:align: center
```

```{image} _static/brand/levisim_logo_dark.svg
:alt: levisim
:class: only-dark
:width: 460px
:align: center
```

```{image} _static/brand/idents/levisim_idents.gif
:alt: Five short animations of the levisim logo ending on |levisim⟩
:width: 420px
:align: center
```

# levisim

```{raw} html
<p style="text-align:center; font-size:1.05em; margin:0.6em 0 1.2em;">
  <strong><a href="labs/index.html">Launch the 6 Interactive 3D Web Labs &rarr;</a></strong>
  &nbsp;&middot;&nbsp;
  <a href="getting_started.html">Getting Started</a>
  &nbsp;&middot;&nbsp;
  <a href="showcase.html">Interactive Showcase</a>
  &nbsp;&middot;&nbsp;
  <a href="ga/index.html">Geometric Algebra</a>
  &nbsp;&middot;&nbsp;
  <a href="api.html">API Reference</a>
</p>
```

`levisim` is a Python (and Fortran 2008) simulation suite for levitated optomechanics. At its core
is the quantum linear theory (QLT) of several optically levitated nanoparticles coupled by coherent
scattering to a shared cavity mode — solved by seven cross-checked analytical and numerical routes
for homodyne, heterodyne, and motional spectra. Around that core it provides composable optical,
dark-focus, Paul, magnetic, and Meissner traps; non-spherical particles, Mie scattering, and 6-DOF
rigid-body rotations; pairwise Coulomb, gravitational, Casimir, and optical-binding interactions;
Numba- and Fortran-accelerated time-domain stochastic and nonlinear cavity simulators; Gaussian-state
and two-tone entanglement analysis; and **six** interactive 3D Three.js optical-bench web labs
([Architecture](architecture.md)).

:::{figure} guide/figures/quickstart_homodyne.png
:width: 82%
:alt: Homodyne spectrum of two particles in one cavity

Homodyne spectrum of the cavity output for two particles moving in $x$ and $y$
([quickstart](getting_started.md#quickstart)), showing bare frequencies $\Omega_{j_n}$,
hybridised normal modes, and each motion's displacement spectrum below.
:::

```{toctree}
:maxdepth: 1
:caption: Start here

getting_started
interactive_labs
showcase
philosophy
```

```{toctree}
:maxdepth: 1
:caption: Guides & recipes

guide/cavity_spectra
guide/cavity_simulations
guide/stochastic_simulations
guide/measured_spectra
guide/paul_traps
guide/magnetic_levitation
guide/dark_focus
guide/vector_beams
guide/two_tone_entanglement
guide/performance_and_fortran
```

```{toctree}
:maxdepth: 1
:caption: Physics reference

concepts/conventions
concepts/calculation_methods
concepts/stability
concepts/static_cavity_shifts
concepts/particles_and_materials
concepts/traps_as_fields
concepts/interactions
concepts/rotation
```

```{toctree}
:maxdepth: 1
:caption: Notebooks & reference

notebooks
api
utilities
```

```{toctree}
:maxdepth: 1
:caption: Development

architecture
testing
contributing
provenance
```
