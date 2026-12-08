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

# levisim

`levisim` is a Python (and Fortran 2008) simulation suite for levitated optomechanics. At its core
is the quantum linear theory (QLT) of several optically levitated nanoparticles coupled by coherent
scattering to a shared cavity mode — solved by seven cross-checked analytical and numerical routes
for homodyne, heterodyne, and motional spectra. Around that core it provides composable optical,
Paul, magnetic, and Meissner traps; non-spherical particles, Mie scattering, and 6-DOF rigid-body
rotations; pairwise Coulomb, gravitational, Casimir, and optical-binding interactions; Numba- and
Fortran-accelerated time-domain stochastic and nonlinear cavity simulators; Gaussian-state and
two-tone entanglement analysis; and five interactive 3D Three.js optical-bench web labs.

The [Architecture](architecture.md) page shows how the pieces of `levisim` fit together, from the core
utilities and single-particle physics up to the web labs and notebooks.

:::{figure} guide/figures/quickstart_homodyne.png
:width: 80%
:alt: Homodyne spectrum of two particles in one cavity

Homodyne spectrum of the cavity output for two particles moving in $x$ and $y$
(the [quickstart](getting_started.md#quickstart)), with each motion's bare trap frequency
$\Omega_{j_n}$ and the four normal modes marked; below it, the displacement spectrum of each motion.
:::

```{toctree}
:maxdepth: 2
:caption: Start here

getting_started
interactive_labs
showcase/index
```

```{toctree}
:maxdepth: 2
:caption: User guides

guide/index
```

```{toctree}
:maxdepth: 2
:caption: Physics & theory

concepts/cavity_optomechanics
concepts/particles_and_traps
```

```{toctree}
:maxdepth: 2
:caption: Utilities & workflow

utilities/index
```

```{toctree}
:maxdepth: 2
:caption: Notebooks & papers

notebooks
```

```{toctree}
:maxdepth: 1
:caption: Reference & development

architecture
api
testing
contributing
provenance
```
