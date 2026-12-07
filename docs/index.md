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

## How the pieces fit together

```mermaid
flowchart TD
    classDef core fill:#eef2f7,stroke:#4a607a,stroke-width:1.5px,color:#1a2433
    classDef physics fill:#e6f4f1,stroke:#1b7a6e,stroke-width:1.5px,color:#0d3b35
    classDef multi fill:#ede8fb,stroke:#5b3cc4,stroke-width:1.5px,color:#241459
    classDef sim fill:#fff3e0,stroke:#c46d12,stroke-width:1.5px,color:#4a2600
    classDef analysis fill:#fce8ef,stroke:#b82e5c,stroke-width:1.5px,color:#4d0f24
    classDef front fill:#e8f1fd,stroke:#1f5fa8,stroke-width:1.5px,color:#0d2b4d

    subgraph CORE["Core & Utilities  (levisim.core)"]
        direction LR
        UNITS["units & constants<br/>(angular Hz = 2π, CODATA)"]:::core
        PLOT["plotting & colours<br/>(xmgrace style, palettes)"]:::core
        LOG["logger & elk<br/>(loguru, JSONL, Kibana)"]:::core
    end

    subgraph PHYS["Single-Particle Physics  (levisim.physics)"]
        direction LR
        MAT["Material & Particle<br/>(Sphere/Bead, Spheroid,<br/>Ellipsoid, Dumbbell, Mie)"]:::physics
        FIELDS["ForceElement Fields<br/>(Tweezer, FocussingOptics,<br/>PaulTrap, MagneticTrap,<br/>Meissner, Gravity, Feedback)"]:::physics
        TRAP["Trap & Gas & Cavity<br/>(coherent_scattering,<br/>gas_damping, rotation)"]:::physics
        INTER["Pairwise Interactions<br/>(Coulomb, Gravity,<br/>Casimir, OpticalBinding)"]:::physics
        MAT --> TRAP
        FIELDS --> TRAP
    end

    subgraph MULTI["Multiparticle QLT & Quantum States  (levisim.multiphysics)"]
        direction LR
        MTRAP["MultiTrap & Dimension<br/>(7 QLT methods: LAM, Hybrid, TNT,<br/>Numerical & Power-Series Hybridisation,<br/>Analytic Inside & Output)"]:::multi
        STAB["Linear Stability & Shifts<br/>(drift_eigenvalues,<br/>static_cavity_shifts)"]:::multi
        QSTATE["Covariance & Multi-Tone<br/>(Lyapunov, Floquet two_tone,<br/>quadrature_squeezing, output_modes)"]:::multi
        UTILS["Multiphysics Utils<br/>(shelf presets, comparison,<br/>animations)"]:::multi
        MTRAP --- STAB
        MTRAP --- QSTATE
    end

    subgraph SIM["Time-Domain Simulators & Compiled Engines  (levisim.simulation, fortran/)"]
        direction LR
        BASE["StochasticSimulation<br/>(integrators, chunked noise,<br/>records -> Trace)"]:::sim
        SOLV["Solvers<br/>(FreeSpaceSimulation,<br/>CavitySimulation linear/nonlinear,<br/>MultiParticle, RigidBody 6-DOF)"]:::sim
        ACCEL["Compiled Backends<br/>(Numba JIT loops &<br/>Fortran 2008 C-ABI engine)"]:::sim
        BASE --> SOLV
        ACCEL -.-> SOLV
    end

    subgraph ANA["Spectral & Quantum Analysis  (levisim.analysis, levisim.data)"]
        direction LR
        PSD["SpectralDensityEstimate & Theory<br/>(Bartlett/Welch PSDs, co/quad,<br/>Trace & Experiment data)"]:::analysis
        GAUSS["gaussian_states<br/>(PPT, log-negativity, Duan,<br/>Hillery-Zubairy, discord)"]:::analysis
    end

    subgraph FRONT["Interactive Labs, Notebooks & Docs  (levisim.web, notebooks/, docs/)"]
        direction LR
        WEB["levisim-web (5 Three.js 3D Labs)<br/>(Tweezer, Cavity, Paul,<br/>Magnetic, Two-Tone)"]:::front
        NBS["notebooks/<br/>(tutorials, showcase, 20 papers,<br/>cavity, optics, archive)"]:::front
    end

    CORE --> PHYS
    TRAP --> MTRAP
    INTER --> MTRAP
    TRAP --> SOLV
    INTER --> SOLV
    MTRAP --> SOLV
    MTRAP --> PSD
    SOLV --> PSD
    QSTATE --> GAUSS
    MTRAP --> WEB
    SOLV --> WEB
    QSTATE --> WEB
    PSD --> WEB
    GAUSS --> WEB
    PSD --> NBS
    GAUSS --> NBS
    UTILS -.-> NBS
```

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

api
testing
contributing
provenance
```
