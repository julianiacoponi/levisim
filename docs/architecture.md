# Architecture

`levisim` is built in layers: core utilities; single-particle physics (materials, force fields,
traps, gas damping, and cavity); multiparticle quantum linear theory and quantum states;
time-domain simulators and compiled engines; spectral and Gaussian-state analysis; and the
interactive 3D web labs, notebooks, and documentation.

## How the pieces fit together

Each panel is a package (named in brackets) and each box is a group of modules. Solid arrows show
core dependencies; dashed arrows show optional compiled backends and notebook helpers.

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
        LOG["logger & wrappers<br/>(loguru, JSONL, timing)"]:::core
    end

    subgraph PHYS["Single-Particle Physics  (levisim.physics)"]
        direction LR
        MAT["Material & Particle<br/>(Sphere/Bead, Spheroid,<br/>Ellipsoid, Dumbbell, Mie)"]:::physics
        FIELDS["ForceElement Fields<br/>(Tweezer, VectorialTweezer,<br/>DarkFocusTweezer, PaulTrap,<br/>MagneticTrap, Meissner, Gravity)"]:::physics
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
        UTILS["Multiphysics Utils<br/>(shelf presets, animations)"]:::multi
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
        WEB["levisim-labs (6 Three.js 3D Labs)<br/>(Cavity, Tweezer, Two-Tone,<br/>Paul, Magnetic, Dark-Focus)"]:::front
        NBS["notebooks/<br/>(tutorials, showcase, 23 papers,<br/>cavity, optics, fortran)"]:::front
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

## Architecture of `MultiTrap`: base class and mixins

`MultiTrap` lives in `levisim/multiphysics/multitrap/`, assembled as
`class MultiTrap(LinearAmplifierMixin, HybridisationMixin, AnalyticMixin, MultiTrapBase)` so each
QLT method family owns its own module:

| Module | Class | Owns |
|---|---|---|
| `base.py` | `MultiTrapBase` | Construction (physical traps or toy parameters, `dimensions`, `cavity`, `ω_range`, noise prefactors), `.info`, spectrum entry points (`homodyne_spectrum`, `all_position_power_spectra`, `position_cross_spectrum`, …), and cross-mixin dispatch (`light_noise_vectors`, `output_light_noise_vectors`, `hybridised_positions`) |
| `linear_amplifier_mixin.py` | `LinearAmplifierMixin` | Methods (1)–(3): `drift_matrix`, `T_matrix`, `c_noise_vector`, operator slicing from $\hat{\mathbf{c}}$, and TNT array spectra (`quantum_operator_spectral_density_array`) |
| `hybridisation_mixin.py` | `HybridisationMixin` | Methods (4)–(5): `derangement_matrix`, `hybridisation_matrix`, `deranged_determinant`, `deranged_adjugate_matrix_entry`, `x1D_noise_vector`, and power-series loading (numerical and power-series inversion of $\mathbf{D}$) |
| `analytic_mixin.py` | `AnalyticMixin` | Methods (6)–(7): `gbar`, `analytic_kernel`, `D`, `P`, `M_norm`, $\mathbb{F}$ / $\overline{\mathbb{F}}$ transduction functions, and closed-form noise vectors |
| `omega_model.py` | `ΩModel` | Toy-parameter mechanical frequency spacing models |

Dispatch lives on `MultiTrapBase` because optical and mechanical quantities call across mixins:
position-first methods derive intracavity light via `light_noise_vectors_from_positions`, whereas
Analytic Cavity Output reverses the input–output relations from the closed-form output field.
