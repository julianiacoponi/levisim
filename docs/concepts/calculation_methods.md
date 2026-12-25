# Calculation methods

`MultiTrap` solves the linearised quantum Langevin equations (see [Conventions](conventions.md)) by
seven independent routes, selected via
{class}`~levisim.multiphysics.enums.quantum_linear_theory_method.QuantumLinearTheoryMethod`:

```python
from levisim import DEFAULT_cavity_kwargs, DEFAULT_gas_kwargs, MultiTrap
from levisim.multiphysics.enums import QuantumLinearTheoryMethod

mtrap = MultiTrap(num_traps=1, Cartesian_axes_per_trap=3, gas_kwargs=DEFAULT_gas_kwargs, cavity_kwargs=DEFAULT_cavity_kwargs)
S_hom = mtrap.homodyne_spectrum(QuantumLinearTheoryMethod.LINEAR_AMPLIFIER_MODEL)
S_pos, S_pos_by_label = mtrap.all_position_power_spectra(QuantumLinearTheoryMethod.TNT_LINEAR_AMPLIFIER_MODEL)
```

Each method exposes a different layer of the physics (drift matrix, mode hybridisation, or
collective optical modes), and cross-checking routes that share no algebra verifies all of them.

## Data flow across the seven routes

Names in `code` font are `MultiTrap` methods and properties; $j$ labels a motion, $n$ its particle,
and $2N + 2$ counts the input noises:

```mermaid
flowchart TD
    IN["Tweezer, Bead, Gas, Cavity"] --> DIMS["MultiTrap: one Dimension per motion j_n<br/>coupling G_j = g_j e^(iφ_n), susceptibility χ_j(ω), damping Γ_j<br/>cavity: κ, Δ, χ_c(ω)"]

    subgraph LAM["Linear amplifier model: (1) (2) (3)"]
        A["drift_matrix A<br/>all 2N+2 operators"] --> T["T_matrix<br/>T(ω) = (−iωI − A)⁻¹"]
        T --> C["c_noise_vector<br/>ĉ = T ĉ_in"]
        T --> TNT["(3) TNT<br/>S_cc† = T N T†<br/>position spectra only"]
        C --> L1["(1) LAM<br/>q̂_j and â, â† sliced from ĉ"]
        C --> L2["(2) Hybrid LAM<br/>q̂_j sliced from ĉ"]
    end

    subgraph HYB["Hybridisation: (4) (5)"]
        R["R_jk(ω)<br/>light traced out"] --> D["derangement_matrix<br/>D = I − R"]
        D --> H4["(4) Numerical<br/>H = D⁻¹"]
        D --> H5["(5) Power series<br/>H = adj D / det D<br/>sums over derangement cycles"]
        X1D["x1D_noise_vector<br/>q̂_j,1D: each motion alone"] --> QH
        H4 --> QH["hybridised_positions<br/>x̂ = H x̂_1D"]
        H5 --> QH
    end

    subgraph ANA["Analytic: (6) (7)"]
        AN["gbar ḡ, M_norm<br/>transduction functions F, F̄"] --> QP["collective modes Q̂_φ, Q̂_φ†<br/>closed form"]
        QP --> A6["(6) inside cavity<br/>â, â† first"]
        QP --> A7["(7) cavity output<br/>â_out, â_out† first<br/>â recovered by reversing input–output"]
        A6 --> QA["q̂_j = i g_j μ_j(ω) Ĉ(φ_n) + √Γ_j Q̃_therm"]
        A7 --> QA
    end

    DIMS --> A
    DIMS --> R
    DIMS --> X1D
    DIMS --> AN

    L2 --> LREB["light_noise_vectors from positions<br/>â = χ_c(ω) [i Σ G_j q̂_j + √κ ã_in]<br/>â† = χ_c*(−ω) [−i Σ G_j* q̂_j + √κ ã_in†]"]
    QH --> LREB

    L1 --> OUT["output_light_noise_vectors<br/>â_out = −√κ â + ã_in"]
    LREB --> OUT
    A6 --> OUT
    A7 --> OUT
    OUT --> HN["homodyne_noise_vector: â_out e^(iθ) + â_out† e^(−iθ)<br/>heterodyne_noise_vector: â_out"]

    L1 --> QPOS["position noise vectors q̂_j"]
    L2 --> QPOS
    QH --> QPOS
    QA --> QPOS

    HN --> S["noise_vector_to_power_spectrum, noise_vectors_to_cross_spectrum<br/>Σ over the 2N+2 inputs, weighted by quantum_factor_per_noise_operator"]
    QPOS --> S
    S --> SO["homodyne_spectrum, heterodyne_spectrum"]
    S --> SQ["position PSDs and CSDs<br/>all_position_power_spectra, position_power_spectrum, position_cross_spectrum"]
    TNT --> SQ
```

## Method summary

| | Method | Core step | Spectra | Best used for |
|---|---|---|---|---|
| (1) | `LINEAR_AMPLIFIER_MODEL` (LAM) | Invert $\mathbf T(\omega) = (-i\omega\mathbf I - \mathbf A)^{-1}$ of size $2N + 2$ at each $\omega$ | all | default reference; supports `brownian_bath=True` |
| (2) | `HYBRID_LINEAR_AMPLIFIER_MODEL` | Positions from $\mathbf T$; optical fields rebuilt via $\chi_\text{c}(\omega), \chi_\text{c}^*(-\omega)$ | all | independent check on the optical pathway; supports `brownian_bath=True` |
| (3) | `TNT_LINEAR_AMPLIFIER_MODEL` | Matrix product $\mathbf T \mathbf N \mathbf T^\dagger$ (Toroš & Monteiro, [PRR **2**, 023228 (2020)](https://doi.org/10.1103/PhysRevResearch.2.023228), App. A) | all position PSDs and cross-spectra only | compact matrix form with every position cross-spectrum in one array, `position_cross_spectra_array`; raises `ValueError` for optical or single-mode spectra |
| (4) | `NUMERICAL_HYBRIDISATION` | Eliminate cavity; invert $\mathbf D(\omega) = \mathbf I - \mathbf R(\omega)$ numerically ($\hat{\mathbf q} = \mathbf D^{-1}\hat{\mathbf q}_\text{1D}$) | all | fastest route to every position PSD (for 2 to 8 particles in a third of the time of LAM; TNT takes a tenth longer than LAM); inspecting pairwise hybridisation $R_{j_n k_m}(\omega)$; matches the Fortran reference engine |
| (5) | `POWER_SERIES_HYBRIDISATION` | As (4), with $\mathbf D^{-1} = \operatorname{adj}\mathbf D / \det\mathbf D$ expanded in derangement cycles | all | order-by-order hybridisation analysis; needs `load_in_power_series=True`, scales factorially in $N$, and is inaccurate where several motions share a resonance (see below) |
| (6) | `ANALYTIC_INSIDE_CAVITY` | Closed-form elimination of the rank-2 cavity via collective modes $\hat Q_\phi, \hat Q_\phi^\dagger$; intracavity field first | all | closed-form analytic insight and fast scaling with $N$ |
| (7) | `ANALYTIC_CAVITY_OUTPUT` | As (6), solving directly for the output field $\hat a_\text{out}, \hat a_\text{out}^\dagger$ first | all | as (6) |

## Inter-method agreement

Across physical-default systems (1×3, 2×1, 2×2) and the toy presets of the shelf (2×2, 3×2, 2×3, with
and without unequal phases, off-node intra-particle couplings $g_{jk}$, and reciprocal or
non-reciprocal inter-particle couplings), all applicable methods agree with LAM to rounding error in
homodyne, heterodyne and position spectra. The median relative difference is about $10^{-15}$; the
largest is

- $2 \times 10^{-14}$ for the physical defaults from 50 to 350 kHz, and
- $3 \times 10^{-13}$ for the presets on the 1402-point `DEFAULT_ω_range` across their resonances
  ($6 \times 10^{-13}$ for the power series).

On a narrower line the rounding error is larger, up to about $\varepsilon\,|\lambda|/|\mathrm{Re}\,\lambda|$ with
$\varepsilon = 2 \times 10^{-16}$ and $\lambda$ the eigenvalue of the line (see [Stability](stability.md)): some
$10^{-11}$ at a quality factor of $10^5$.

Caveats:
- `TNT_LINEAR_AMPLIFIER_MODEL` computes only `all_position_power_spectra` and `position_cross_spectra_array`
  (no input-output theory).
- `POWER_SERIES_HYBRIDISATION` is inaccurate at a resonance that several motions share: the terms of
  $\det\mathbf D$ stay of order 1 and cancel. Four identical particles come out wrong by a factor of 4.6
  at their common resonance, and well separated motions are not affected. `MultiTrap` issues a
  `LevisimWarning` with the number of frequencies at which the relative error exceeds about $10^{-9}$.
- `MultiTrap(brownian_bath=True)` is supported by the LAM family (1)–(3); methods (4)–(7) assume
  the rotating-wave mechanical bath and raise `NotImplementedError`, for spectra and noise vectors.

## Direct couplings between dimensions

Direct mechanical couplings $g_{jk}$ (`MultiTrapBase.mechanical_coupling_matrix`, where entry
$[j, k]$ is the rate at which mode $k$ drives mode $j$ in $\hat H/\hbar \ni -g_{jk}\hat q_j\hat q_k$)
arise from static cavity terms, misaligned trap axes, `MultiTrap(interactions=[...])` (see
[Interactions](interactions.md)), or `toy_params['g_direct']`, and need not be symmetric. All seven
methods handle arbitrary $g_{jk}$, as described below.

**A non-reciprocal coupling needs noise.** For $g_{jk} \neq g_{kj}$ the forces change the commutator
$[\hat p_j, \hat p_k]$, so whatever transmits them (the light, for optical binding) must also bring
along quantum noise: a heating of both motions, at rates [phonons/s] whose product is at least
$(g_{jk} - g_{kj})^2$, e.g. each at $|g_{jk} - g_{kj}|$. Without it the model is not a quantum system:
near the ground state, spectra can fall below the shot noise and covariances can show entanglement
that is not there. `MultiTrap` adds no noise by itself. It checks
that $\mathbf D - i(\mathbf A\mathbf J + \mathbf J\mathbf A^\top)$ has no negative eigenvalue
(drift $\mathbf A$, diffusion $\mathbf D$, symplectic form $\mathbf J$, see
{func}`~levisim.multiphysics.covariance.missing_quantum_noise`) and otherwise issues one
`LevisimWarning` with the heating that is missing. Photon recoil (on by default) supplies it for
`OpticalBinding`; toy systems take it as `toy_params['Γ_heating_dict']`.

- **(1)–(3):** read $\mathbf g$ directly from the drift matrix $\mathbf A$.
- **(4)–(5):** add $g_{j_n k_m}$ to every off-diagonal hybridisation element,

  $$
  R_{j_n k_m}(\omega) = \frac{i\mu_{j_n}}{M_{j_n}}
  \Big[\,i\eta_\text{c}^-\mathrm{Re}(G_{j_n}G_{k_m}^*) + \eta_\text{c}^+\mathrm{Im}(G_{j_n}G_{k_m}^*) + g_{j_n k_m}\Big].
  $$

- **(6)–(7):** invert the direct-coupling block $\mathbf W = (\mathrm{diag}(1/\mu) - i\mathbf g)^{-1}$
  per connected component of $\mathbf g$ (`AnalyticMixin.mechanical_coupling_structure`), then
  eliminate the rank-2 cavity coupling in closed form. For non-symmetric $\mathbf W$, the $\hat a$
  and $\hat a^\dagger$ equations use distinct collective sums:

  $$
  D(0) = \mathbf G^\top\mathbf W\mathbf G^*, \qquad
  \bar D(0) = \mathbf G^{*\top}\mathbf W\mathbf G, \qquad
  M_\text{norm} = 1 + \chi_\text{c}(\omega)D(0) - \chi_\text{c}^*(-\omega)\bar D(0) - \xi_\text{c}P,
  $$

  with the cancellation-free form
  $P = D(0)\bar D(0) - D(2)D(-2) = 2i\,(\mathbf W^\top\mathbf G)^\top\mathbf I(\mathbf W^\top\mathbf G^*)$
  and Woodbury response $\mathbf H = \mathbf W + \mathbf W\boldsymbol\Phi\mathbf W / M_\text{norm}$,
  $\boldsymbol\Phi = i\mathbf C - 4\xi_\text{c}\mathbf I\mathbf W^\top\mathbf I$.

See [Cavity spectra](../guide/cavity_spectra.md) for practical spectrum recipes and
[Performance and Fortran](../guide/performance_and_fortran.md) for the compiled Fortran engine.
