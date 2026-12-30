# Design philosophy

levisim is for **play, learning and research**, in that order of arrival: a newcomer should be able to move a slider and see a spectrum change, and an expert should be able to trust the same code for a paper. Its design rests on one ground and six principles, none ranked above another. They are what the code is held to: some are fully in place today, and the rest set the direction of the 1.x releases.

```{image} _static/brand/philosophy_light.png
:class: only-light
:alt: The levisim design philosophy drawn as an optical cavity. Physics, meaning invariants and exact cases, is the optical table. Verification is one mirror: independent routes, explicit assumptions, guided by peer-reviewed literature. Engineering is the other: fast core, smart warnings, objects build systems and functions analyse them. The light between the mirrors holds the words Play, learn, research, and Take control at any layer. A screen on the table shows a line with error bars, titled Uncertainty on every result.
```

```{image} _static/brand/philosophy_dark.png
:class: only-dark
:alt: The levisim design philosophy drawn as an optical cavity. Physics, meaning invariants and exact cases, is the optical table. Verification is one mirror: independent routes, explicit assumptions, guided by peer-reviewed literature. Engineering is the other: fast core, smart warnings, objects build systems and functions analyse them. The light between the mirrors holds the words Play, learn, research, and Take control at any layer. A screen on the table shows a line with error bars, titled Uncertainty on every result.
```

**The ground is physics.** The order of trust is: invariants (such as detailed balance, the uncertainty relation and symmetry under relabelling the particles), then the cases that can be solved exactly, then agreement between independent routes, then papers.

| | Principle | In practice |
|---|---|---|
| **Verification** | More than one independent route, where possible | A quantity worth computing is computed twice by methods that share as little as possible: seven quantum-linear-theory methods agree to rounding error (`< 1e-12` on the shelf presets), and analytic spectra are checked against stochastic simulation. |
| | Model assumptions are explicit | Which baths and which approximations a result includes should be readable from the objects that produced it, with a warning when something left out would matter. levisim advises; it never switches a model for you. |
| | Guided by peer-reviewed literature | Papers set the defaults and the notation, and their figures are reproduced in notebooks. They are guides, not the source of truth: a disagreement with a paper is investigated, not tuned away. |
| **Engineering** | A fast core with fast defaults | The default call is the quick one. Compiled Numba and Fortran backends are optional and give the same numbers. |
| | Smart warnings | A warning says what is wrong, why it matters and what to do, and belongs to a class (`LevisimWarning`) that can be silenced or turned into an error. |
| | Objects build systems, functions analyse them | Particles, traps, fields and cavities describe an experiment; spectra, covariances and stability are computed from that description. |

**An uncertainty on every result.** Every value has a ±, which is carried through each calculation. How well the inputs are known is kept apart from what limited data leaves open. A ± is tested like any other result: in repeated simulations it has to hold the true value as often as it claims. This one mostly lies ahead: today, little more than the fits of spectra comes with a ±.

**Take control at any layer.** A calculation can be entered at any depth, from a described apparatus, down through trap frequencies and couplings given directly as numbers, to the drift and noise matrices themselves. **The code reads like the mathematics it implements**, with `ω`, `Γ`, `κ` and `Δ` in the source as on the page.
