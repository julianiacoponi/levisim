# levisim notebooks

Jupyter notebooks that use levisim, from short tutorials to paper reproductions and the research notebooks behind the thesis.
They import levisim from the repository, so install it first (`pip install -e ".[notebooks]"` from the
repository root, an editable install with JupyterLab) and run them from their own folder. They follow
`main`; to run them against a release instead, check out its tag (e.g. `git checkout v0.1.0`) first; any files they write go to an `output/` folder next to
them, which git ignores.

| Folder | What is in it | Outputs in git |
| --- | --- | --- |
| [`tutorials/`](tutorials/) | Short, task-focused walk-throughs of the levisim API, each a few minutes to read and run. Rendered in the docs [notebook gallery](../docs/notebooks.md). | kept (light) |
| [`showcase/`](showcase/) | Six notebooks touring fundamental physics across levisim. Rendered in the docs gallery. | kept (light) |
| [`papers/`](papers/) | Published experiments recomputed with levisim, grouped by topic (`cavity_optomechanics/`, `rotation_and_libration/`, `optical_binding/`, `paul_and_hybrid_traps/`, `magnetic_and_superconducting/`, `quantum_gravity/`) and named `<year>_<first_author>_<title>_<journal>.ipynb`. Rendered in the docs gallery. | kept (light) |
| [`cavity_theory/`](cavity_theory/) | Research notebooks on several levitated particles in one cavity: hybridisation and its power series, phase dependence, the mechanical mode comb. The three power-series pickles that `MultiTrap(load_in_power_series=True)` reads ship with the package in `levisim/multiphysics/power_series_data/` (regenerate or extend them with `scripts/generate_power_series_pickles.py`). | stripped |
| [`optics_and_simulation/`](optics_and_simulation/) | Single-particle physics: the focal field of a lens (`focussing_optics_plots`) and spectral analysis of a simulated trace (`simulation_analysis`). | stripped |
| [`archive/`](archive/) | Older research notebooks, kept as a record and updated to run on current levisim: `animations/` (spectral heatmaps and animations), `hybridisation/` (hybridisation functions of four-dimensional systems, a uniform-hybridisation approximation), `mechanical_mode_comb/` (supplementary-information figures). Each opens with a cell saying what changed in the update. | stripped |

## Conventions

- **Title cell.** Every notebook starts with a markdown cell saying what it shows and roughly how
  long it takes to run.
- **Paper notebook filenames.** Literature reproductions use `<year>_<first_author>_<title>_<journal>.ipynb`
  (lowercase ASCII `snake_case`), so alphabetical order within each topic folder is chronological.
- **Outputs.** `nbstripout` (see `.pre-commit-config.yaml`) strips outputs on commit, except in
  notebooks whose top-level metadata has `"keep_output": true`, which the tutorial, showcase and paper
  notebooks set. Kept outputs stay light: figures at dpi ≤ 100, no embedded animations, ideally
  under 1.5 MB per notebook.
- **Animations** are written to `output/` (mp4 with ffmpeg, otherwise gif), never into the
  notebook. Notebooks that animate have a `MAKE_ANIMATIONS = False` flag at the top: `False`
  gives a quick static preview (a few frames, coarser grids), `True` computes every frame and
  writes the files.
- **Reproducible.** Random numbers are seeded; no absolute paths.
- **Figures** use levisim's style, `set_plt_rcParams_to_xmgrace_style()` from
  `levisim.core.plotting`, with curves running to the left and right edges of the axes.
  Frequencies are angular in levisim (`kHz` is 2π × 10³ rad/s), so divide by `kHz` to plot
  ordinary kHz.

## Smoke tests

[`smoke_list.txt`](smoke_list.txt) lists the notebooks that the `notebooks` GitHub workflow
(`.github/workflows/notebooks.yml`) executes on every pull request that touches `notebooks/` or
`levisim/`, each with a time limit: the tutorials, five fast showcase notebooks, all 20 paper reproductions, and every research or
archive notebook that runs in about half a minute or less. Add a notebook there if it runs that fast.

## Every notebook

Runtimes are the execution times measured with the committed (quick) flag settings, rounded up;
importing levisim adds a second or two. ✓ marks the notebooks in the CI smoke run ([`smoke_list.txt`](smoke_list.txt)).

**[`tutorials/`](tutorials/)** (outputs kept)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`01_quickstart_cavity_spectra`](tutorials/01_quickstart_cavity_spectra.ipynb) | two particles in one cavity from physical parameters: spectra, normal modes, optical spring, and the steady-state check | ~5 s | ✓ |
| [`02_seven_methods_agree`](tutorials/02_seven_methods_agree.ipynb) | the seven quantum-linear-theory routes on three systems: agreement, cost, which to use | ~10 s | ✓ |
| [`03_stochastic_free_space`](tutorials/03_stochastic_free_space.ipynb) | seeded Langevin simulation of a bead in a free-space tweezer against the spectral theory | ~20 s | ✓ |
| [`04_two_tone_entanglement`](tutorials/04_two_tone_entanglement.ipynb) | $x$-$y$ entanglement of one particle under a two-tone drive | ~10 s | ✓ |
| [`05_derangements_and_hybridisation`](tutorials/05_derangements_and_hybridisation.ipynb) | hybridisation functions, the derangement power series and its cost, the rank-2 structure | ~5 s | ✓ |
| [`06_parameter_sweeps`](tutorials/06_parameter_sweeps.ipynb) | detuning and tweezer-phase sweeps, with the stability check | ~5 s | ✓ |

**[`showcase/`](showcase/)** (outputs kept)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`many_particles_one_cavity`](showcase/many_particles_one_cavity.ipynb) | a 100-particle comb in one cavity mode: superradiant and subradiant modes, cross-checked by independent routes | ~1.5 min | |
| [`quantum_gravity_horizon`](showcase/quantum_gravity_horizon.ipynb) | gravity vs. Casimir/optical-binding/Coulomb, Meissner levitation decoherence relief, and the 2D $(R, d)$ gravitational entanglement window | ~18 s | ✓ |
| [`nonreciprocal_exceptional_points_and_chaos`](showcase/nonreciprocal_exceptional_points_and_chaos.ipynb) | non-reciprocal cavity coupling, exceptional points and $2\pi$ mode swapping, Hopf bifurcation, and nonlinear optomechanical chaos | ~20 s | ✓ |
| [`beating_the_standard_quantum_limit`](showcase/beating_the_standard_quantum_limit.ipynb) | Heisenberg trade-off & SQL, ponderomotive squeezing, variational readout, loss/phase-noise fragility, and sub-SQL recoil `Kick` sensing | ~16 s | ✓ |
| [`quantum_to_classical_boundary`](showcase/quantum_to_classical_boundary.ipynb) | decoherence waterfall ($30\text{ nm}$–$2\,\mu\text{m}$), Mie scattering beyond the dipole limit, CSL bounds, and vanishing entanglement | ~31 s | ✓ |
| [`nanoscale_gyroscopes_and_rotation`](showcase/nanoscale_gyroscopes_and_rotation.ipynb) | shape anisotropy, Adler libration-to-spinning transition, gyroscopic stabilization & nutation, and non-equilibrium recoil-torque thermodynamics | ~40 s | ✓ |

**[`papers/`](papers/)** (outputs kept; full comparison tables in [`papers/README.md`](papers/README.md))

| Topic / Notebook | Paper | Runtime | CI |
| --- | --- | --- | --- |
| **Cavity optomechanics** | | | |
| [`cavity_optomechanics/2020_delic_ground_state_cooling_science`](papers/cavity_optomechanics/2020_delic_ground_state_cooling_science.ipynb) | Delić et al., Science 367, 892 (2020): ground-state cooling by coherent scattering | ~5 s | ✓ |
| [`cavity_optomechanics/2023_piotrowski_two_mode_ground_state_cooling_nat_phys`](papers/cavity_optomechanics/2023_piotrowski_two_mode_ground_state_cooling_nat_phys.ipynb) | Piotrowski et al., Nat. Phys. 19, 1009 (2023): two modes in the ground state | ~5 s | ✓ |
| [`cavity_optomechanics/2023_pontin_six_dof_cavity_cooling_nat_phys`](papers/cavity_optomechanics/2023_pontin_six_dof_cavity_cooling_nat_phys.ipynb) | Pontin et al., Nat. Phys. 19, 1003 (2023): simultaneous cavity cooling of all six DOFs | ~20 s | ✓ |
| [`cavity_optomechanics/2024_vijayan_cavity_mediated_long_range_interactions_nat_phys`](papers/cavity_optomechanics/2024_vijayan_cavity_mediated_long_range_interactions_nat_phys.ipynb) | Vijayan et al., Nat. Phys. 20, 859 (2024): cavity-mediated coupling of two particles | ~5 s | ✓ |
| [`cavity_optomechanics/2025_pontin_strong_coupling_dark_modes_prl`](papers/cavity_optomechanics/2025_pontin_strong_coupling_dark_modes_prl.ipynb) | Pontin et al., PRL 135, 073602 (2025): strong coupling and dark modes of a pair | ~60 s | ✓ |
| [`cavity_optomechanics/2026_pontin_optical_squeezing_ground_state_pra`](papers/cavity_optomechanics/2026_pontin_optical_squeezing_ground_state_pra.ipynb) | Pontin et al., Phys. Rev. A 114, 053704 (2026): sub-shot-noise light from two ground-state modes | ~5 s | ✓ |
| [`cavity_optomechanics/2026_deplano_stationary_entanglement_optical_field_science`](papers/cavity_optomechanics/2026_deplano_stationary_entanglement_optical_field_science.ipynb) | Deplano et al., Science 394, 113 (2026): stationary entanglement of motion with an optical field | ~10 s | ✓ |
| **Rotation and libration** | | | |
| [`rotation_and_libration/2016_hoang_torsional_optomechanics_prl`](papers/rotation_and_libration/2016_hoang_torsional_optomechanics_prl.ipynb) | Hoang et al., PRL 117, 123604 (2016): torsional vibration of a levitated ellipsoid | ~10 s | ✓ |
| [`rotation_and_libration/2018_reimann_ghz_rotation_prl`](papers/rotation_and_libration/2018_reimann_ghz_rotation_prl.ipynb) | Reimann et al., PRL 121, 033602 (2018): GHz rotation in circularly polarised light | ~5 s | ✓ |
| [`rotation_and_libration/2020_ahn_ultrasensitive_torque_detection_nat_nanotechnol`](papers/rotation_and_libration/2020_ahn_ultrasensitive_torque_detection_nat_nanotechnol.ipynb) | Ahn et al., Nat. Nanotechnol. 15, 89 (2020): ultrasensitive torque detection | ~80 s | ✓ |
| [`rotation_and_libration/2021_van_der_laan_sub_kelvin_libration_cooling_prl`](papers/rotation_and_libration/2021_van_der_laan_sub_kelvin_libration_cooling_prl.ipynb) | van der Laan et al., PRL 127, 123605 (2021): sub-Kelvin feedback cooling of a librator | ~90 s | ✓ |
| [`rotation_and_libration/2023_kamba_six_dof_near_sphere_librations_nat_commun`](papers/rotation_and_libration/2023_kamba_six_dof_near_sphere_librations_nat_commun.ipynb) | Kamba et al., Nat. Commun. 14, 7943 (2023): 6-DOF feedback control of a near-sphere | ~130 s | ✓ |
| **Optical binding** | | | |
| [`optical_binding/2022_rieser_tunable_optical_binding_science`](papers/optical_binding/2022_rieser_tunable_optical_binding_science.ipynb) | Rieser et al., Science 377, 987 (2022): tunable light-induced dipole-dipole interaction | ~10 s | ✓ |
| [`optical_binding/2024_reisenbauer_nonreciprocal_optical_binding_nat_phys`](papers/optical_binding/2024_reisenbauer_nonreciprocal_optical_binding_nat_phys.ipynb) | Reisenbauer et al., Nat. Phys. 20, 1629 (2024): non-Hermitian non-reciprocal optical binding | ~15 s | ✓ |
| **Paul and hybrid traps** | | | |
| [`paul_and_hybrid_traps/2020_conangla_hybrid_paul_optical_trap_nano_lett`](papers/paul_and_hybrid_traps/2020_conangla_hybrid_paul_optical_trap_nano_lett.ipynb) | Conangla et al., Nano Lett. 20, 6018 (2020): hybrid Paul-optical trap | ~15 s | ✓ |
| [`paul_and_hybrid_traps/2023_penny_sympathetic_cooling_prr`](papers/paul_and_hybrid_traps/2023_penny_sympathetic_cooling_prr.ipynb) | Penny et al., PRR 5, 013070 (2023): sympathetic cooling of two Coulomb-coupled particles | ~55 s | ✓ |
| [`paul_and_hybrid_traps/2024_dania_ultrahigh_q_paul_trap_prl`](papers/paul_and_hybrid_traps/2024_dania_ultrahigh_q_paul_trap_prl.ipynb) | Dania et al., PRL 132, 133602 (2024): ultrahigh quality factor in a linear Paul trap | ~5 s | ✓ |
| **Magnetic and superconducting traps** | | | |
| [`magnetic_and_superconducting/2018_slezak_magneto_gravitational_trap_njp`](papers/magnetic_and_superconducting/2018_slezak_magneto_gravitational_trap_njp.ipynb) | Slezak et al., New J. Phys. 20, 063028 (2018): diamagnetic silica microsphere in a magneto-gravitational trap | ~15 s | ✓ |
| [`magnetic_and_superconducting/2020_vinante_meissner_levitated_micromagnet_prapplied`](papers/magnetic_and_superconducting/2020_vinante_meissner_levitated_micromagnet_prapplied.ipynb) | Vinante et al., Phys. Rev. Applied 13, 064027 (2020): Meissner-levitated ferromagnetic microparticle | ~20 s | ✓ |
| **Quantum gravity** | | | |
| [`quantum_gravity/2020_krisnanda_gravity_mediated_entanglement_npj_quantum_inf`](papers/quantum_gravity/2020_krisnanda_gravity_mediated_entanglement_npj_quantum_inf.ipynb) | Krisnanda et al., npj Quantum Inf. 6, 12 (2020): gravity-mediated entanglement of two masses | ~15 s | ✓ |

**[`cavity_theory/`](cavity_theory/)** (outputs stripped)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`hybridisation/animate_hybridisation_solutions`](cavity_theory/hybridisation/animate_hybridisation_solutions.ipynb) | det(**D**), adj(**D**) and the hybridisation solutions of a 2×2 system as arrows in the complex plane | ~20 s | ✓ |
| [`hybridisation/animate_hybridisation_terms_grid`](cavity_theory/hybridisation/animate_hybridisation_terms_grid.ipynb) | every hybridisation function and power-series term of a 2×2 system, one panel each | ~5 s | ✓ |
| [`hybridisation/visualise_eigenvalues_of_hybridisation_matrix`](cavity_theory/hybridisation/visualise_eigenvalues_of_hybridisation_matrix.ipynb) | eigenvalues and eigenvectors of the hybridisation matrix of a 3×2 system against frequency | ~10 s | ✓ |
| [`mechanical_mode_comb/plot_vertical_stack_varying_1_parameter`](cavity_theory/mechanical_mode_comb/plot_vertical_stack_varying_1_parameter.ipynb) | stacked heterodyne spectra of particle arrays, one parameter varied per panel | ~45 s | |
| [`mechanical_mode_comb/2026_iacoponi_nanoparticle_arrays_cavity_prr`](cavity_theory/mechanical_mode_comb/2026_iacoponi_nanoparticle_arrays_cavity_prr.ipynb) | the spectra of the mechanical-mode-comb paper (Iacoponi et al., PRR 8, 033286 (2026); arXiv:2406.00366) | ~10 s | ✓ |
| [`phase_dependence/analytics_vs_numerics`](cavity_theory/phase_dependence/analytics_vs_numerics.ipynb) | all seven QLT methods against each other on the standard systems | ~25 s | ✓ |
| [`phase_dependence/visualise_noise_vectors`](cavity_theory/phase_dependence/visualise_noise_vectors.ipynb) | noise-vector components, numerical against analytic hybridisation | ~1.5 min | |
| [`phase_dependence/visualise_spectra`](cavity_theory/phase_dependence/visualise_spectra.ipynb) | one spectrum by two QLT methods, overlaid, for unequal tweezer phases | ~10 s | ✓ |
| [`phase_dependence/zoo_of_phase_dependent_functions`](cavity_theory/phase_dependence/zoo_of_phase_dependent_functions.ipynb) | the scalar functions behind the PRR 8 closed form, plotted and cross-checked | ~1 min | |
| [`power_series/animate_hybridisation_terms`](cavity_theory/power_series/animate_hybridisation_terms.ipynb) | terms of the deranged determinant as arrows in the complex plane | ~5 s | ✓ |
| [`power_series/animate_spectra_vs_Rjk_power_series`](cavity_theory/power_series/animate_spectra_vs_Rjk_power_series.ipynb) | spectra and truncated power series while following every hybridisation term | ~30 s | ✓ |
| [`power_series/hybridisation_number_theory`](cavity_theory/power_series/hybridisation_number_theory.ipynb) | counting the power-series terms against closed forms (derangements, rencontres numbers) | ~5 s | ✓ |
| [`power_series/visualise_complex_functions`](cavity_theory/power_series/visualise_complex_functions.ipynb) | the susceptibilities that make up the hybridisation functions, in the complex plane | ~5 s | ✓ |
| [`power_series/visualise_spectra_by_evaluation_order`](cavity_theory/power_series/visualise_spectra_by_evaluation_order.ipynb) | spectra from the power series truncated at each order, against LAM | ~15 s | ✓ |

**[`optics_and_simulation/`](optics_and_simulation/)** (outputs stripped)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`focussing_optics_plots`](optics_and_simulation/focussing_optics_plots.ipynb) | the focal field of a lens (`FocussingOptics`): Bessel integrals, field maps, animations | ~1 min | |
| [`simulation_analysis`](optics_and_simulation/simulation_analysis.ipynb) | spectral analysis of a simulated free-space trace (PSDs, cross spectrum, fits) | ~35 s | ✓ |

**[`archive/`](archive/)** (outputs stripped)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`animations/3x2_truncated_heatmap`](archive/animations/3x2_truncated_heatmap.ipynb) | $x_1$ PSD of a 3×2 system against coupling, per truncation order of the power series | ~10 s | ✓ |
| [`animations/homodyne_slice`](archive/animations/homodyne_slice.ipynb) | homodyne spectrum of two beads at θhom = 0 and its minima in dB | ~5 s | ✓ |
| [`animations/spectral_animations`](archive/animations/spectral_animations.ipynb) | `animate_spectra` on a 3×1 system: slices and heatmaps | ~5 s | ✓ |
| [`animations/spectral_heatmap_animations`](archive/animations/spectral_heatmap_animations.ipynb) | spectral heatmaps of a 2×3 system over pairs of parameters | ~5 s | ✓ |
| [`animations/spectral_heatmap_single_frame`](archive/animations/spectral_heatmap_single_frame.ipynb) | heterodyne heatmap against detuning, with a bright-mode fit | ~10 s | ✓ |
| [`hybridisation/2x2_system`](archive/hybridisation/2x2_system.ipynb) | hybridisation functions of a four-dimensional system | ~15 s | ✓ |
| [`hybridisation/uniform_hybridisation_approximation`](archive/hybridisation/uniform_hybridisation_approximation.ipynb) | replacing every hybridisation function by one mean value | ~5 s | ✓ |
| [`mechanical_mode_comb/supp_info_figures`](archive/mechanical_mode_comb/supp_info_figures.ipynb) | supplementary-information heterodyne spectra of the mechanical-mode-comb work | ~1 min | |
| [`mechanical_mode_comb/unequal_couplings_supp_info`](archive/mechanical_mode_comb/unequal_couplings_supp_info.ipynb) | heterodyne spectra with unequal couplings | ~1.5 min | |
