# levisim notebooks

Jupyter notebooks that use `levisim`, from short API tutorials and live GitHub-playable animated physics showcases to published paper reproductions and compiled Fortran acceleration demos. They import `levisim` from the repository, so install it first (`pip install -e ".[notebooks]"` from the repository root) and run them from their own folder. Any scratch files they write go to an `output/` folder next to them, which git ignores.

| Folder | What is in it | Outputs in git |
| --- | --- | --- |
| [`tutorials/`](tutorials/) | Six short, task-focused walk-throughs of the `levisim` API, each a few minutes to read and run. Rendered in the docs [notebook gallery](../docs/notebooks.md). | kept (light) |
| [`showcase/`](showcase/) | Eight fundamental-physics showcases, including **two live GitHub-playable animated GIF notebooks** (cavity hybridisation & impulse/cross-correlation force compass). Rendered in the docs gallery. | kept (light + inline GIFs) |
| [`papers/`](papers/) | Twenty-three published experiments and proposals recomputed with `levisim`, grouped by topic (`cavity/`, `optics/`, `rotation/`, `binding/`, `paul/`, `magnetic/`, `gravity/`) and named `<year>_<first_author>_<title>_<journal>.ipynb`. Rendered in the docs gallery and linked directly from the 3D Web Labs Papers drawer/window. | kept (light) |
| [`cavity/`](cavity/) | Two focused theory companions behind the multi-particle cavity closed form: `series/hybridisation_number_theory.ipynb` (OEIS/derangement counting) and `phases/zoo_of_phase_dependent_functions.ipynb` (outputs stripped). | light / stripped |
| [`optics/`](optics/) | Streamlined single-particle Richards–Wolf focal-field companion (`focussing_optics_plots.ipynb`), with radially and azimuthally polarised light. | kept (light) |
| [`../fortran/`](../fortran/) | Three compiled Fortran engine notebooks: `benchmark.ipynb` (Fortran vs. NumPy/Numba), `high_throughput_phase_maps_and_ensembles.ipynb` (10,000-point stability map + $8\times 10^6$-step Monte Carlo ensemble), and `native_lfortran_demo.ipynb` (pure Fortran 2008 cells). | kept (light) |

*(Older thesis-era exploratory drafts formerly under `notebooks/archive/` and redundant static scratchpads under `notebooks/cavity/` were retired for `1.0.0` and remain accessible in git history.)*

## Conventions

- **Title cell.** Every notebook starts with a markdown cell stating what it shows, its paper DOIs (where applicable), and roughly how long it takes to run.
- **Paper notebook filenames.** Literature reproductions use `<year>_<first_author>_<title>_<journal>.ipynb` (lowercase ASCII `snake_case`), so alphabetical order within each topic folder is chronological.
- **Outputs & size cap.** Curated gallery notebooks set `"keep_output": true` in top-level metadata so `nbstripout` preserves visual outputs while stripping all `execution_count` values to `null`. The largest notebook has 2.5 MB, most have less than 1 MB (CI refuses more than 6 MB), with zero `SyntaxWarning` escape sequences and zero local home paths.
- **Live GitHub-playable animations.** GitHub's static `.ipynb` viewer strips JavaScript widgets (`to_jshtml()`), so animated showcase cells render compact palette-optimized GIFs via `matplotlib.animation.PillowWriter` (0.3–1 MB each) and display them with `IPython.display.Image(data=gif_bytes, format='gif')` — animating natively on GitHub, in JupyterLab, and in Sphinx `myst-nb` with zero `ffmpeg` dependency.
- **Reproducible.** Random numbers are seeded; no absolute paths.
- **The stored outputs are those of the present code.** CI executes the notebooks and compares every printed line with the stored one ([`check_outputs.py`](check_outputs.py)). If a change of the library changes a result, run `python notebooks/check_outputs.py --store <notebook>` and read the text around the numbers, which may quote the old ones. Cells whose output depends on the machine carry the tag `varies` and are not compared, so they `assert` what they claim. Orbits that amplify round-off (chaos, a tumbling particle in noise) end differently on another processor: their cells carry a tolerance such as `rtol=0.15`, and the text quotes only what does not depend on it.
- **Figures** use `levisim`'s style, `set_plt_rcParams_to_xmgrace_style()` from `levisim.core.plotting`. Frequencies are angular in `levisim` (`kHz` is $2\pi \times 10^3$ rad/s), so divide by `kHz` to plot ordinary kHz.

## Checks in CI

[`smoke_list.txt`](smoke_list.txt) lists the **39** Python notebooks that [`.github/workflows/notebooks.yml`](../.github/workflows/notebooks.yml) executes end to end and compares with their stored outputs, across **3 parallel matrix shards** (`tutorials-showcase`, `papers-cavity-binding-gravity-optics`, `papers-rotation-paul-magnetic`). A fast hygiene/lint gate runs first, and a separate **`fortran-notebooks`** job compiles `liblevisim_fortran`, runs `make -C fortran test`, and does the same with the three Fortran notebooks.

## Every notebook

Run times were measured on a four-core Linux machine with `numba`; ✓ marks notebooks that CI executes and compares with their stored outputs.

**[`tutorials/`](tutorials/)** (6 notebooks, outputs kept)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`01_quickstart_cavity_spectra`](tutorials/01_quickstart_cavity_spectra.ipynb) | two particles in one cavity from physical parameters: spectra, normal modes, optical spring, and the steady-state check | ~5 s | ✓ |
| [`02_seven_methods_agree`](tutorials/02_seven_methods_agree.ipynb) | the seven quantum-linear-theory routes on three systems: agreement, cost, which to use | ~3 s | ✓ |
| [`03_stochastic_free_space`](tutorials/03_stochastic_free_space.ipynb) | seeded Langevin simulation of a bead in a free-space tweezer against `SpectralDensityTheory` (Gosling *et al.* 2024) | ~5 s | ✓ |
| [`04_two_tone_entanglement`](tutorials/04_two_tone_entanglement.ipynb) | $x$–$y$ entanglement of one particle under a two-tone drive (Deplano *et al.* 2025 parameters) | ~10 s | ✓ |
| [`05_derangements_and_hybridisation`](tutorials/05_derangements_and_hybridisation.ipynb) | hybridisation functions, the derangement power series and its cost, the rank-2 structure | ~5 s | ✓ |
| [`06_parameter_sweeps`](tutorials/06_parameter_sweeps.ipynb) | detuning and tweezer-phase sweeps, with the stability check | ~5 s | ✓ |

**[`showcase/`](showcase/)** (8 notebooks, outputs kept)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`animated_cavity_spectra_and_hybridisation`](showcase/animated_cavity_spectra_and_hybridisation.ipynb) | **live animated GIFs:** detuning sweep (bright/dark modes & complex eigenvalues) and tweezer-phase non-reciprocal instability | ~25 s | ✓ |
| [`animated_kick_and_cross_correlation`](showcase/animated_kick_and_cross_correlation.ipynb) | **live animated GIFs:** 2D `Kick` impulse ring-down and $360^\circ$ directional force compass ($C_{xy}$ cross-spectrum) | ~30 s | ✓ |
| [`many_particles_one_cavity`](showcase/many_particles_one_cavity.ipynb) | a 100-particle comb in one cavity mode: superradiant and subradiant modes, cross-checked by independent routes | ~105 s | ✓ |
| [`quantum_gravity_horizon`](showcase/quantum_gravity_horizon.ipynb) | gravity vs. Casimir/optical-binding/Coulomb/magnetic-dipole forces, decoherence of optical and Meissner levitation, and the 2D $(R, d)$ gravitational entanglement window | ~6 s | ✓ |
| [`nonreciprocal_exceptional_points_and_chaos`](showcase/nonreciprocal_exceptional_points_and_chaos.ipynb) | non-reciprocal cavity coupling, exceptional points and $2\pi$ mode swapping, Hopf bifurcation, limit cycles and windows of optomechanical chaos (needs `numba`) | ~30 s | ✓ |
| [`beating_the_standard_quantum_limit`](showcase/beating_the_standard_quantum_limit.ipynb) | Heisenberg trade-off & SQL, ponderomotive squeezing, variational readout, loss/phase-noise fragility, and sub-SQL recoil `Kick` sensing | ~7 s | ✓ |
| [`quantum_to_classical_boundary`](showcase/quantum_to_classical_boundary.ipynb) | decoherence waterfall ($30\text{ nm}$–$2\,\mu\text{m}$), Mie scattering beyond the dipole limit, CSL bounds, and vanishing entanglement | ~6 s | ✓ |
| [`nanoscale_gyroscopes_and_rotation`](showcase/nanoscale_gyroscopes_and_rotation.ipynb) | shape anisotropy, hysteretic libration-to-spinning transition, precession & nutation of a spinning dumbbell, and non-equilibrium recoil-torque thermodynamics | ~25 s | ✓ |

**[`papers/`](papers/)** (23 notebooks, outputs kept; full comparison tables in [`papers/README.md`](papers/README.md))

| Topic / Notebook | Paper | Runtime | CI |
| --- | --- | --- | --- |
| **Cavity optomechanics** | | | |
| [`cavity/2020_delic_ground_state_cooling_science`](papers/cavity/2020_delic_ground_state_cooling_science.ipynb) | Delić *et al.*, Science 367, 892 (2020): ground-state cooling by coherent scattering | ~2 s | ✓ |
| [`cavity/2023_piotrowski_two_mode_ground_state_cooling_nat_phys`](papers/cavity/2023_piotrowski_two_mode_ground_state_cooling_nat_phys.ipynb) | Piotrowski *et al.*, Nat. Phys. 19, 1009 (2023): two modes in the ground state | ~5 s | ✓ |
| [`cavity/2023_pontin_six_dof_cavity_cooling_nat_phys`](papers/cavity/2023_pontin_six_dof_cavity_cooling_nat_phys.ipynb) | Pontin *et al.*, Nat. Phys. 19, 1003 (2023): simultaneous cavity cooling of all six DOFs | ~40 s | ✓ |
| [`cavity/2024_vijayan_cavity_mediated_long_range_interactions_nat_phys`](papers/cavity/2024_vijayan_cavity_mediated_long_range_interactions_nat_phys.ipynb) | Vijayan *et al.*, Nat. Phys. 20, 859 (2024): cavity-mediated coupling of two particles | ~5 s | ✓ |
| [`cavity/2025_pontin_strong_coupling_dark_modes_prl`](papers/cavity/2025_pontin_strong_coupling_dark_modes_prl.ipynb) | Pontin *et al.*, PRL 135, 073602 (2025): strong coupling and dark modes of a pair | ~2 min | ✓ |
| [`cavity/2026_iacoponi_nanoparticle_arrays_cavity_prr`](papers/cavity/2026_iacoponi_nanoparticle_arrays_cavity_prr.ipynb) | Iacoponi *et al.*, Phys. Rev. Research 8, 033286 (2026): mechanical mode combs & closed-form Eq. (17) | ~5 s | ✓ |
| [`cavity/2026_pontin_optical_squeezing_ground_state_pra`](papers/cavity/2026_pontin_optical_squeezing_ground_state_pra.ipynb) | Pontin *et al.*, Phys. Rev. A 114, 053704 (2026): sub-shot-noise light from two ground-state modes | ~1 s | ✓ |
| [`cavity/2026_deplano_stationary_entanglement_optical_field_science`](papers/cavity/2026_deplano_stationary_entanglement_optical_field_science.ipynb) | Deplano *et al.*, Science 394, 113 (2026): stationary entanglement of motion with an optical field | ~8 s | ✓ |
| **Optics & dark focus** | | | |
| [`optics/2023_almeida_dark_focus_trapping_prl`](papers/optics/2023_almeida_dark_focus_trapping_prl.ipynb) | Almeida *et al.*, PRL 131, 163601 (2023): a sphere as large as the waist in an optical bottle beam | ~20 s | ✓ |
| [`optics/2026_dinter_bottle_beam_state_expansion_arxiv`](papers/optics/2026_dinter_bottle_beam_state_expansion_arxiv.ipynb) | Dinter *et al.*, arXiv:2612.35223 (2026): state expansion in the dark focus of a bottle beam, reproduced and audited | ~35 s | ✓ |
| **Rotation and libration** | | | |
| [`rotation/2016_hoang_torsional_optomechanics_prl`](papers/rotation/2016_hoang_torsional_optomechanics_prl.ipynb) | Hoang *et al.*, PRL 117, 123604 (2016): torsional vibration of a levitated ellipsoid | ~35 s | ✓ |
| [`rotation/2018_reimann_ghz_rotation_prl`](papers/rotation/2018_reimann_ghz_rotation_prl.ipynb) | Reimann *et al.*, PRL 121, 033602 (2018): GHz rotation in circularly polarised light | ~4 s | ✓ |
| [`rotation/2020_ahn_ultrasensitive_torque_detection_nat_nanotechnol`](papers/rotation/2020_ahn_ultrasensitive_torque_detection_nat_nanotechnol.ipynb) | Ahn *et al.*, Nat. Nanotechnol. 15, 89 (2020): ultrasensitive torque detection | ~65 s | ✓ |
| [`rotation/2021_van_der_laan_sub_kelvin_libration_cooling_prl`](papers/rotation/2021_van_der_laan_sub_kelvin_libration_cooling_prl.ipynb) | van der Laan *et al.*, PRL 127, 123605 (2021): sub-Kelvin feedback cooling of a librator | ~155 s | ✓ |
| [`rotation/2023_kamba_six_dof_near_sphere_librations_nat_commun`](papers/rotation/2023_kamba_six_dof_near_sphere_librations_nat_commun.ipynb) | Kamba *et al.*, Nat. Commun. 14, 7943 (2023): 6-DOF feedback control of a near-sphere | ~115 s | ✓ |
| **Optical binding** | | | |
| [`binding/2022_rieser_tunable_optical_binding_science`](papers/binding/2022_rieser_tunable_optical_binding_science.ipynb) | Rieser *et al.*, Science 377, 987 (2022): tunable light-induced dipole-dipole interaction | ~15 s | ✓ |
| [`binding/2024_reisenbauer_nonreciprocal_optical_binding_nat_phys`](papers/binding/2024_reisenbauer_nonreciprocal_optical_binding_nat_phys.ipynb) | Reisenbauer *et al.*, Nat. Phys. 20, 1629 (2024): non-Hermitian non-reciprocal optical binding | ~10 s | ✓ |
| **Paul and hybrid traps** | | | |
| [`paul/2020_conangla_hybrid_paul_optical_trap_nano_lett`](papers/paul/2020_conangla_hybrid_paul_optical_trap_nano_lett.ipynb) | Conangla *et al.*, Nano Lett. 20, 6018 (2020): hybrid Paul-optical trap | ~20 s | ✓ |
| [`paul/2023_penny_sympathetic_cooling_prr`](papers/paul/2023_penny_sympathetic_cooling_prr.ipynb) | Penny *et al.*, Phys. Rev. Research 5, 013070 (2023): sympathetic cooling of two Coulomb-coupled particles | ~35 s | ✓ |
| [`paul/2024_dania_ultrahigh_q_paul_trap_prl`](papers/paul/2024_dania_ultrahigh_q_paul_trap_prl.ipynb) | Dania *et al.*, PRL 132, 133602 (2024): ultrahigh quality factor in a linear Paul trap | ~20 s | ✓ |
| **Magnetic and superconducting traps** | | | |
| [`magnetic/2018_slezak_magneto_gravitational_trap_njp`](papers/magnetic/2018_slezak_magneto_gravitational_trap_njp.ipynb) | Slezak *et al.*, New J. Phys. 20, 063028 (2018): diamagnetic silica microsphere in a magneto-gravitational trap | ~25 s | ✓ |
| [`magnetic/2020_vinante_meissner_levitated_micromagnet_prapplied`](papers/magnetic/2020_vinante_meissner_levitated_micromagnet_prapplied.ipynb) | Vinante *et al.*, Phys. Rev. Applied 13, 064027 (2020): Meissner-levitated ferromagnetic microparticle | ~40 s | ✓ |
| **Quantum gravity** | | | |
| [`gravity/2020_krisnanda_gravity_mediated_entanglement_npj_quantum_inf`](papers/gravity/2020_krisnanda_gravity_mediated_entanglement_npj_quantum_inf.ipynb) | Krisnanda *et al.*, npj Quantum Inf. 6, 12 (2020): gravity-mediated entanglement of two masses | ~35 s | ✓ |

**Theory, optics & Fortran companions** (6 notebooks)

| Notebook | What it shows | Runtime | CI |
| --- | --- | --- | --- |
| [`cavity/series/hybridisation_number_theory`](cavity/series/hybridisation_number_theory.ipynb) | counting derangement power-series terms against closed forms & OEIS sequences | ~10 s | ✓ |
| [`cavity/phases/zoo_of_phase_dependent_functions`](cavity/phases/zoo_of_phase_dependent_functions.ipynb) | compendium of scalar phase-dependent functions behind the closed form, all definitions checked against the determinant (outputs stripped) | ~2 min | |
| [`optics/focussing_optics_plots`](optics/focussing_optics_plots.ipynb) | streamlined Richards–Wolf focal diffraction integrals, ellipticity vs. NA, 2D intensity maps, and gradient forces; radially and azimuthally polarised light, with a simulated trap | ~10 s | ✓ |
| [`../fortran/benchmark`](../fortran/benchmark.ipynb) | `liblevisim_fortran` vs. NumPy (and optional Numba) across stochastic RK4/Heun and cavity QLT | ~30 s | ✓ (`fortran`) |
| [`../fortran/high_throughput_phase_maps_and_ensembles`](../fortran/high_throughput_phase_maps_and_ensembles.ipynb) | 10,000-point 2D cavity stability phase diagram + 200-trajectory ($8\times 10^6$-step) Monte Carlo ensemble | ~5 s | ✓ (`fortran`) |
| [`../fortran/native_lfortran_demo`](../fortran/native_lfortran_demo.ipynb) | native Fortran 2008 (`LFortran` / `gfortran`) notebook with GitHub/Sphinx Fortran syntax highlighting | ~1 s | ✓ (`fortran`) |
