# Disclaimer regarding use of LLMs

_"While in early 2025 I dabbled with using ChatGPT and DeepSeek to give me starting points for certain more generic parts of this code (help with wrappers etc.) the only thing that remains of legitimate value that I gained from using those tools is the first attempt at the `docker-compose.yaml`, which I otherwise would have likely laboured a bit harder to do. Otherwise this code was proudly written without any LLM generated code :-)_"

The above is what I had written before my access to Opus and then Fable in late October 2026.
I think it's fair to say that at some point in 2026 (probably not until mid-late summer), these models became super-intelligent at coding and maths, and therefore most theoretical science (at least: they removed the main bottleneck of actually producing accurate work).

**In short: everything added to this repository since late October 2026 was written with heavy use of Claude (Anthropic) and Gemini (Google DeepMind), at my request and under my review.** Commit messages from then on don't name the model or the session one by one; this file is the record of it instead.

Below is a record of which parts of the repository Claude has since written at my request, and what those sessions found; each describes the repository as it was at the time.

(For extra clarity, the last commit I made without Claude's help is https://github.com/julianiacoponi/levisim/commit/247fb55ee1f19ddab5675de858cb6490cbf2a249).

## October 2026 update

That remains true of every commit on `main`. In one session I pointed Claude at this repository, the untracked `notebooks/` folder and the `fortran/` folder, and asked it to propose fixes as pull requests. It opened a stack of them, and **this update and the two sections that then sat above it in the README** (the code pathways of the noise vectors, now on the documentation's *Calculation methods* page, and the planned `multitrap` mixins refactor) **are themselves part of that work** - so the claim above no longer covers the whole repository if any of those branches are merged. Each pull request description carries the same note.

For the record, the things it found that I had not:

- `pyproject.toml` shipped no subpackages, so `pip install levisim` produced a package that raised `ModuleNotFoundError: No module named 'levisim.core'` on import. Working from the repo root hid it completely.
- `import levisim` could not succeed on a fresh clone at all: `shelf.py` built 17 `MultiTrap` instances at import time, several of which read power-series pickles from the untracked `notebooks/`.
- Three latent `NameError`s - `Megasamples` for `megasamples`, a missing `colours_50` import, and a bare `k` where `self.k` was meant - each making its enclosing function raise on any call. None was reachable from anywhere in the repo, which is why they had survived.
- `core/logger.py` added only an Elasticsearch sink and then logged at import, so with no ELK stack running every `import levisim` printed a traceback and **no `logger` call has ever reached the console**. That is why there were 83 `print()` calls in here (the November 2026 log-level pass routed all but the 22 that are documented output through the logger).
- Nine `cmplx()` calls in the Fortran had no `kind` argument, so every complex susceptibility $`\chi`$ was computed in **single precision** and widened back to double - a median relative error of 2e-7 in the reference data.
- Three of the four build lines in the old `fortran/README.txt` did not compile, because the `num_traps` rename only reached three of the files.
- `physics/kick.py` defined `info` twice, so `Kick.info` returned the string instead of printing it.
- The comparison helpers default to `difficulty_level='very hard'`, a relative-difference threshold of 1e-12 that double-precision linear algebra cannot reach. This is why the test notebooks reported hundreds of failing method pairs that were not real disagreements - though the analytic-vs-rest disagreement on the **spectra** (mean 28-147%) is real, and is the thing the "BROKEN!" heading in `test_all_systems.ipynb` was correctly pointing at.

It also could not fix, and I should: the `kappa_nano (Hz) 1.216e-86` that `NParticle.f90` prints, and the two `NOT SURE: CHECK!!!` susceptibilities in `3DEQRom.f90`.

In a later session I asked it for a study of whether a two-tone drive can entangle the transverse motions. The four modules listed under *Steady-state entanglement of the transverse motions* in the README, their tests (`tests/test_gaussian_states.py`, `tests/test_two_tone.py`) and `docs/two_tone_entanglement/` are its work too, and the pull request that adds them says so.

A third session followed that up, on the tones' polarisation, mech-mech coupling, the node position and a second particle. Its work includes:
- `levisim.physics.focal_expansion` and `levisim.multiphysics.two_tone_traps`.
- The per-tone couplings, `QuadraticPotential` terms and stored monodromy in `multitone`.
- Their tests (`tests/test_focal_expansion.py`, `tests/test_two_tone_traps.py`).
- `docs/two_tone_entanglement/polarisation_and_two_particles.*`.

Its pull request says so too.

A fourth session, in November 2026, polished the repository as a whole. Its work includes:
- The general sections at the top of the README (overview, installation, quickstart, layout, tests, docs), the move of the calculation-method pathways from here into the documentation, the Sphinx documentation site under `docs/`, and the GitHub Actions workflows under `.github/`.
- The resolution of the remaining `TODO` comments, either by implementing them or by answering them in place.
- The generalisation of the analytic methods (6) and (7) to include the intra-particle couplings $`g_{jk}`$.
- The section of the README on stochastic simulations of a bead in a free-space tweezer, and its documentation page.

Each of its pull requests says so too.

A fifth session, also in November 2026, followed up the owner's review of the fourth. Its work includes:
- This file. Every passage about LLM use moved here from the README, which kept a one-line link, and the README lost the notes that no longer applied (the two `levisim` directories, the GitHub Pages and editable-install caveats).
- Logging: the always-on JSON-lines log file and the WARNING-level console sink in `levisim/core/logger.py`, the `levisim-logs` command (`levisim/core/elk.py`) that installs and runs Elasticsearch and Kibana without Docker, the rewritten `docker-compose.yaml` fallback, `docs/guide/logging.md`, and their tests (`tests/test_logger.py`, `tests/test_elk.py`).
- A pass over the log messages across the package, setting each to the level convention in `docs/guide/logging.md`.
- The flowchart of the seven calculation methods, and the edge-to-edge versions of the README's figures.
- The notebooks: tracked in git, updated to the current API or deleted where obsolete, with new demo, showcase and paper-reproduction notebooks, a CI smoke run and a gallery on the documentation site.
- An assessment of whether to publish `levisim` on PyPI, and the packaging work that follows from it.

Each of its pull requests says which of these it contains.

## November 2026 update (interactive Three.js web labs)

The interactive Three.js optical-bench web interfaces (`levisim/web/`), their documentation page
(`docs/interactive_labs.md`), and their cross-verification test suites (`tests/test_web_*.py`) were
written with Gemini (Antigravity) at the owner's request. Each pull request states which lab it adds.

## December 2026 update (Fortran 2008 revamp and web lab expansion)

The following additions were written with Gemini (Antigravity) at the owner's request:
- **Modern Fortran 2008 engine revamp** (`fortran/src/`, `fortran/Makefile`, `fortran/python/levisim_fortran.py`, `fortran/benchmark.ipynb`, `fortran/tests/test_fortran_core.f90`, and `tests/test_fortran_bindings.py`), replacing the legacy fixed-structure scripts with modular double-precision Fortran 2008 cavity and free-space solvers, a C-ABI shared library, Python `ctypes` bindings, and a benchmark notebook while preserving the original reference `.dat` data under `fortran/reference_data/`.
- **Interactive web lab general upgrades**: mobile-responsive auto-collapsing controls, Light/Dark lab lighting toggle (and brightened darkroom mode), 3D illuminated instability caution sign, clickable paper-style bench schematic stickers with 2D pop-out modals, Arial font for `levisim xmgrace` plots, and a live rolling 2D spectrogram heatmap.
- **Free-space & cavity web lab upgrades (and matching Python parity)**: live stochastic $x(t), y(t)$ time traces, a "Record Time Trace" & dynamic Bartlett/Welch periodogram workbench with matching `overlap` support in `levisim.analysis.SpectralDensityEstimate`, Shot-Noise Units clarity, 1D/2D/3D per-particle cavity axes, per-tweezer phase ($\phi_n$) and polarisation ($\theta_n$) controls, dynamic x/y plot scaling, and the PRR 5 cross-spectrum y-axis fix.
- **Three new photorealistic Three.js web labs and Python API endpoints**:
  - Quadrupole Paul Trap (`levisim/web/static/paul_trap/`, `/api/paul/spectra`, `tests/test_web_paul.py`) backed by `levisim.physics.fields.electric.PaulTrap`.
  - Diamagnetic Magnetic Trap (`levisim/web/static/magnetic_trap/`, `/api/magnetic/spectra`, `tests/test_web_magnetic.py`) backed by `levisim.physics.fields.magnetic.MagneticTrap`.
  - Two-Tone Entanglement Cavity (`levisim/web/static/two_tone_entanglement/`, `/api/two_tone/state`, `tests/test_web_two_tone.py`) backed by `levisim.multiphysics.two_tone` and `levisim.analysis.gaussian_states`.

## December 2026 update (logo and favicon)

The logo `|levisim█⟩` and the favicon were designed and drawn by Claude (Anthropic) at the owner's
request, from drafts the owner chose between. Its work includes:
- The generator `docs/brand/make_brand_assets.py`, the files it writes (`docs/_static/brand/` and
  their copies in `levisim/web/static/`), and `docs/brand/README.md`.
- The favicon links of the documentation site and of the web lab pages (`docs/_ext/favicons.py`,
  `docs/check_favicons.py`), the logo in the README, the PyPI page, the documentation and the lab
  portal, and `tests/test_brand.py`.

Its pull request says so too.

## December 2026 update (web lab robots, room and papers)

The rounds of changes to the web labs on the `web-labs-update` branch (pull request #132) were
written with Claude (Anthropic) at the owner's request: the levibots robot guides, their hangar,
character select and logo, the lab room (trophy podium, papers tray, whiteboard, status sign), the
Missions panel's medals, the plot window's export and time-trace controls, and the papers list of
`levisim/web/static/shared/references.js` with its research groups and the landing page's papers.

## December 2026 update (notebooks polish, documentation reorganisation, and architecture diagram)

The following updates were written with Gemini 4 Neon (Antigravity) at the owner's request:
- **Notebooks review, single-word folders, saved plots, and smoke list**:
  - Renamed all multi-word/underscore folders under `notebooks/` to single words without underscores or hyphens (`notebooks/cavity/{comb,hybridisation,phases,series}/`, `notebooks/optics/`, `notebooks/archive/comb/`, and `notebooks/papers/{cavity,rotation,binding,paul,magnetic,gravity}/`) and updated all references across docs, scripts, tests, and `notebooks/smoke_list.txt`.
  - Executed and reviewed all 25 research, optics, and archive notebooks so every notebook in `notebooks/` carries compact, colourful saved visual plots (`keep_output: true`) while keeping file sizes lightweight.
  - Audited and updated `notebooks/smoke_list.txt` (adding `showcase/many_particles_one_cavity.ipynb`, 46 of 52 notebooks) and `notebooks/README.md`.
- **Documentation reorganisation and streamlining**:
  - Restructured `docs/index.md` and the Sphinx navigation so user guides (`docs/guide/`) appear prominently, physics & theory pages are grouped into nested sections (`docs/concepts/cavity_optomechanics.md` and `docs/concepts/particles_and_traps.md`), and quality-of-life tools are separated into their own `docs/utilities/` section (`docs/utilities/plotting_and_style.md` and `docs/utilities/logging.md`, moved from `docs/guide/logging.md`).
  - Updated `docs/conf.py` (`build_notebook_gallery`) and `docs/notebooks.md` so the paper-reproduction gallery directly mirrors the six single-word topic folders under `notebooks/papers/`.
- **Architecture flowchart**: added a full-package Mermaid diagram outlining how `core`, `physics`, `multiphysics`, `simulation`/`fortran`, `analysis`, `web`, and `notebooks` fit together, placed at the start of `docs/index.md` and at the end of `README.md`.
