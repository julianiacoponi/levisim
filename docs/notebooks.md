# Notebooks & paper reproductions

Worked examples, published paper reproductions, and research notebooks live in
[`notebooks/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks) in the repository.
The three gallery folders (`tutorials/`, `showcase/`, and `papers/`) are rendered directly on
this site with their committed visual outputs (the documentation build never executes them), and
the paper reproductions mirror the exact topic subfolders in `notebooks/papers/`.

## Repository folder structure

Every folder under `notebooks/` is a single word with no underscores or hyphens:

| Folder | Contents | On this site |
|---|---|---|
| [`notebooks/tutorials/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/tutorials) | Six short, task-focused walk-throughs of the `levisim` API | [Tutorials](_notebooks/tutorials.md) |
| [`notebooks/showcase/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/showcase) | A 100-particle cavity mode-comb tour cross-checked across routes | [Showcase](_notebooks/showcase.md) |
| [`notebooks/papers/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/papers) | 20 published experiments grouped into six single-word topic folders (`cavity/`, `rotation/`, `binding/`, `paul/`, `magnetic/`, `gravity/`), plus shared helpers (`paper_tools.py`) and digitised figure data (`data/`) | [Paper reproductions](_notebooks/papers.md) |
| [`notebooks/cavity/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/cavity) | Cavity-theory research notebooks in four single-word subfolders: `comb/`, `hybridisation/`, `phases/`, and `series/` | Repository (with saved plots) |
| [`notebooks/optics/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/optics) | Single-particle studies: Richards–Wolf focal fields (`focussing_optics_plots`) and trace spectral analysis (`simulation_analysis`) | Repository (with saved plots) |
| [`notebooks/archive/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/archive) | Earlier thesis notebooks updated to current `levisim`: `animations/`, `comb/`, and `hybridisation/` | Repository (with saved plots) |

See [`notebooks/README.md`](https://github.com/julianiacoponi/levisim/blob/main/notebooks/README.md)
for the complete index with measured runtimes and CI smoke-test status, and
[`notebooks/papers/README.md`](https://github.com/julianiacoponi/levisim/blob/main/notebooks/papers/README.md)
for the agreement and discrepancy table of every paper reproduction.

## Gallery

```{toctree}
:maxdepth: 2

_notebooks/tutorials
_notebooks/showcase
_notebooks/papers
```
