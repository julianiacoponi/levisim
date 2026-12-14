# Notebooks & paper reproductions

Worked examples, published paper reproductions, and research notebooks live in
[`notebooks/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks) (plus the Fortran
benchmark notebook in [`fortran/benchmark.ipynb`](https://github.com/julianiacoponi/levisim/blob/main/fortran/benchmark.ipynb)).
The three gallery folders (`tutorials/`, `showcase/`, and `papers/`) are rendered directly on this
site with their committed outputs (the docs build never executes notebooks).

## Repository folder structure

| Folder | Contents | On this site |
|---|---|---|
| [`notebooks/tutorials/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/tutorials) | Six short, task-focused walk-throughs of the `levisim` API | [Tutorials](_notebooks/tutorials.md) |
| [`notebooks/showcase/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/showcase) | Six feature showcases (100-particle cavity combs, optical binding, Paul/magnetic traps, quantum gravity, non-spherical rotation) | [Showcase](_notebooks/showcase.md) |
| [`notebooks/papers/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/papers) | 20 published experiments in six topic folders (`cavity/`, `rotation/`, `binding/`, `paul/`, `magnetic/`, `gravity/`), plus `paper_tools.py` and digitised `data/` | [Paper reproductions](_notebooks/papers.md) |
| [`notebooks/cavity/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/cavity) | Cavity-theory research notebooks (`comb/`, `hybridisation/`, `phases/`, `series/`) | Repository |
| [`notebooks/optics/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/optics) | Richards–Wolf focal fields (`focussing_optics_plots`) and trace spectral analysis | Repository |
| [`fortran/benchmark.ipynb`](https://github.com/julianiacoponi/levisim/blob/main/fortran/benchmark.ipynb) | Hybrid Python + Fortran 2008 (`levisim_fortran`) speed and accuracy benchmarks | Repository |

See [`notebooks/README.md`](https://github.com/julianiacoponi/levisim/blob/main/notebooks/README.md)
for the complete index and
[`notebooks/papers/README.md`](https://github.com/julianiacoponi/levisim/blob/main/notebooks/papers/README.md)
for the paper-by-paper agreement table.

## Gallery

```{toctree}
:maxdepth: 2

_notebooks/tutorials
_notebooks/showcase
_notebooks/papers
```
