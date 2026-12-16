# Notebooks & paper reproductions

Worked examples, published paper reproductions, and research notebooks live in
[`notebooks/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks) (plus the Fortran
engine notebooks in [`fortran/`](https://github.com/julianiacoponi/levisim/tree/main/fortran)).
The three gallery folders (`tutorials/`, `showcase/`, and `papers/`) are rendered directly on this
site with their committed outputs (the docs build never executes notebooks).

## Repository folder structure

| Folder | Contents | On this site |
|---|---|---|
| [`notebooks/tutorials/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/tutorials) | Short, task-focused walk-throughs of the `levisim` API | [Tutorials](_notebooks/tutorials.md) |
| [`notebooks/showcase/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/showcase) | Feature showcases (animated cavity spectra and force compass, 100 particles in one cavity, beating the standard quantum limit, non-reciprocal exceptional points, the quantum-gravity horizon, the quantum-to-classical boundary, nanoscale gyroscopes) | [Showcase](_notebooks/showcase.md) |
| [`notebooks/papers/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/papers) | Published experiments recomputed with `levisim`, in seven topic folders (`cavity/`, `optics/`, `rotation/`, `binding/`, `paul/`, `magnetic/`, `gravity/`), plus `paper_tools.py` and digitised `data/` | [Paper reproductions](_notebooks/papers.md) |
| [`notebooks/cavity/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/cavity) | Theory companions to the multi-particle cavity closed form (`series/`, `phases/`) | Repository |
| [`notebooks/optics/`](https://github.com/julianiacoponi/levisim/tree/main/notebooks/optics) | Richards–Wolf focal fields (`focussing_optics_plots`) | Repository |
| [`fortran/`](https://github.com/julianiacoponi/levisim/tree/main/fortran) | Fortran 2008 engine notebooks: `benchmark` (speed and accuracy against NumPy/Numba), `high_throughput_phase_maps_and_ensembles` and `native_lfortran_demo` | Repository |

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
