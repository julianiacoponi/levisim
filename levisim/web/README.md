# levisim-labs

The interactive 3D web labs of [levisim](https://github.com/julianiacoponi/levisim): Three.js
benches (coherent-scattering cavity, free-space tweezer, two-tone entanglement, Paul trap, magnetic
trap, dark-focus tweezer) whose physics is levisim's.

The labs run in the browser with nothing installed, at
<https://julianiacoponi.github.io/levisim/labs/>. To run them on your own computer, with the Python
library computing behind them, install levisim with its `labs` extra, which brings this package.
`levisim-labs` opens <http://127.0.0.1:8765> in your browser, and `levisim-labs --lab cavity` one lab
directly:

```sh
pip install "levisim[labs]"
levisim-labs
```

It adds the subpackage `levisim.web` to an installed `levisim` of the same version. Licence: GNU GPL
v3.0 or later.
