# Utilities & workflow

Quality-of-life tools that support plotting, styling, logging, unit conversion, and preset
management across `levisim`, kept separate from the physics models and numerical solvers.

```{toctree}
:maxdepth: 1

plotting_and_style
logging
```

- [Plotting, colours, units & helpers](plotting_and_style.md): `xmgrace`-inspired Matplotlib
  styling, thesis figure widths, named colour palettes, angular vs. linear frequency units,
  animation helpers, ready-made system presets (`shelf`), and method comparison utilities.
- [Logging](logging.md): where `levisim`'s log records go, what each level means, reading the
  JSON-lines log file, and browsing it in Kibana with `levisim-logs` (no Docker) or Docker.
