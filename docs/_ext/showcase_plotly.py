"""
Backwards-compatibility shim for ``docs/_ext/levisim_plotly.py``.

New documentation pages should use the ``{levisim-plot}`` directive provided by ``levisim_plotly``.
"""
from levisim_plotly import PLOT_REGISTRY, build_plot_fragment, load_plot_module, setup  # noqa: F401

SHOWCASE = ('prr5_mode_orientations', 'prr6_directional_force', 'prr8_mode_comb', 'stability_tweezer_phase')
