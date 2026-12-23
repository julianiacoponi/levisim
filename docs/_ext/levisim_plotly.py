"""
Sphinx extension: interactive Plotly figures for the levisim documentation.

Provides the ``{levisim-plot}`` directive (and ``{showcase-plotly}`` alias) backed by a central
registry of Python figure modules under ``docs/guide/scripts/`` and ``docs/concepts/scripts/``.

Features:
- **Single Plotly.js CDN load per page:** HTML fragments are emitted with ``include_plotlyjs=False``
  and the pinned ``cdn.plot.ly`` ``<script>`` is injected once into ``<head>`` only on pages that
  actually embed an interactive figure.
- **Content-hash incremental cache:** ``docs/_generated/.cache.json`` hashes each script, the shared
  ``plotly_style.py`` module, and any associated ``docs/_plot_data/<name>.npz`` file so unchanged
  figures are skipped in < 0.1 s on incremental local builds.
- **Compact fragments (< 150 KB):** every figure passes through ``plotly_style.compact_figure``
  (float32 downcast + envelope decimation) and exports 2x Retina PNGs from the Plotly camera button.
- **Graceful static fallback:** when ``LEVISIM_DOCS_SKIP_INTERACTIVE=1`` is set, the builder is not
  HTML, or ``plotly`` is not installed, the directive renders the ``:fallback:`` static PNG (with
  caption and alt text) plus a compact note instead of failing.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

DOCS = Path(__file__).resolve().parents[1]
EXT_DIR = Path(__file__).resolve().parent
PLOT_DATA = DOCS / '_plot_data'
OUTPUT = DOCS / '_generated' / 'plots'
CACHE_MANIFEST = DOCS / '_generated' / '.cache.json'


@dataclass(frozen=True)
class PlotSpec:
    """Registry entry describing how to build one interactive Plotly figure."""

    name: str
    script: str  # path relative to docs/
    builder: str = 'interactive_figure'
    compute: str = 'compute'
    cache_npz: str | None = None  # optional filename inside docs/_plot_data/
    fallback: str | None = None  # default fallback PNG path relative to docs/


PLOT_REGISTRY: dict[str, PlotSpec] = {
    # --- 4 Showcase figures (docs/showcase.md) ---
    'prr5_mode_orientations': PlotSpec(
        name='prr5_mode_orientations',
        script='guide/scripts/showcase/prr5_mode_orientations.py',
        fallback='guide/figures/showcase/prr5_mode_orientations.png',
    ),
    'prr6_directional_force': PlotSpec(
        name='prr6_directional_force',
        script='guide/scripts/showcase/prr6_directional_force.py',
        cache_npz='prr6_directional_force.npz',
        fallback='guide/figures/showcase/prr6_directional_force.png',
    ),
    'prr8_mode_comb': PlotSpec(
        name='prr8_mode_comb',
        script='guide/scripts/showcase/prr8_mode_comb.py',
        fallback='guide/figures/showcase/prr8_mode_comb.png',
    ),
    'stability_tweezer_phase': PlotSpec(
        name='stability_tweezer_phase',
        script='guide/scripts/showcase/stability_tweezer_phase.py',
        fallback='guide/figures/showcase/stability_tweezer_phase.png',
    ),
    # --- 13 Upgraded Guide & Concept figures ---
    'quickstart_homodyne': PlotSpec(
        name='quickstart_homodyne',
        script='guide/scripts/quickstart_homodyne.py',
        compute='compute_homodyne',
        builder='interactive_homodyne_figure',
        fallback='guide/figures/quickstart_homodyne.png',
    ),
    'cavity_simulation_psd': PlotSpec(
        name='cavity_simulation_psd',
        script='guide/scripts/cavity_simulation_example.py',
        cache_npz='cavity_simulation_psd.npz',
        fallback='guide/figures/cavity_simulation_psd.png',
    ),
    'cavity_nonlinear_growth': PlotSpec(
        name='cavity_nonlinear_growth',
        script='guide/scripts/cavity_nonlinear_example.py',
        cache_npz='cavity_nonlinear_growth.npz',
        fallback='guide/figures/cavity_nonlinear_growth.png',
    ),
    'stochastic_psd': PlotSpec(
        name='stochastic_psd',
        script='guide/scripts/stochastic_example.py',
        compute='compute_psd',
        builder='interactive_psd_figure',
        cache_npz='stochastic_example.npz',
        fallback='guide/figures/stochastic_psd.png',
    ),
    'stochastic_broadband': PlotSpec(
        name='stochastic_broadband',
        script='guide/scripts/stochastic_example.py',
        compute='compute_broadband',
        builder='interactive_broadband_figure',
        cache_npz='stochastic_example.npz',
        fallback='guide/figures/stochastic_broadband.png',
    ),
    'paul_trap_stability': PlotSpec(
        name='paul_trap_stability',
        script='guide/scripts/paul_trap_example.py',
        compute='compute_stability',
        builder='interactive_stability_figure',
        fallback='guide/figures/paul_trap_stability.png',
    ),
    'paul_trap_spectrum': PlotSpec(
        name='paul_trap_spectrum',
        script='guide/scripts/paul_trap_example.py',
        compute='compute_spectrum',
        builder='interactive_spectrum_figure',
        cache_npz='paul_trap_spectrum.npz',
        fallback='guide/figures/paul_trap_spectrum.png',
    ),
    'magnetic_levitation_field': PlotSpec(
        name='magnetic_levitation_field',
        script='guide/scripts/magnetic_levitation_example.py',
        compute='compute_field',
        builder='interactive_field_figure',
        fallback='guide/figures/magnetic_levitation_field.png',
    ),
    'magnetic_levitation_psd': PlotSpec(
        name='magnetic_levitation_psd',
        script='guide/scripts/magnetic_levitation_example.py',
        compute='compute_psd',
        builder='interactive_psd_figure',
        cache_npz='magnetic_levitation_psd.npz',
        fallback='guide/figures/magnetic_levitation_psd.png',
    ),
    'stability_two_mode_model': PlotSpec(
        name='stability_two_mode_model',
        script='concepts/scripts/stability_figures.py',
        fallback='concepts/figures/stability_two_mode_model.png',
    ),
    'mie_vs_dipole': PlotSpec(
        name='mie_vs_dipole',
        script='concepts/scripts/shapes_figures.py',
        cache_npz='mie_vs_dipole.npz',
        fallback='concepts/figures/mie_vs_dipole.png',
    ),
    'optical_binding': PlotSpec(
        name='optical_binding',
        script='concepts/scripts/optical_binding_figures.py',
        fallback='concepts/figures/optical_binding.png',
    ),
    'rotation_libration_psd': PlotSpec(
        name='rotation_libration_psd',
        script='concepts/scripts/rotation_figures.py',
        cache_npz='rotation_libration_psd.npz',
        fallback='concepts/figures/rotation_libration_psd.png',
    ),
    # --- 6 New Interactive Figures for previously plotless core pages ---
    'cavity_detuning_sweep': PlotSpec(
        name='cavity_detuning_sweep',
        script='guide/scripts/quickstart_homodyne.py',
        compute='compute_detuning',
        builder='interactive_detuning_figure',
        cache_npz='cavity_detuning_sweep.npz',
        fallback='guide/figures/quickstart_detuning.png',
    ),
    'measured_spectra_fit': PlotSpec(
        name='measured_spectra_fit',
        script='guide/scripts/plots/measured_spectra_fit.py',
    ),
    'dark_focus_bottle': PlotSpec(
        name='dark_focus_bottle',
        script='guide/scripts/plots/dark_focus_bottle.py',
    ),
    'two_tone_entanglement': PlotSpec(
        name='two_tone_entanglement',
        script='guide/scripts/plots/two_tone_entanglement.py',
    ),
    'static_cavity_shifts': PlotSpec(
        name='static_cavity_shifts',
        script='guide/scripts/plots/static_cavity_shifts.py',
    ),
    'conventions_sideband_asymmetry': PlotSpec(
        name='conventions_sideband_asymmetry',
        script='guide/scripts/plots/conventions_sideband_asymmetry.py',
    ),
}

_MODULE_CACHE: dict[Path, object] = {}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        h.update(path.read_bytes())
    return h.hexdigest()


def _spec_fingerprint(spec: PlotSpec) -> str:
    h = hashlib.sha256()
    h.update(spec.name.encode())
    h.update(_file_sha256(DOCS / spec.script).encode())
    h.update(_file_sha256(EXT_DIR / 'plotly_style.py').encode())
    h.update(_file_sha256(EXT_DIR / 'levisim_plotly.py').encode())
    if spec.cache_npz:
        h.update(_file_sha256(PLOT_DATA / spec.cache_npz).encode())
    return h.hexdigest()[:16]


def _load_cache_manifest() -> dict[str, str]:
    if CACHE_MANIFEST.is_file():
        try:
            return json.loads(CACHE_MANIFEST.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _save_cache_manifest(manifest: dict[str, str]) -> None:
    CACHE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    CACHE_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding='utf-8')


def load_plot_module(script_rel: str):
    path = (DOCS / script_rel).resolve()
    if path in _MODULE_CACHE:
        return _MODULE_CACHE[path]
    if str(EXT_DIR) not in sys.path:
        sys.path.insert(0, str(EXT_DIR))
    mod_name = 'levisim_plot_' + path.stem
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MODULE_CACHE[path] = module
    return module


def _interactive_enabled(app) -> tuple[bool, str]:
    if app.builder.format != 'html':
        return False, 'Interactive figures are built for the HTML pages only.'
    if os.environ.get('LEVISIM_DOCS_SKIP_INTERACTIVE'):
        return False, 'Interactive figures were skipped (LEVISIM_DOCS_SKIP_INTERACTIVE=1).'
    try:
        import plotly  # noqa: F401
    except ImportError:
        return False, 'plotly was not installed when these pages were built.'
    return True, ''


def _plotly_cdn_url() -> str:
    try:
        from plotly.offline import get_plotlyjs_version
        ver = get_plotlyjs_version()
    except Exception:
        ver = '2.35.2'
    return f'https://cdn.plot.ly/plotly-{ver}.min.js'


def build_plot_fragment(name: str, *, force: bool = False) -> Path:
    """Build (or reuse cached) Plotly HTML fragment for ``name`` and return its path."""
    from plotly_style import compact_figure

    spec = PLOT_REGISTRY[name]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT / f'{name}.html'

    manifest = _load_cache_manifest()
    fp = _spec_fingerprint(spec)
    if not force and out_path.is_file() and manifest.get(name) == fp:
        return out_path

    start = time.time()
    module = load_plot_module(spec.script)
    compute_fn = getattr(module, spec.compute)
    builder_fn = getattr(module, spec.builder)
    data = compute_fn()
    fig = builder_fn(data)
    compact_figure(fig)
    html = fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        default_width='100%',
        div_id=f'levisim-plot-{name}',
        config=dict(
            responsive=True,
            displaylogo=False,
            toImageButtonOptions=dict(format='png', scale=2, filename=name),
        ),
    )
    out_path.write_text(html, encoding='utf-8')
    manifest[name] = fp
    _save_cache_manifest(manifest)
    size_kb = out_path.stat().st_size / 1024.0
    logger.info(f'levisim_plotly: {name} built in {time.time() - start:.2f} s ({size_kb:.1f} KB)')
    return out_path


class LevisimPlotDirective(SphinxDirective):
    """Embed a registered interactive Plotly figure with static fallback and caption."""

    required_arguments = 1
    optional_arguments = 0
    has_content = True
    option_spec = {
        'alt': directives.unchanged,
        'fallback': directives.unchanged,
        'caption': directives.unchanged,
        'width': directives.unchanged,
    }

    def run(self):
        name = self.arguments[0].strip()
        if name not in PLOT_REGISTRY:
            return [self.state_machine.reporter.error(
                f'Unknown levisim-plot id: {name!r}', line=self.lineno
            )]

        spec = PLOT_REGISTRY[name]
        fallback_rel = self.options.get('fallback') or spec.fallback
        alt = self.options.get('alt', name.replace('_', ' '))
        caption_text = self.options.get('caption', '').strip()

        env = self.env
        if not hasattr(env, 'levisim_plotly_docs'):
            env.levisim_plotly_docs = set()

        app = env.app
        enabled, reason = _interactive_enabled(app)

        figure_node = nodes.figure(classes=['levisim-plot-figure'])

        if enabled:
            env.levisim_plotly_docs.add(env.docname)
            frag_path = build_plot_fragment(name)
            html_body = frag_path.read_text(encoding='utf-8')
            wrapped = (
                f'<div class="levisim-plot-container" data-plot-id="{name}" role="img" aria-label="{alt}">\n'
                f'{html_body}\n'
                '<noscript><p><em>Enable JavaScript to view the interactive plot.</em></p></noscript>\n'
                '</div>\n'
            )
            figure_node += nodes.raw('', wrapped, format='html')
        else:
            fallback_box = nodes.container(classes=['levisim-plot-fallback'])
            if fallback_rel and (DOCS / fallback_rel).is_file():
                # Leading '/' tells Sphinx to resolve relative to srcdir (docs/) and copy to _images/.
                img = nodes.image(uri='/' + fallback_rel.lstrip('/'), alt=alt)
                if 'width' in self.options:
                    img['width'] = self.options['width']
                fallback_box += img
            note = nodes.paragraph(classes=['levisim-plot-skip-note'])
            note += nodes.emphasis('', f'Static preview ({reason})')
            fallback_box += note
            figure_node += fallback_box

        # Caption from :caption: option or directive body (parsed as MyST/docutils so $math$ renders).
        if caption_text or self.content:
            parsed = nodes.Element()
            if caption_text:
                src = self.get_source_info()[0] if hasattr(self, 'get_source_info') else '<levisim-plot>'
                lines = caption_text.splitlines()
                if self.content:
                    lines.append('')
                    lines.extend(self.content)
                self.state.nested_parse(StringList(lines, source=src), self.content_offset, parsed)
            else:
                self.state.nested_parse(self.content, self.content_offset, parsed)
            caption = nodes.caption()
            if len(parsed.children) == 1 and isinstance(parsed.children[0], nodes.paragraph):
                caption.extend(parsed.children[0].children)
            else:
                caption.extend(parsed.children)
            figure_node += caption

        return [figure_node]


def _on_builder_inited(app) -> None:
    enabled, reason = _interactive_enabled(app)
    if not enabled:
        logger.info(f'levisim_plotly: {reason}')
    else:
        import matplotlib
        matplotlib.use('Agg')


def _on_env_purge_doc(app, env, docname) -> None:
    if hasattr(env, 'levisim_plotly_docs'):
        env.levisim_plotly_docs.discard(docname)


def _on_env_merge_info(app, env, docnames, other) -> None:
    if not hasattr(env, 'levisim_plotly_docs'):
        env.levisim_plotly_docs = set()
    if hasattr(other, 'levisim_plotly_docs'):
        env.levisim_plotly_docs |= other.levisim_plotly_docs


def _on_html_page_context(app, pagename, templatename, context, doctree) -> None:
    enabled, _ = _interactive_enabled(app)
    if not enabled:
        return
    used = getattr(app.env, 'levisim_plotly_docs', set())
    if pagename not in used:
        return
    cdn_tag = f'<script src="{_plotly_cdn_url()}"></script>\n'
    existing = context.get('metatags', '')
    if cdn_tag not in existing:
        context['metatags'] = existing + cdn_tag


def setup(app):
    app.add_directive('levisim-plot', LevisimPlotDirective)
    app.add_directive('showcase-plotly', LevisimPlotDirective)
    app.connect('builder-inited', _on_builder_inited)
    app.connect('env-purge-doc', _on_env_purge_doc)
    app.connect('env-merge-info', _on_env_merge_info)
    app.connect('html-page-context', _on_html_page_context)
    return dict(version='2.0', parallel_read_safe=True, parallel_write_safe=True)
