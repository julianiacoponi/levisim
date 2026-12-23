"""
Tests for the generalized interactive Plotly documentation system (docs/_ext/levisim_plotly.py).

Verifies:
- Every registered plot ID in PLOT_REGISTRY builds cleanly with ``compute(quick=True)`` and
  produces a valid Plotly figure.
- Compacted HTML fragments use ``include_plotlyjs=False`` (single CDN load per page) and stay
  under the 150 KB per-figure payload budget.
- Furo light/dark theme sync JS and CSS assets are present and wired in docs/conf.py.
- All declared Tier-2 ``.npz`` caches exist under ``docs/_plot_data/``.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / 'docs'
EXT = DOCS / '_ext'

pytestmark = pytest.mark.skipif(not EXT.is_dir(), reason='docs/_ext not present')


@pytest.fixture(scope='module')
def levisim_plotly():
    pytest.importorskip('docutils')
    pytest.importorskip('plotly')
    if str(EXT) not in sys.path:
        sys.path.insert(0, str(EXT))
    import levisim_plotly as lp
    return lp


def test_furo_theme_sync_assets_exist_and_are_wired():
    js = DOCS / '_static' / 'plotly_furo_theme.js'
    css = DOCS / '_static' / 'plotly_furo.css'
    conf = (DOCS / 'conf.py').read_text(encoding='utf-8')
    assert js.is_file() and css.is_file()
    js_text = js.read_text(encoding='utf-8')
    assert 'MutationObserver' in js_text and 'data-theme' in js_text
    assert 'plotly_furo_theme.js' in conf
    assert 'plotly_furo.css' in conf
    assert "'levisim_plotly'" in conf


def test_all_declared_npz_caches_exist(levisim_plotly):
    for name, spec in levisim_plotly.PLOT_REGISTRY.items():
        if spec.cache_npz:
            cache_path = levisim_plotly.PLOT_DATA / spec.cache_npz
            assert cache_path.is_file(), f'Missing .npz cache for {name}: {cache_path}'


def test_all_registered_plots_build_compact_fragments_without_inline_plotlyjs(levisim_plotly):
    pytest.importorskip('plotly')
    from plotly_style import compact_figure

    for name, spec in levisim_plotly.PLOT_REGISTRY.items():
        module = levisim_plotly.load_plot_module(spec.script)
        compute_fn = getattr(module, spec.compute)
        builder_fn = getattr(module, spec.builder)
        # Use quick=True for fast unit test; if cache_npz exists and miepython isn't installed, compute(quick=True) falls back cleanly
        data = compute_fn(quick=True)
        fig = builder_fn(data)
        assert len(fig.data) > 0, f'{name} produced empty figure'
        compact_figure(fig)
        html = fig.to_html(
            full_html=False,
            include_plotlyjs=False,
            default_width='100%',
            div_id=f'levisim-plot-{name}',
            config=dict(responsive=True, displaylogo=False),
        )
        assert 'cdn.plot.ly' not in html, f'{name} fragment must not inline Plotly CDN script'
        size_kb = len(html.encode('utf-8')) / 1024.0
        assert size_kb < 150.0, f'{name} HTML fragment too large: {size_kb:.1f} KB >= 150 KB'
