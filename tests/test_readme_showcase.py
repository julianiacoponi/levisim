"""
The documentation showcase: its code snippets run, and the scripts behind its figures give the
numbers quoted in docs/showcase.md

The snippets are the ```python blocks between <!-- SHOWCASE-START --> and <!-- SHOWCASE-END --> in
docs/showcase.md, each run on its own as a reader would paste it. The scripts are those in
docs/guide/scripts/showcase/, run with compute(quick=True) (coarser grids, shorter simulations).
"""
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from levisim.core.units import degrees, kHz

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / 'docs' / 'guide' / 'scripts' / 'showcase'

requires_showcase = pytest.mark.skipif(not (REPO / 'docs' / 'showcase.md').is_file(), reason='docs/showcase.md not present (e.g. sdist/wheel run)')
requires_scripts = pytest.mark.skipif(not SCRIPTS.is_dir(), reason='docs/guide/scripts/showcase not present')


SHOWCASE_DOC = REPO / 'docs' / 'showcase.md'


def readme_showcase_snippets():
    if not SHOWCASE_DOC.is_file():
        pytest.skip('docs/showcase.md not present')
    text = SHOWCASE_DOC.read_text(encoding='utf-8')
    if '<!-- SHOWCASE-START -->' not in text or '<!-- SHOWCASE-END -->' not in text:
        pytest.skip('docs/showcase.md does not contain SHOWCASE-START/END markers')
    section = text.split('<!-- SHOWCASE-START -->')[1].split('<!-- SHOWCASE-END -->')[0]
    return re.findall(r'```python\n(.*?)\n```', section, re.S)


@pytest.fixture(scope='module')
def showcase_snippets():
    return readme_showcase_snippets()


@requires_showcase
def test_the_readme_has_one_snippet_per_example(showcase_snippets):
    assert len(showcase_snippets) == 4


@requires_showcase
@pytest.mark.parametrize(
    'index',
    [
        pytest.param(0, id='prr5'),
        pytest.param(1, id='prr6', marks=pytest.mark.slow),
        pytest.param(2, id='prr8'),
        pytest.param(3, id='stability'),
    ],
)
def test_readme_showcase_snippet_runs(showcase_snippets, index):
    snippet = showcase_snippets[index]
    namespace = {}
    exec(compile(snippet, 'docs/showcase.md', 'exec'), namespace)


def load(name):
    script = SCRIPTS / f'{name}.py'
    if not script.is_file():
        pytest.skip(f'{script} not present')
    spec = importlib.util.spec_from_file_location(f'showcase_{name}', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw_both(module, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.close(module.static_figure(data))
    if importlib.util.find_spec('plotly') is not None:
        figure = module.interactive_figure(data)
        assert len(figure.data) > 0


def test_prr5_cancellation_point():
    module = load('prr5_mode_orientations')
    data = module.compute(quick=True)
    Φc = module.cancellation_phase(data, -450 * kHz)
    assert 0.24 * np.pi < Φc < 0.26 * np.pi
    # the cancellation point moves towards the node as the detuning approaches the mechanical frequencies
    assert module.cancellation_phase(data, -150 * kHz) > Φc + 0.04 * np.pi
    # S_xy changes sign between the node and the antinode: at the node the higher-frequency (x) peak
    # is negative, at Φ = 0.05π it is positive
    ω = data['ω_range']
    high = ω > 145 * kHz
    assert data['S_xy'][0][high].min() < -abs(data['S_xy'][0][high].max())
    assert data['S_xy'][-1][high].max() > abs(data['S_xy'][-1][high].min())
    draw_both(module, data)


def test_prr6_cospectrum_gives_the_quadrant():
    module = load('prr6_directional_force')
    data = module.compute(quick=True)
    plus, minus = data['theory_45'], data['theory_-45']
    np.testing.assert_allclose(plus['xx'], minus['xx'])
    np.testing.assert_allclose(plus['xy'], -minus['xy'])
    assert np.max(abs(plus['xy'])) > 1e-23
    # the simulated co-spectra follow the theory's sign where it is largest
    for ψ in module.ANGLES:
        f, simulated = data[ψ]['f'], data[ψ]['xy']
        theory = np.interp(f, data['f_theory'], data[f'theory_{ψ}']['xy'])
        strong = abs(theory) > 0.5 * abs(theory).max()
        assert np.mean(np.sign(simulated[strong]) == np.sign(theory[strong])) > 0.7
    draw_both(module, data)


def test_prr8_bright_mode_leaves_the_comb():
    module = load('prr8_mode_comb')
    data = module.compute(quick=True)
    bright = {N: modes[-1] for N, modes in data['modes'].items()}
    Ns = sorted(bright)
    frequencies = [bright[N][0] for N in Ns]
    widths = [bright[N][1] for N in Ns]
    assert all(np.diff(frequencies) < 0) and all(np.diff(widths) > 0)
    for N in Ns:
        assert bright[N][0] < data['bare_spans'][N][0]  # below the comb
    assert abs(bright[1][0] - 286.7) < 0.1
    draw_both(module, data)


def test_stability_window_of_the_default_two_particle_system():
    module = load('stability_tweezer_phase')
    data = module.compute(quick=True)
    lo, hi = module.unstable_window(data)
    assert abs(lo - 54.407) < 0.002 and abs(hi - 125.593) < 0.002
    assert abs(data['max_growth_rate'].max() - 2677.5) < 1
    # the eigenvalues at φ2 and 180° - φ2 coincide
    λ = data['eigenvalues']
    np.testing.assert_allclose(np.sort_complex(λ[1]), np.sort_complex(λ[-2]), rtol=0, atol=1e-6)
    assert abs(data['φ2'][1] + data['φ2'][-2] - 180 * degrees) < 1e-9
    draw_both(module, data)


@requires_scripts
def test_interactive_figures_stack_their_panels_and_keep_legends_and_colour_bars_outside():
    """The docs column is too narrow for side-by-side panels: axis titles, legends and colour bars
    then overlap (seen in a browser at 736 px and 380 px). Panels are stacked, the legend is a
    horizontal one above them, and colour bars sit in the right margin beside their own panel."""
    pytest.importorskip('plotly')
    import plotly.graph_objects as go
    for script in sorted(SCRIPTS.glob('*.py')):
        if script.name != 'common.py':
            source = script.read_text(encoding='utf-8')
            assert 'make_subplots' not in source and 'stacked_panels(' in source, script.name
    common = load('common')
    fig = common.stacked_panels(row_heights=[0.4, 0.6])
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='a'), row=1, col=1)
    bar = common.panel_colorbar(fig, 'z', row=2)
    fig.add_trace(go.Heatmap(z=[[0, 1], [1, 0]], colorbar=bar), row=2, col=1)
    common.plotly_layout(fig, height=800)
    assert fig.layout.xaxis.domain == fig.layout.xaxis2.domain == (0.0, 1.0)      # one column
    bottom, top = fig.layout.yaxis2.domain
    assert bar['x'] > 1 and bar['len'] == pytest.approx(top - bottom) and bar['y'] == pytest.approx((top + bottom) / 2)
    assert fig.layout.legend.orientation == 'h' and fig.layout.legend.y > 1 and fig.layout.legend.yanchor == 'bottom'
    assert fig.layout.modebar.orientation == 'v'          # the hover toolbar stays off the legend
    assert fig.layout.xaxis.automargin and fig.layout.yaxis2.automargin
