"""The labs' boxes are moved by their title bars, the frame rate is shown beside the engine, and the timelines
point at what is still to come. The dragging itself is checked in a browser; these hold what it relies on."""

import json
import re

import pytest
from conftest import NODE, node_json

from levisim.web.server import STATIC_DIR

SHARED = STATIC_DIR / 'shared'
LABS = [
    'free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement', 'dark_focus_tweezer',
]


def read(*parts):
    return STATIC_DIR.joinpath(*parts).read_text(encoding='utf-8')


def test_every_box_with_a_title_bar_is_draggable():
    assert 'makeDraggable(drawer, head,' in read('shared', 'lab_common.js')
    assert 'makeDraggable(schemOverlay, bar)' in read('shared', 'lab_common.js')
    assert 'makeDraggable(root, bar,' in read('shared', 'float_window.js')
    assert 'makeDraggable(root, bar,' in read('shared', 'plot_workspace.js')
    assert 'makeDraggable(tools, tools,' in read('shared', 'whiteboard_draw.js')
    assert 'makeUndockable(root, head);' in read('ux', 'core.js') and 'makeUndockable(box, head);' in read('ux', 'loader.js')
    assert 'for (const handle of [who, title]) makeDraggable(bubble, handle, dragBubble);' in read('ux', 'robot.js')
    assert 'makeDraggable(box, foot,' in read('ux', 'palette.js')


@pytest.mark.skipif(NODE is None, reason='node is not installed')
def test_a_press_becomes_a_drag_only_once_it_moves_and_a_double_click_undoes_it():
    data = node_json(f"""
      globalThis.window = {{ innerWidth: 1000, innerHeight: 700, addEventListener() {{}} }};
      const node = () => {{
        const cls = new Set(), on = {{}};
        return {{ style: {{}}, title: '', offsetWidth: 300, on,
          classList: {{ add: c => cls.add(c), remove: c => cls.delete(c), contains: c => cls.has(c) }},
          addEventListener: (k, f) => {{ on[k] = f; }}, setPointerCapture() {{}}, releasePointerCapture() {{}},
          getBoundingClientRect: () => ({{ left: 100, top: 80, width: 300, height: 500 }}) }};
      }};
      const {{ makeDraggable }} = await import({json.dumps((SHARED / 'float_window.js').as_uri())});
      const root = node(), bar = node(), calls = [];
      makeDraggable(root, bar, {{ fitHeight: true, onStart: () => calls.push('start'), onEnd: () => calls.push('end'), onReset: () => calls.push('reset') }});
      const text = {{ closest: () => null }}, button = {{ closest: () => ({{}}) }};
      const ev = (x, y, target = text) => ({{ clientX: x, clientY: y, pointerId: 1, button: 0, target }});
      const seen = [];
      const drag = (target, dx, dy) => {{ bar.on.pointerdown(ev(150, 90, target)); bar.on.pointermove(ev(150 + dx, 90 + dy)); bar.on.pointerup(ev(150 + dx, 90 + dy)); seen.push([root.style.left || '', root.style.top || '', root.style.maxHeight || '']); }};
      drag(text, 2, 1);
      drag(button, 60, 40);
      drag(text, 60, 40);
      bar.on.dblclick(ev(0, 0));
      seen.push([root.style.left, root.style.top, root.style.maxHeight]);
      process.stdout.write(JSON.stringify({{ seen, calls }}));
    """)
    assert data['seen'] == [['', '', ''], ['', '', ''], ['160px', '120px', '572px'], ['', '', '']]
    assert data['calls'] == ['start', 'end', 'reset']


@pytest.mark.skipif(NODE is None, reason='node is not installed')
def test_frame_counter_counts_frames_and_starts_again_after_a_hidden_tab():
    rates = node_json(f"""
      const {{ FrameCounter }} = await import({json.dumps((SHARED / 'fps_meter.js').as_uri())});
      const rates = (dt, n, t0 = 0, c = new FrameCounter()) => {{ const r = []; for (let i = 0; i <= n; i++) {{ const v = c.tick(t0 + i * dt); if (v !== null) r.push(v); }} return r; }};
      const c = new FrameCounter(); rates(1000 / 60, 30, 0, c);
      process.stdout.write(JSON.stringify([rates(1000 / 60, 125), rates(1000 / 144, 300), rates(500, 4), rates(1000 / 60, 62, 60000, c)]));
    """)
    at60, at144, at2, after_gap = rates
    assert at60 == [60, 60] and set(at144) == {144} and set(at2) == {2}
    assert after_gap == [60]


def test_frame_rate_is_shown_beside_the_engine_on_the_window_and_the_sign():
    common = read('shared', 'lab_common.js')
    assert "fps.className = 'engine-badge fps-badge';" in common
    assert '· ${fps.textContent}`' in common and 'if (onFps) onFps();' in common
    for lab in LABS:
        assert 'not a frame rate' not in read(lab, 'index.html')


def test_timelines_have_an_arrowhead_and_years_run_old_to_new():
    page = read('index.html')
    spans = re.findall(r'<span class="ref-count">\d+ papers · (\d{4})–(\d{4})</span>', page)
    assert len(spans) == 3 and all(a < b for a, b in spans)
    assert 'ol.reflist.timeline::after' in page and '.paper-timeline::after' in read('shared', 'lab_ui.css')
    assert '`${Math.min(...ys)}–${Math.max(...ys)}`' in read('shared', 'papers_window.js')


def test_lab_chips_carry_the_colour_of_their_card():
    page = read('index.html')
    for lab in LABS:
        accent = re.search(rf'<article class="card" style="--accent: (#\w+);[^>]*>\s*<a class="card-link" href="\./{lab}/"', page).group(1)
        assert f'.lab-chip[href*="{lab}"] {{ --lab: {accent}; }}' in page
