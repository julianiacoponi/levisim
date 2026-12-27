"""Runs a web lab's page in node, for tests that use its controls and read what it shows.

The page is the lab's own index.html with its own app.js, 3D scene, plot workspace and shared chrome. The document
is the small stand-in of web_page_dom.mjs; WebGL and the 2D canvases are stood in for as in web_scene_harness.py.
Needs node and the ``three`` npm package (see web_scene_harness.py).
"""

import json
from pathlib import Path

import web_scene_harness
from conftest import run_node

from levisim.web.server import STATIC_DIR

available = web_scene_harness.available

_PAGE = r"""
import { readFileSync } from 'node:fs';
const { installPage } = await import(DOM_URL);
const canvas = (el) => { const context = ctx2d(); context.canvas = el; el.getContext = () => context; return el; };
const page = installPage(readFileSync(new URL(PAGE_URL), 'utf8'), { canvas });
location.search = '?ux=none';
await import(new URL('./app.js', PAGE_URL).href);
window.dispatchEvent(new Event('DOMContentLoaded'));
const lab = globalThis.__LEVISIM_LAB__;
await lab.uxReady;
/** The curves of a plot of the monitor by their labels, each { x, y }, as the page hands them to the plots */
const curves = (panel) => {
  const { xs, series } = lab.workspace.rawPanels[panel];
  return Object.fromEntries(series.map(s => [s.key || s.label, { x: Array.from(s.xs || xs), y: Array.from(s.ys) }]));
};
/** The text of every read-out of the page, by its id */
const readouts = () => Object.fromEntries(document.querySelectorAll('.readout-v').map(el => [el.id, el.textContent]));
/** Drags a part of the bench by its title (or the start of it), by (dx, dy) pixels */
const drag = (title, dx, dy) => lab.sceneApp.diegetic.items.find(item => item.title.startsWith(title)).onDrag(dx, dy);
"""


def run(lab: str, probe: str, *, timeout: int = 180) -> dict:
    """Opens the page of `lab`, then runs the JS `probe`, which uses the page through `page`, `lab`, `curves()`,
    `readouts()` and `drag()` and fills `out`; returns `out`"""
    three = web_scene_harness.three_dir()
    dom = Path(__file__).with_name('web_page_dom.mjs').as_uri()
    script = (
        web_scene_harness._PRELUDE
        + f'const DOM_URL = {json.dumps(dom)}, PAGE_URL = {json.dumps((STATIC_DIR / lab / "index.html").as_uri())};\n'
        + _PAGE + probe + '\nprocess.stdout.write(JSON.stringify(out), () => process.exit(0));\n'
    )
    res = run_node('--input-type=module', '-e', script, (three / 'build' / 'three.module.js').as_uri(),
                   (three / 'examples' / 'jsm').as_uri() + '/', '-', lab, timeout=timeout)
    return json.loads(res.stdout.strip().splitlines()[-1])
