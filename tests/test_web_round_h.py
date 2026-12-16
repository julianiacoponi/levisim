"""
Round H of the web labs: the levilabs and levirotor logos, the papers' institutions, the character
select's shows, the two-tone lab's entanglement colours, and the cavity lab's ground-state presets
with the steady-state phonon numbers behind them.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'levisim' / 'web' / 'static'
NODE = shutil.which('node')
needs_node = pytest.mark.skipif(NODE is None, reason='node is not installed')
# the robots are three.js models: these need the three package too (./node_modules/three, as round E's)
needs_three = pytest.mark.skipif(NODE is None or not (ROOT / 'node_modules' / 'three').exists(), reason='needs node and three')


def _read(*parts):
    return STATIC.joinpath(*parts).read_text(encoding='utf-8')


def _node(script):
    res = subprocess.run([NODE, '--input-type=module', '-e', script], capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_lab_logos_and_favicons_are_drawn_from_levisims_own():
    for name in ('levilabs_logo_light.svg', 'levilabs_logo_dark.svg', 'levilabs_favicon.svg', 'levilabs_favicon.ico'):
        assert (STATIC / 'brand' / name).is_file(), name
    for name in ('ga_logo_light.svg', 'ga_logo_dark.svg', 'ga_favicon_light.svg', 'ga_favicon_dark.svg', 'ga_favicon.ico'):
        assert (ROOT / 'docs' / 'ga' / 'brand' / name).is_file(), name
    labs = (STATIC / 'brand' / 'levilabs_logo_dark.svg').read_text(encoding='utf-8')
    # the theme in use: letters in a smooth spectrum, the cursor in its palette, and a bloom behind
    assert 'fill="url(#lv-word)"' in labs and 'url(#lv-cursor)' in labs and 'id="lv-bloom"' in labs
    # one spectrum across the word, tilted a little, the v in it too
    assert re.search(r'<linearGradient id="lv-word" [^>]*y1="([0-9.]+)"[^>]*y2="([0-9.]+)"', labs)
    assert '<path id="cone" fill-opacity="1" d=' in labs and 'fill="url(#lv-word)"/>' in labs
    bots = (STATIC / 'brand' / 'levibots_logo_dark.svg').read_text(encoding='utf-8')
    assert 'url(#lv-cursor)' in bots and 'id="lv-bloom"' in bots and '#e8452c"/>' not in bots
    ga = (ROOT / 'docs' / 'ga' / 'brand' / 'ga_logo_light.svg').read_text(encoding='utf-8')
    # |g∧a>: the wedge is levisim's v turned half round, in an orange gradient, with a glow
    assert 'rotate(180 ' in ga and 'url(#gal-w)' in ga and 'id="gal-glow"' in ga
    page = (ROOT / 'docs' / 'ga' / 'index.html').read_text(encoding='utf-8')
    assert './brand/ga_logo_dark.svg' in page and './brand/ga_logo_light.svg' in page
    # the favicon follows the browser's own light or dark mode
    assert 'href="./brand/ga_favicon_light.svg" type="image/svg+xml" media="(prefers-color-scheme: light)"' in page
    assert 'href="./brand/ga_favicon_dark.svg" type="image/svg+xml" media="(prefers-color-scheme: dark)"' in page


def test_levibots_button_stands_alone_and_the_labs_menu_wears_stickers():
    common = _read('shared', 'lab_common.js')
    # its own box, between the toolbar's two
    assert "box.className = 'topbar-group topbar-bots';" in common and 'groups[0].after(box);' in common
    assert "hangar.textContent = 'levibots hangar';" not in common and 'LEVIBOTS_LOGO_URLS[tone]' in common
    assert 'item.append(labBotSticker(dir), text);' in common and 'head.innerHTML = BOT_HEAD_SVG;' in common


def test_papers_put_the_groups_first_and_name_institutions():
    window = _read('shared', 'papers_window.js')
    assert 'A short summary written for levisim' not in window
    assert window.index('win.body.append(groupsSection(labGroups))') < window.index("const section = el('section', `papers-group kind-${g.kind}`);")
    common = _read('shared', 'lab_common.js')
    assert common.index("gs.id = 'drawer-groups';") < common.index('for (const g of groups) {\n    // each kind folds away')


@needs_node
def test_every_paper_and_group_has_an_institution():
    out = _node(f"""
    const m = await import({json.dumps(str(STATIC / 'shared' / 'references.js'))});
    console.log(JSON.stringify({{ papers: m.REFERENCES.filter(r => !r.inst).map(r => r.key),
      groups: m.GROUPS.filter(g => !g.inst).map(g => g.name), piotrowski: m.REFERENCES.find(r => r.key === 'Piotrowski 2023') }}));
    """)
    assert out['papers'] == [] and out['groups'] == []
    assert out['piotrowski']['doi'] == '10.1038/s41567-023-01956-1' and out['piotrowski']['inst'] == 'ETH Zurich'


@needs_node
def test_cavity_occupations_solve_the_lyapunov_equation_and_reach_the_ground_state():
    physics = json.dumps(str(STATIC / 'coherent_scattering_cavity' / 'cavity_physics.js'))
    out = _node(f"""
    const M = await import({physics});
    const occ = (p) => M.computeCavitySpectraJS({{ num_points: 40, ...p }}).telemetry.occupations;
    const sys = M.buildCavitySystem({{ num_traps: 1, axes_per_trap: 2 }});
    const q = M.quadratureMatrices(sys);
    const V = M.solveLyapunov(q.n, q.A, q.D, 2 * Math.PI * 1e5);
    // the residual of A V + V Aᵀ + D
    let res = 0, scale = 0;
    for (let i = 0; i < q.n; i++) for (let j = 0; j < q.n; j++) {{
      let s = q.D[i * q.n + j];
      for (let k = 0; k < q.n; k++) s += q.A[i * q.n + k] * V[k * q.n + j] + V[i * q.n + k] * q.A[j * q.n + k];
      res = Math.max(res, Math.abs(s)); scale = Math.max(scale, Math.abs(q.D[i * q.n + j]));
    }}
    console.log(JSON.stringify({{ rel: res / scale,
      delic: occ({{ num_traps: 1, axes_per_trap: 1, wavelength_nm: 1064, power_mW: 400, tweezer_waists_um: [0.67, 0.77], radius_nm: 71.5,
        finesse: 73000, L_cm: 1.07, waist_um: 41.1, delta_kHz: -315, phi_sw_pi: 0.5, theta_tw_deg: 90, pressure_mbar: 1e-6 }}),
      piot: occ({{ num_traps: 1, axes_per_trap: 2, wavelength_nm: 1550, power_mW: 1200, tweezer_waists_um: [1.053, 0.880], radius_nm: 71.5,
        finesse: 71000, L_cm: 0.64, waist_um: 105, delta_kHz: -232, phi_sw_pi: 0.5, theta_tw_deg: 45, pressure_mbar: 5e-9 }}),
      unstable: occ({{ num_traps: 2, phi2_deg: 90 }}) }}));
    """)
    assert out['rel'] < 1e-8
    # Delić 2020 measured 0.43 along x; Piotrowski 2023 0.83 and 0.81: below one phonon here too
    assert 0.3 < out['delic']['x1'] < 0.7
    assert 0.5 < out['piot']['x1'] < 1.0 and 0.3 < out['piot']['y1'] < 1.0
    assert out['unstable'] is None


def test_cavity_lab_has_the_ground_state_presets_and_a_phonon_readout():
    app = _read('coherent_scattering_cavity', 'app.js')
    assert 'delic2020_ground: {' in app and 'piotrowski2023_2d: {' in app
    assert "document.getElementById('ro-phonons')" in app
    assert 'id="ro-phonons"' in _read('coherent_scattering_cavity', 'index.html')


def test_two_tone_lab_colours_its_state_and_lights_the_combined_beam():
    scene = _read('two_tone_entanglement', 'two_tone_scene.js')
    assert "this.combinedBeam.name = 'two-tone combined beam';" in scene
    assert 'const ENTANGLED_HEX = 0xa855f7' in scene and 'const SEPARABLE_HEX = 0xf97316' in scene
    assert '{ colour: ent ? ENTANGLED_CSS : SEPARABLE_CSS, big: true }' in scene
    # unstable stays red
    assert "this.squeezeMat.color.setHex(0xef4444);" in scene


@needs_three
def test_each_robot_puts_on_its_own_show_in_the_character_select():
    shelf = json.dumps(str(STATIC / 'shared' / 'robot_shelf.js'))
    out = _node("""
    const ctx = new Proxy({}, { get(t, k) { if (k in t) return t[k]; if (k === 'measureText') return () => ({ width: 10 });
      if (k === 'createLinearGradient' || k === 'createRadialGradient') return () => ({ addColorStop() {} }); return () => {}; }, set(t, k, v) { t[k] = v; return true; } });
    globalThis.document = { createElement: () => ({ width: 4, height: 4, style: {}, getContext: () => ctx }) };
    globalThis.window = { devicePixelRatio: 1, addEventListener() {} };
    const S = await import(""" + shelf + """);
    const g = S.createRobotShelf();
    const seen = {};
    for (const lab of Object.keys(g.userData.slots)) {
      g.userData.setFlourish(lab);
      const slot = g.userData.slots[lab], rs = slot.robot.userData.state;
      const max = {};
      const keep = (k, v) => { max[k] = Math.max(max[k] ?? -Infinity, v); };
      for (let i = 0; i <= 160; i++) {
        g.userData.tick(20 + i * 0.05);
        keep('y', slot.robot.position.y); keep('z', Math.abs(slot.robot.position.z)); keep('yaw', Math.abs(slot.robot.rotation.y));
        for (const k of ['thrust', 'play', 'plug', 'lost', 'sad', 'splay', 'lev', 'spin', 'flap', 'turn', 'lift']) if (typeof rs[k] === 'number') keep(k, rs[k]);
      }
      seen[slot.key] = max;
    }
    console.log(JSON.stringify(seen));
    """)
    assert out['goggleBot']['z'] > 0.1 and out['goggleBot']['yaw'] > 6 and out['goggleBot']['thrust'] > 0.9
    assert out['gantryBot']['play'] > 0.9 and out['gantryBot']['y'] == 0
    assert out['quadBot']['plug'] > 0.9 and out['quadBot']['lost'] > 0.9 and out['quadBot']['sad'] > 0.9
    assert out['spiderBot']['splay'] > 0.9 and out['spiderBot']['lev'] > 0.9 and out['spiderBot']['y'] > 0.3
    assert out['twinToneBot']['spin'] > 6
    assert out['nightOwlBot']['flap'] > 0.9 and out['nightOwlBot']['turn'] > 6.2 and out['nightOwlBot']['lift'] > 0.9
