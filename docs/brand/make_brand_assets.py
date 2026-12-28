#!/usr/bin/env python3
"""
Draws the levisim logo and favicon: the wordmark inside a ket, ``|levisim>``, and its focus-v

Usage (from the repo root)::

    python docs/brand/make_brand_assets.py              # rewrite the brand files tracked in the repository
    python docs/brand/make_brand_assets.py --check      # exit 1 if a tracked file is out of date
    python docs/brand/make_brand_assets.py --kit DIR    # the full kit: every size, the ket and favicon
                                                        # alternatives, the design sheet, a zip

The tracked files are listed in docs/brand/README.md: the canonical set in docs/_static/brand/ (the
documentation site, the README and the PyPI page use them) and byte-identical copies of the favicon and the
two full logos in levisim/web/static/ (what ``levisim-labs`` serves; they ship in its wheel).

Needs matplotlib (glyph outlines of its bundled DejaVu Sans Mono Bold; numpy and fontTools come with it) for
the SVGs and for ``--check``; writing the PNG and ICO files also needs cairosvg (SVG -> PNG) and pillow (ICO,
design sheet). Deterministic: no random numbers, no time stamps.

Coordinates. Everything is laid out in em units of DejaVu Sans Mono Bold (x to the right from the pen
origin of the 'l', y up from the baseline) and written in the pixel frame of the 1280 x 720 ident frame
that the logo animation lands on:  X = OX + PPE * x_em,  Y = BASE - PPE * y_em.  The logo SVGs use that
pixel frame as their user space (their viewBox is a crop of it), so logo_geometry.json, the SVGs and the
1280 x 720 PNG of the kit all share one set of numbers.
"""

import io
import json
import math
import os
import pathlib
import re
import shutil
import sys
import zipfile

import numpy as np
import matplotlib
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from fontTools.ttLib import TTFont

# ------------------------------------------------------------------ palette
INK, SNOW = '#2a2d32', '#eceef1'  # letters on light / on dark
RED = '#e8452c'  # laser
V_TOP, V_TOP_DARK = '#f2a08c', '#f07a62'  # pale end of the cone gradient (light / dark ground)
PEARL_EDGE, PEARL_BASE, PEARL_HI = '#9aa3ad', '#dfe3e8', '#ffffff'  # silica sphere
BRACKET, BRACKET_DARK = '#8a9098', '#7d838b'  # quiet grey of the ket
ANOD_DARK, ANOD_LIT, TILE = '#3b3f45', '#55595f', '#33373d'  # anodised aluminium
NIGHT = '#1d2024'  # dark ground

# ------------------------------------------------------------------ registration with the ident frame
# Measured from ident5_final_logo_dejavu.svg (576 x 324 pt = 1280 x 720 px): the cursor box and the baseline.
PPE = 30.789812 / (0.5 * 1233 / 2048) * 20 / 9  # pixels per em = 227.2957...
OX = 489.468253 * 20 / 9 - (0.07 + 7 * 1233 / 2048) * PPE  # pen origin of the 'l', px
BASE = 188.887703 * 20 / 9  # baseline, px
FRAME = (1280, 720)

WORD = 'lev\u0131s\u0131m'  # dotless i: the dots are drawn as spheres


def X(x):
    return OX + PPE * x


def Y(y):
    return BASE - PPE * y


# ------------------------------------------------------------------ font
class Font:
    def __init__(self):
        self.path = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', 'DejaVuSansMono-Bold.ttf')
        self.fp = FontProperties(fname=self.path)
        tt = TTFont(self.path)
        self.upm, self.cmap, self.hmtx = tt['head'].unitsPerEm, tt.getBestCmap(), tt['hmtx']
        self._g = {}
        self.xh = self.glyph('x').get_extents().y1
        self.asc = self.glyph('l').get_extents().y1
        subs = subpaths(self.glyph('i'))
        dot = Path.make_compound_path(*[s for s in subs if s.get_extents().y0 > 0.8 * self.xh]).get_extents()
        self.dot_c = (0.5 * (dot.x0 + dot.x1), 0.5 * (dot.y0 + dot.y1))
        self.dot_r = 0.5 * max(dot.y1 - dot.y0, dot.x1 - dot.x0)
        # stem width of the dotless i at mid x-height (same sampling as the round-3 script)
        g = self.glyph('\u0131')
        e = g.get_extents()
        xs = np.linspace(e.x0, e.x1, 3000)
        self.stem = g.contains_points(np.c_[xs, np.full_like(xs, 0.5 * self.xh)]).sum() * (xs[1] - xs[0])

    def adv(self, ch):
        return self.hmtx[self.cmap[ord(ch)]][0] / self.upm

    def glyph(self, ch):
        if ch not in self._g:
            self._g[ch] = TextPath((0, 0), ch, size=1, prop=self.fp)
        return self._g[ch]


def subpaths(p):
    v, c = p.vertices, p.codes
    idx = [k for k, cc in enumerate(c) if cc == Path.MOVETO] + [len(c)]
    return [Path(v[a:b], c[a:b]) for a, b in zip(idx[:-1], idx[1:]) if b > a]


# ------------------------------------------------------------------ small SVG helpers
def n(v, d=2):
    s = f'{v:.{d}f}'.rstrip('0').rstrip('.') if d else f'{v:.0f}'
    return '0' if s in ('-0', '') else s


def path_d(p, fx=X, fy=Y, d=2):
    """matplotlib Path (em, y up) -> SVG path data in the target frame; TrueType quadratics stay quadratics."""
    out, v, c, i = [], p.vertices, p.codes, 0
    while i < len(c):
        if c[i] == Path.MOVETO:
            out.append(f'M{n(fx(v[i][0]), d)} {n(fy(v[i][1]), d)}')
        elif c[i] == Path.LINETO:
            out.append(f'L{n(fx(v[i][0]), d)} {n(fy(v[i][1]), d)}')
        elif c[i] == Path.CURVE3:
            out.append(f'Q{n(fx(v[i][0]), d)} {n(fy(v[i][1]), d)} {n(fx(v[i + 1][0]), d)} {n(fy(v[i + 1][1]), d)}')
            i += 1
        elif c[i] == Path.CURVE4:
            out.append('C' + ' '.join(f'{n(fx(v[j][0]), d)} {n(fy(v[j][1]), d)}' for j in (i, i + 1, i + 2)))
            i += 2
        elif c[i] == Path.CLOSEPOLY:
            out.append('Z')
        i += 1
    return ''.join(out)


def rgb(c):
    return np.array([int(c[k : k + 2], 16) for k in (1, 3, 5)], float)


def mix(c1, c2, t):
    v = rgb(c1) + (rgb(c2) - rgb(c1)) * t
    return '#' + ''.join(f'{int(round(x)):02x}' for x in v)


def stops(items):
    """items: (offset, colour, opacity or None)."""
    return ''.join(
        f'<stop offset="{n(o, 3)}" stop-color="{c}"' + ('' if a is None else f' stop-opacity="{n(a, 3)}"') + '/>'
        for o, c, a in items
    )


def glow_stops(peak, nl=22):
    """Radial alpha profile of the soft halo (the matplotlib drafts stacked 22 ellipses at Gaussian radii)."""
    a, out = 1 - (1 - peak) ** (1 / nl), []
    for rho in (0, 0.08, 0.16, 0.24, 0.32, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        cnt = nl if rho == 0 else min(nl, nl * math.exp(-(rho**2) * math.log(2 * nl)) + 0.5)
        out.append((rho, RED, 1 - (1 - a) ** cnt))
    return stops(out + [(1, RED, 0)])


def pearl_gradient(gid):
    """Pearly sphere: a focal radial gradient (highlight up-left), in bounding-box units of the inner disc."""
    items = []
    for o in (0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1):
        t = min(1.0, 1.25 * (1 - o))
        items.append((o, mix(PEARL_BASE, PEARL_HI, t**1.5), None))
    return (
        f'<radialGradient id="{gid}" cx=".5" cy=".5" r=".5" fx="{n(0.5 - 0.35 / 1.8, 4)}" '
        f'fy="{n(0.5 - 0.375 / 1.8, 4)}">{stops(items)}</radialGradient>'
    )


def sphere_svg(cx, cy, r, gid, edge=PEARL_EDGE, inner=0.9):
    """Edge disc plus the pearly inner disc (radius inner * r)."""
    return (
        f'<circle cx="{n(cx)}" cy="{n(cy)}" r="{n(r)}" fill="{edge}"/>'
        f'<circle cx="{n(cx)}" cy="{n(cy)}" r="{n(inner * r)}" fill="url(#{gid})"/>'
    )


# ------------------------------------------------------------------ geometry of the word (em units, y up)
def word_geometry(f):
    G = dict(glyphs=[])
    pen = 0.0
    for ch in WORD:
        p = f.glyph(ch).transformed(Affine2D().translate(pen, 0))
        G['glyphs'].append(dict(ch=ch, pen=pen, path=p))
        pen += f.adv(ch)
    G['x1'] = pen
    ink = Path.make_compound_path(*[g['path'] for g in G['glyphs']]).get_extents()
    G['ink'] = (ink.x0, ink.y0, ink.x1, ink.y1)
    v = G['glyphs'][2]['path'].get_extents()
    G['v'] = (v.x0, v.y0, v.x1, v.y1)
    r = 0.62 * f.stem
    xa, yw = 0.5 * (v.x0 + v.x1), v.y0 + 0.55 * r
    theta = 0.92 * 0.5 * (v.x1 - v.x0) / (v.y1 - yw)
    G['focus'] = dict(
        x=xa, y=yw, r=r, glow_r=2.3 * r, w0=0.30 * r, theta=theta, z0=-0.34, z1=(v.y1 - yw) * 0.92, end_fade=0.55
    )
    G['dots'] = [
        dict(x=g['pen'] + f.dot_c[0], y=f.dot_c[1], r=1.02 * f.dot_r, glow_r=2.1 * f.dot_r)
        for g in G['glyphs']
        if g['ch'] == '\u0131'
    ]
    cx0 = pen + 0.07
    G['cursor'] = (cx0, 0.0, cx0 + 0.5 * f.adv('m'), f.xh)
    G['xh'], G['asc'] = f.xh, f.asc
    return G


class Svg(str):
    """SVG text that remembers how it is layered (ground, beam, everything else), its viewBox and its beam,
    so that raster() can draw the beam at full precision."""

    def __new__(cls, head, ground, beam, top, view, spec=None):
        self = super().__new__(cls, '\n'.join(p for p in (head, ground, beam, top, '</svg>') if p) + '\n')
        self.layers, self.view, self.spec = (head, ground, top), tuple(view), spec
        return self


def beam_defs(F, peak, gid, pid, fx=X, fy=Y, scale=PPE, layers=7):
    """Gaussian beam through the focus: one envelope path w(s) = w0 sqrt(1 + (s/zR)^2), re-used at `layers`
    Gaussian quantile widths, each filled with the same axial alpha gradient (bright waist, faded ends).
    Returns (defs, markup, spec); spec is what beam_alpha() needs to evaluate the same beam in floating point."""
    w0, zR, z0, z1, ef = F['w0'], F['w0'] / F['theta'], F['z0'], F['z1'], F['end_fade']
    a = 1 - (1 - peak) ** (1 / layers)

    def alpha(s):
        fz = (1 + (s / zR) ** 2) ** -0.4
        u = abs(s) / (z1 if s > 0 else -z0)
        if u > 1 - ef:
            fz *= max(0.0, (1 - u) / ef) ** 1.2
        return min(1.0, fz)

    def grid(lo, hi, m):  # denser near the waist
        return [zR * math.sinh(t) for t in np.linspace(math.asinh(lo / zR), math.asinh(hi / zR), m)]

    ss = grid(z0, 0, 15)[:-1] + grid(0, z1, 15)
    gs = sorted(set(ss[::2] + [ss[-1], (1 - ef) * z0, (1 - ef) * z1]))
    al = [alpha(s) for s in gs]
    st = stops([((s - z0) / (z1 - z0), RED, v) for s, v in zip(gs, al)])
    grad = (
        f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="0" y1="{n(fy(F["y"] + z0))}" x2="0" '
        f'y2="{n(fy(F["y"] + z1))}">{st}</linearGradient>'
    )
    w = [w0 * math.sqrt(1 + (s / zR) ** 2) for s in ss]
    pts = [(scale * wi, fy(F['y'] + s)) for wi, s in zip(w, ss)] + [
        (-scale * wi, fy(F['y'] + s)) for wi, s in zip(w[::-1], ss[::-1])
    ]
    d = 'M' + 'L'.join(f'{n(x)} {n(y)}' for x, y in pts) + 'Z'
    qs = np.sqrt(-0.5 * np.log(np.linspace(0.06, 0.92, layers)))
    # The layers get slightly unequal opacities (mean = a): with equal ones, 8-bit rounding of the faint ends
    # happens at the same height in every layer and shows as horizontal bands.
    ms = [1.18, 0.82, 1.12, 0.88, 1.06, 0.94, 1.0]
    uses = ''.join(
        f'<use xlink:href="#{pid}" transform="translate({n(fx(F["x"]))}) scale({n(q, 4)} 1)" '
        f'fill-opacity="{n(a * m, 4)}"/>'
        for q, m in zip(qs, ms)
    )
    markup = f'<g id="{gid}-layers" fill="url(#{gid})">{uses}</g>'
    spec = dict(cx=fx(F['x']), cy=fy(F['y']), scale=scale, s=ss, w=w, gs=gs, al=al, op=[a * m for m in ms], qs=list(qs))
    return grad + f'<path id="{pid}" d="{d}"/>', markup, spec


def beam_alpha(spec, view, width, height, ss=3):
    """Opacity of the beam on the pixel grid of a `width` x `height` raster of `view`, in floating point
    (same envelope polygon, gradient stops and layer opacities as the SVG; ss x ss samples per pixel)."""
    k = width / (view[2] - view[0])
    out = np.zeros((height, width))
    sc, cx, cy = spec['scale'], spec['cx'], spec['cy']
    wmax = sc * max(spec['w']) * max(spec['qs'])
    c0, c1 = max(0, int((cx - wmax - view[0]) * k) - 1), min(width, int((cx + wmax - view[0]) * k) + 2)
    r0, r1 = (
        max(0, int((cy - sc * spec['s'][-1] - view[1]) * k) - 1),
        min(height, int((cy - sc * spec['s'][0] - view[1]) * k) + 2),
    )
    if c1 <= c0 or r1 <= r0:
        return out
    xs = view[0] + (np.arange(c0 * ss, c1 * ss) + 0.5) / (k * ss)
    ys = view[1] + (np.arange(r0 * ss, r1 * ss) + 0.5) / (k * ss)
    s = (cy - ys) / sc
    inside = (s >= spec['s'][0]) & (s <= spec['s'][-1])
    half = sc * np.interp(s, spec['s'], spec['w'])
    f_ax = np.interp(s, spec['gs'], spec['al']) * inside
    t = np.ones((len(ys), len(xs)))
    dx = np.abs(xs - cx)[None, :]
    for q, op in zip(spec['qs'], spec['op']):
        t *= 1 - op * f_ax[:, None] * (dx < q * half[:, None])
    out[r0:r1, c0:c1] = (1 - t).reshape(r1 - r0, ss, c1 - c0, ss).mean((1, 3))
    return out


# ------------------------------------------------------------------ the ket
KETS = {
    # stroke kets: stroke width, half height about mid x-height, gap to the ink, chevron depth (em);
    # glyph kets: the font's own | and U+27E9 outlines, `gap` from the ink.
    'A': dict(
        kind='stroke',
        lw=0.024,
        half=0.54,
        gap=0.20,
        depth=0.17,
        color=BRACKET,
        color_dark=BRACKET_DARK,
        label='hairline grey, 0.024 em (round-3 C3)',
    ),
    'B': dict(
        kind='stroke',
        lw=0.034,
        half=0.54,
        gap=0.20,
        depth=0.17,
        color=BRACKET,
        color_dark=BRACKET_DARK,
        label='thin grey, 0.034 em',
    ),
    'C': dict(
        kind='stroke',
        lw=0.048,
        half=0.54,
        gap=0.20,
        depth=0.17,
        color=BRACKET,
        color_dark=BRACKET_DARK,
        label='medium grey, 0.048 em',
    ),
    'D': dict(
        kind='stroke',
        lw=None,
        half=0.54,
        gap=0.22,
        depth=0.19,
        color=INK,
        color_dark=SNOW,
        label="ink at the font's stem weight, 0.143 em",
    ),
    'E': dict(
        kind='glyph', gap=0.16, color=BRACKET, color_dark=BRACKET_DARK, label="the font's own | and \u27e9, grey"
    ),
    'F': dict(kind='glyph', gap=0.16, color=INK, color_dark=SNOW, label="the font's own | and \u27e9, ink"),
    # same ket as the official one, heavier and a little closer, for the ~200 px wide Sphinx (furo) sidebar
    'sidebar': dict(
        kind='stroke',
        lw=0.050,
        half=0.54,
        gap=0.17,
        depth=0.16,
        color='#7c828a',
        color_dark='#868c94',
        label='sidebar: 0.050 em',
    ),
}
OFFICIAL_KET = 'B'


def ket_geometry(f, G, style):
    """Bracket variant -> bar and chevron (em). Stroke kets are symmetric about mid x-height, so the tip of
    the > points at the middle of the letters; glyph kets are the font's own | and U+27E9, as typed."""
    s = dict(KETS[style], name=style)
    x0, x1 = G['ink'][0], G['cursor'][2]
    if s['kind'] == 'stroke':
        s['lw'] = f.stem if s['lw'] is None else s['lw']
        ym, half, lw = 0.5 * G['xh'], s['half'], s['lw']
        xb, xa = x0 - s['gap'], x1 + s['gap']
        s['bar'] = [(xb, ym - half), (xb, ym + half)]
        s['chevron'] = [(xa, ym + half), (xa + s['depth'], ym), (xa, ym - half)]
        tip = 0.5 * lw / math.sin(math.atan2(half, s['depth']))  # miter overshoot of the tip
        s['extent'] = (xb - lw / 2, ym - half, xa + s['depth'] + tip, ym + half)
    else:
        bar, ang = f.glyph('|'), f.glyph('\u27e9')
        eb, ea = bar.get_extents(), ang.get_extents()
        T = Affine2D
        s['bar_path'] = bar.transformed(T().translate(x0 - s['gap'] - eb.x1, 0))
        s['chevron_path'] = ang.transformed(T().translate(x1 + s['gap'] - ea.x0, 0))
        e = Path.make_compound_path(s['bar_path'], s['chevron_path']).get_extents()
        s['extent'] = (e.x0, e.y0, e.x1, e.y1)
    return s


def ket_svg(s, dark):
    col = s['color_dark'] if dark else s['color']
    if s['kind'] == 'stroke':
        (bx, b0), (_, b1) = s['bar']
        c = s['chevron']
        d = (
            f'M{n(X(bx))} {n(Y(b1))}V{n(Y(b0))}M{n(X(c[0][0]))} {n(Y(c[0][1]))}L{n(X(c[1][0]))} {n(Y(c[1][1]))}'
            f'L{n(X(c[2][0]))} {n(Y(c[2][1]))}'
        )
        return (
            f'<path id="ket" d="{d}" fill="none" stroke="{col}" stroke-width="{n(s["lw"] * PPE)}" '
            f'stroke-linejoin="miter" stroke-miterlimit="10"/>'
        )
    return f'<path id="ket" d="{path_d(s["bar_path"])}{path_d(s["chevron_path"])}" fill="{col}"/>'


# ------------------------------------------------------------------ the logo
def logo_extent(G, K=None, glow=True):
    """Bounding box (em) of the word, cursor, ket and, if `glow`, the soft light."""
    x0, y0, x1, y1 = G['ink']
    x1 = G['cursor'][2]
    F = G['focus']
    box = [x0, y0, x1, y1]
    if glow:
        box = [
            min(box[0], F['x'] - F['glow_r']),
            F['y'] + F['z0'],
            box[2],
            max(d['y'] + d['glow_r'] for d in G['dots']),
        ]
    else:
        box[1], box[3] = F['y'] - F['r'], max(d['y'] + d['r'] for d in G['dots'])
    if K:
        e = K['extent']
        box = [min(box[0], e[0]), min(box[1], e[1]), max(box[2], e[2]), max(box[3], e[3])]
    return box


def logo_svg(G, K=None, dark=False, view=None, bg=None, width=None, title='levisim'):
    """The wordmark (optionally inside ket K) as a hand-clean SVG. `view` = (x0, y0, x1, y1) in frame pixels."""
    F = G['focus']
    if view is None:
        view = (0, 0) + FRAME
    vw, vh = view[2] - view[0], view[3] - view[1]
    width = vw if width is None else width
    ink = SNOW if dark else INK
    v = G['v']
    vst = stops([(t, mix(RED, V_TOP_DARK if dark else V_TOP, t**1.1), None) for t in (0, 0.25, 0.5, 0.75, 1)])
    bdefs, beam, spec = beam_defs(F, 0.7 if dark else 0.55, 'lv-beam', 'lv-env')
    defs = (
        f'<linearGradient id="lv-cone" gradientUnits="userSpaceOnUse" x1="0" y1="{n(Y(v[1]))}" x2="0" '
        f'y2="{n(Y(v[3]))}">{vst}</linearGradient>{bdefs}'
        f'<radialGradient id="lv-glow">{glow_stops(0.6 if dark else 0.45)}</radialGradient>'
        f'<radialGradient id="lv-halo">{glow_stops(0.6 if dark else 0.4)}</radialGradient>' + pearl_gradient('lv-pearl')
    )
    halos = f'<circle cx="{n(X(F["x"]))}" cy="{n(Y(F["y"]))}" r="{n(PPE * F["glow_r"])}" fill="url(#lv-glow)"/>'
    halos += ''.join(
        f'<circle cx="{n(X(d["x"]))}" cy="{n(Y(d["y"]))}" r="{n(PPE * d["glow_r"])}" fill="url(#lv-halo)"/>'
        for d in G['dots']
    )
    letters = ''.join(path_d(g['path']) for g in G['glyphs'] if g['ch'] != 'v')
    c = G['cursor']
    spheres = sphere_svg(X(F['x']), Y(F['y']), PPE * F['r'], 'lv-pearl')
    spheres += ''.join(sphere_svg(X(d['x']), Y(d['y']), PPE * d['r'], 'lv-pearl') for d in G['dots'])
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="{n(view[0])} {n(view[1])} {n(vw)} {n(vh)}" width="{n(width)}" height="{n(width * vh / vw)}" '
        f'role="img" aria-label="{title}">\n<title>{title}</title>\n<defs>{defs}</defs>'
    )
    ground = f'<rect x="{n(view[0])}" y="{n(view[1])}" width="{n(vw)}" height="{n(vh)}" fill="{bg}"/>' if bg else ''
    top = '\n'.join(
        p
        for p in (
            f'<g id="halos">{halos}</g>',
            ket_svg(K, dark) if K else '',
            f'<path id="letters" d="{letters}" fill="{ink}"/>',
            f'<path id="cone" d="{path_d(G["glyphs"][2]["path"])}" fill="url(#lv-cone)"/>',
            f'<rect id="cursor" x="{n(X(c[0]))}" y="{n(Y(c[3]))}" width="{n(PPE * (c[2] - c[0]))}" '
            f'height="{n(PPE * (c[3] - c[1]))}" fill="{RED}"/>',
            f'<g id="spheres">{spheres}</g>',
        )
        if p
    )
    return Svg(head, ground, beam, top, view, spec)


def crop(box, pad):
    """em box -> frame-pixel view with `pad` em of margin, snapped outwards to whole pixels."""
    return (
        math.floor(X(box[0] - pad)),
        math.floor(Y(box[3] + pad)),
        math.ceil(X(box[2] + pad)),
        math.ceil(Y(box[1] - pad)),
    )


# ------------------------------------------------------------------ the favicon: the focus-v alone
def favicon_svg(
    f,
    S=32,
    top=1.0,
    height=None,
    width=None,
    cx=None,
    r=None,
    cy=None,
    tile=False,
    glow=0.0,
    beam=0.0,
    v_top=None,
    rim=PEARL_EDGE,
    rim_w=None,
    bg=None,
    pid='fv',
    size=None,
):
    """The v of the logo as an icon in a square of side S (user units = pixels of the target size).

    The glyph is DejaVu Sans Mono Bold's v with its top edge at y = `top`, `height` tall (and `width` wide:
    default keeps the glyph's proportions), centred on x = cx. The sphere (radius r) sits at the focus, on
    the axis at y = cy (default: as in the logo, 0.55 r above the tip of the v). tile: dark anodised rounded
    tile behind. glow / beam: peak opacities of the soft halo and of the beam below the focus (0 = none).
    rim, rim_w: colour and width of the sphere's edge (default: 10 % of r, as in the logo)."""
    g = f.glyph('v')
    e = g.get_extents()
    height = S - 2 * top if height is None else height
    sy = height / (e.y1 - e.y0)
    sx = sy if width is None else width / (e.x1 - e.x0)
    cx = S / 2 if cx is None else cx
    xa = 0.5 * (e.x0 + e.x1)
    fx, fy = (lambda x: cx + sx * (x - xa)), (lambda y: top + sy * (e.y1 - y))
    r = 0.62 * f.stem * sy if r is None else r
    cy = top + height - 0.55 * r if cy is None else cy
    v_top = (V_TOP_DARK if tile else V_TOP) if v_top is None else v_top
    defs = (
        f'<linearGradient id="{pid}-cone" gradientUnits="userSpaceOnUse" x1="0" y1="{n(top + height)}" x2="0" '
        f'y2="{n(top)}">{stops([(t, mix(RED, v_top, t**1.1), None) for t in (0, 0.25, 0.5, 0.75, 1)])}'
        f'</linearGradient>' + pearl_gradient(f'{pid}-pearl')
    )
    ground = beam_markup = top_ = ''
    spec = None
    if tile:
        defs += (
            f'<linearGradient id="{pid}-tile" x1="0" y1="0" x2="0" y2="1">'
            f'{stops([(0, mix(TILE, ANOD_LIT, 0.35), None), (1, mix(TILE, NIGHT, 0.35), None)])}</linearGradient>'
        )
        rr = 0.22 * S  # corners as explicit arcs: renderers disagree on the corners of <rect rx>
        ground = (
            f'<rect width="{n(S)}" height="{n(S)}" fill="url(#{pid}-tile)"/>'
            if tile == 'square'
            else f'<path d="M{n(rr)} 0H{n(S - rr)}A{n(rr)} {n(rr)} 0 0 1 {n(S)} {n(rr)}V{n(S - rr)}A{n(rr)} {n(rr)} 0 0 1 '
            f'{n(S - rr)} {n(S)}H{n(rr)}A{n(rr)} {n(rr)} 0 0 1 0 {n(S - rr)}V{n(rr)}A{n(rr)} {n(rr)} 0 0 1 {n(rr)} 0Z" '
            f'fill="url(#{pid}-tile)"/>'
        )
    elif bg:
        ground = f'<rect width="{n(S)}" height="{n(S)}" fill="{bg}"/>'
    if beam:
        F = dict(
            x=cx,
            y=0.0,
            w0=0.30 * r,
            theta=0.92 * 0.5 * sx * (e.x1 - e.x0) / (cy - top),
            z0=-(S - cy) * 0.98,
            z1=(cy - top) * 0.9,
            end_fade=0.6,
        )
        bd, beam_markup, spec = beam_defs(
            F, beam, f'{pid}-beam', f'{pid}-env', fx=lambda x: x, fy=lambda y: cy - y, scale=1.0
        )
        defs += bd
    if glow:
        defs += f'<radialGradient id="{pid}-glow">{glow_stops(glow)}</radialGradient>'
        top_ += f'<circle cx="{n(cx)}" cy="{n(cy)}" r="{n(2.25 * r)}" fill="url(#{pid}-glow)"/>'
    top_ += f'<path d="{path_d(g, fx, fy)}" fill="url(#{pid}-cone)"/>' + sphere_svg(
        cx, cy, r, f'{pid}-pearl', rim, 0.9 if rim_w is None else 1 - rim_w / r
    )
    size = S if size is None else size
    head = (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        + ('xmlns:xlink="http://www.w3.org/1999/xlink" ' if beam else '')
        + f'viewBox="0 0 {n(S)} {n(S)}" width="{n(size)}" height="{n(size)}" role="img" aria-label="levisim">\n'
        f'<title>levisim</title>\n<defs>{defs}</defs>'
    )
    return Svg(head, ground, beam_markup, top_, (0, 0, S, S), spec)


# ------------------------------------------------------------------ rasterising
def _cairo(text, width, height):
    import cairosvg
    from PIL import Image

    kw = dict(output_width=int(width)) if width else {}
    if height:
        kw['output_height'] = int(height)
    return (
        np.asarray(
            Image.open(io.BytesIO(cairosvg.svg2png(bytestring=text.encode('utf-8'), **kw))).convert('RGBA'), float
        )
        / 255
    )


def _over(top, bot):
    """Straight-alpha RGBA float arrays: top over bot."""
    at, ab = top[..., 3:], bot[..., 3:]
    ao = at + ab * (1 - at)
    c = (top[..., :3] * at + bot[..., :3] * ab * (1 - at)) / np.maximum(ao, 1e-9)
    return np.concatenate([np.where(ao > 0, c, 0), ao], -1)


def raster(svg, width=None, height=None):
    """SVG -> RGBA image with cairosvg. The beam is seven stacked faint layers; an 8-bit rasteriser rounds each
    of them, which tints and bands the faint ends. So for an Svg with a beam the ground and the rest are
    rasterised separately and the same beam, evaluated in floating point, is composited between them."""
    from PIL import Image

    if getattr(svg, 'spec', None) is None:
        out = _cairo(str(svg), width, height)
    else:
        head, ground, top = svg.layers
        out = _cairo(f'{head}\n{top}\n</svg>', width, height)
        beam = np.empty_like(out)
        beam[..., :3] = rgb(RED) / 255
        beam[..., 3] = beam_alpha(svg.spec, svg.view, out.shape[1], out.shape[0])
        out = _over(out, beam)
        if ground:
            out = _over(out, _cairo(f'{head}\n{ground}\n</svg>', width, height))
    return Image.fromarray(np.round(out * 255).astype(np.uint8), 'RGBA')


def on(img, bg):
    """Put an RGBA image on an opaque ground (floating-point composite, rounded once)."""
    from PIL import Image

    a = np.asarray(img, float) / 255
    out = a[..., :3] * a[..., 3:] + rgb(bg) / 255 * (1 - a[..., 3:])
    return Image.fromarray(np.dstack([np.round(out * 255), np.full(out.shape[:2], 255)]).astype(np.uint8), 'RGBA')


# ------------------------------------------------------------------ favicon presets
FAV_TOP = '#ee7961'  # pale end of the cone at small sizes: stronger than the logo's, so it holds on white
FAV_RIM = ANOD_LIT  # sphere edge at small sizes: dark enough to draw the bead on a white tab
TABS = ['#ffffff', '#f1f3f4', '#35363a', '#202124']  # browser tab backgrounds the favicon is judged on


def favicons(f):
    """Official favicon (free-standing v) and runner-up (v on the anodised tile); 16 and 32 px are hand-tuned
    (wider cone, bigger sphere with a darker edge, no soft light), 'large' follows the logo."""
    free = {
        16: favicon_svg(f, 16, top=1, height=12.5, width=14, r=3.5, cy=11.5, v_top=FAV_TOP, rim=FAV_RIM, rim_w=0.9),
        32: favicon_svg(f, 32, top=2, height=25.5, width=26, r=5.5, cy=24.5, v_top=FAV_TOP, rim=FAV_RIM, rim_w=1.1),
        'large': favicon_svg(f, 32, top=1.5, height=22.5, glow=0.45, beam=0.55, size=512),
    }
    tile = {
        16: favicon_svg(
            f, 16, top=2, height=10, width=11, r=2.5, cy=11.5, tile=True, v_top='#f58a72', rim='#aab2bb', rim_w=0.4
        ),
        32: favicon_svg(f, 32, top=5, height=19.5, width=20.5, r=4.2, cy=23, tile=True, glow=0.5, v_top='#f58a72'),
        'large': favicon_svg(f, 32, top=3.3, height=21.9, tile=True, glow=0.6, beam=0.7, size=512),
    }
    touch = favicon_svg(f, 32, top=5.2, height=19.6, tile='square', glow=0.6, beam=0.7, size=180)
    return free, tile, touch


def fav_png(svgs, size):
    """Icon of `size` px from the variant tuned for it (16, 32; 48 uses the 32 px drawing; larger: 'large')."""
    key = 16 if size <= 16 else 32 if size <= 48 else 'large'
    return raster(svgs[key], size, size)


# ------------------------------------------------------------------ geometry record for the animation
def r4(v, d=4):
    return [r4(x, d) for x in v] if isinstance(v, (list, tuple)) else round(float(v), d)


def geometry_json(f, G, kets, views):
    def em_px_box(b):  # em box (x0, y0, x1, y1; y up) -> px box (left, top, right, bottom)
        return dict(em=r4(b), px=r4([X(b[0]), Y(b[3]), X(b[2]), Y(b[1])], 3))

    def em_px_pts(pts):
        return dict(em=r4(pts), px=r4([[X(x), Y(y)] for x, y in pts], 3))

    glyphs = []
    for k, g in enumerate(G['glyphs']):
        e = g['path'].get_extents()
        glyphs.append(
            dict(
                index=k,
                char='i (dotless outline + sphere)' if g['ch'] == '\u0131' else g['ch'],
                pen_x=dict(em=r4(g['pen']), px=r4(X(g['pen']), 3)),
                advance_em=r4(f.adv(g['ch'])),
                bbox=em_px_box((e.x0, e.y0, e.x1, e.y1)),
                fill='cone gradient' if g['ch'] == 'v' else 'ink',
            )
        )
    F = G['focus']
    spheres = [
        dict(
            name='focus (waist of the v)',
            centre=em_px_pts([(F['x'], F['y'])]),
            radius=dict(em=r4(F['r']), px=r4(PPE * F['r'], 3)),
            halo_radius=dict(em=r4(F['glow_r']), px=r4(PPE * F['glow_r'], 3)),
        )
    ]
    for k, d in enumerate(G['dots']):
        spheres.append(
            dict(
                name=f'i-dot {k + 1}',
                centre=em_px_pts([(d['x'], d['y'])]),
                radius=dict(em=r4(d['r']), px=r4(PPE * d['r'], 3)),
                halo_radius=dict(em=r4(d['glow_r']), px=r4(PPE * d['glow_r'], 3)),
            )
        )
    for s in spheres:
        s['centre'] = dict(em=s['centre']['em'][0], px=s['centre']['px'][0])

    def ket(K):
        out = dict(
            kind=K['kind'],
            label=K['label'],
            colour_light=K['color'],
            colour_dark=K['color_dark'],
            extent=em_px_box(K['extent']),
        )
        if K['kind'] == 'stroke':
            out.update(
                stroke_width=dict(em=r4(K['lw']), px=r4(PPE * K['lw'], 3)),
                linecap='butt',
                linejoin='miter',
                bar_polyline=em_px_pts(K['bar']),
                chevron_polyline=em_px_pts(K['chevron']),
                half_height_em=K['half'],
                gap_to_ink_em=K['gap'],
                chevron_depth_em=K['depth'],
            )
        else:
            out.update(gap_to_ink_em=K['gap'], glyphs="DejaVu Sans Mono Bold U+007C and U+27E9 at the word's size")
        return out

    return dict(
        about='Geometry of the official levisim logo |levisim> in the 1280 x 720 ident frame. px: x right, y down '
        "from the top-left corner. em: units of the font size, x right from the pen origin of the 'l', y up "
        'from the baseline. px = origin + px_per_em * em (y flipped). The logo SVGs use the px frame as user '
        "space; their viewBox is listed under 'files'.",
        frame=dict(
            width=FRAME[0],
            height=FRAME[1],
            px_per_em=r4(PPE, 5),
            pen_origin_px=r4([OX, BASE], 4),
            baseline_px=r4(BASE, 4),
            x_height=dict(em=r4(G['xh']), px=r4(PPE * G['xh'], 3)),
            ascender=dict(em=r4(G['asc']), px=r4(PPE * G['asc'], 3)),
            mid_x_height_px=r4(Y(0.5 * G['xh']), 3),
        ),
        font=dict(
            family='DejaVu Sans Mono',
            style='Bold',
            file='DejaVuSansMono-Bold.ttf (bundled with matplotlib)',
            licence='Bitstream Vera / DejaVu fonts licence (free)',
            units_per_em=f.upm,
            word='levisim',
            stem_width_em=r4(f.stem),
        ),
        colours=dict(
            ink_light=INK,
            ink_dark=SNOW,
            laser=RED,
            cone_top_light=V_TOP,
            cone_top_dark=V_TOP_DARK,
            cursor=RED,
            sphere_edge=PEARL_EDGE,
            sphere_base=PEARL_BASE,
            sphere_highlight=PEARL_HI,
            ket_light=kets[OFFICIAL_KET]['color'],
            ket_dark=kets[OFFICIAL_KET]['color_dark'],
            dark_ground=NIGHT,
            anodised_dark=ANOD_DARK,
            anodised_lit=ANOD_LIT,
            tile=TILE,
        ),
        word_ink_bbox=em_px_box(G['ink']),
        glyphs=glyphs,
        cone=dict(
            glyph_index=2,
            bbox=em_px_box(G['v']),
            axis_x=dict(em=r4(F['x']), px=r4(X(F['x']), 3)),
            gradient='vertical, laser red at the baseline to cone_top at the x-height, t**1.1',
        ),
        beam=dict(
            waist_w0_em=r4(F['w0']),
            half_angle_rad=r4(F['theta']),
            below_focus_em=r4(-F['z0']),
            above_focus_em=r4(F['z1']),
            bottom_px=r4(Y(F['y'] + F['z0']), 3),
            peak_opacity=dict(light=0.55, dark=0.7),
            halo_peak_opacity=dict(light=0.45, dark=0.6),
            dot_halo_peak_opacity=dict(light=0.4, dark=0.6),
        ),
        spheres=spheres,
        cursor=dict(
            box=em_px_box(G['cursor']), colour=RED, note='x-height tall, half an advance wide, 0.07 em after the m'
        ),
        ket=dict(official=OFFICIAL_KET, **ket(kets[OFFICIAL_KET])),
        ket_sidebar_variant=ket(kets['sidebar']),
        ket_alternatives={k: ket(v) for k, v in kets.items() if k not in (OFFICIAL_KET, 'sidebar')},
        files={
            name: dict(
                viewBox=[v[0], v[1], v[2] - v[0], v[3] - v[1]],
                crop_px=dict(left=v[0], top=v[1], right=v[2], bottom=v[3]),
            )
            for name, v in views.items()
        },
    )


# ------------------------------------------------------------------ design sheet (pillow)
def design_sheet(f, G, kets, logos, favs, path):
    from PIL import Image, ImageDraw, ImageFont

    ttf = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf')
    fonts = {}

    def font(sz, bold=False):
        if (sz, bold) not in fonts:
            fonts[sz, bold] = ImageFont.truetype(
                os.path.join(ttf, 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), sz
            )
        return fonts[sz, bold]

    W, M = 2400, 70
    sh = Image.new('RGBA', (W, 6400), '#ffffff')
    d = ImageDraw.Draw(sh)
    GREY, LINE = '#5f646b', '#d9dce0'

    def text(x, y, s, sz=22, col=GREY, bold=False, anchor='la'):
        d.text((x, y), s, font=font(sz, bold), fill=col, anchor=anchor)

    def panel(x, y, w, h, bg, border=LINE):
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=bg, outline=border)

    def place(img, x, y):
        sh.alpha_composite(img, (int(round(x)), int(round(y))))

    def centre(img, x, y, w, h):
        place(img, x + (w - img.size[0]) / 2, y + (h - img.size[1]) / 2)

    def heading(y, num, s, sub=''):
        d.line([M, y, W - M, y], fill=LINE, width=2)
        text(M, y + 22, num, 34, RED, True)
        text(M + 50, y + 22, s, 34, INK, True)
        if sub:
            text(M + 50, y + 70, sub, 21)
        return y + (118 if sub else 86)

    def logo(key, dark, width):
        return raster(logos[key, dark], width)

    y = M
    text(M, y, 'levisim', 60, INK, True)
    text(M + 262, y + 22, 'official logo and favicon', 36, GREY)
    text(W - M, y + 30, 'design sheet \u00b7 small-size panels are actual pixels: view at 100 %', 21, GREY, anchor='ra')
    y += 110

    # 1 official logo
    y = heading(
        y,
        '1',
        'Official logo  |levisim\u2588\u27e9',
        'The chosen wordmark (DejaVu Sans Mono Bold, focus-v, sphere i-dots, block cursor), unchanged, inside a '
        'thin grey ket; the cursor sits inside the ket.',
    )
    pw, ph = (W - 2 * M - 40) // 2, 350
    for k, (dark, bg, lab) in enumerate(
        (
            (False, '#ffffff', 'levisim_logo_light  \u00b7  for light backgrounds'),
            (True, NIGHT, 'levisim_logo_dark  \u00b7  for dark backgrounds (ink #eceef1)'),
        )
    ):
        x = M + k * (pw + 40)
        panel(x, y, pw, ph, bg)
        centre(logo('official', dark, 1000), x, y, pw, ph)
        text(x, y + ph + 12, lab, 21)
    y += ph + 70

    # 2 ket alternatives
    y = heading(
        y,
        '2',
        'Ket alternatives',
        f'Same word, six brackets. {OFFICIAL_KET} is official: still quiet at '
        'full size, but it does not thin out at README and sidebar widths the way the hairline A does.',
    )
    pw, ph = (W - 2 * M - 2 * 30) // 3, 210
    for k, name in enumerate('ABCDEF'):
        x, yy = M + (k % 3) * (pw + 30), y + (k // 3) * (ph + 60)
        off = name == OFFICIAL_KET
        panel(x, yy, pw, ph, '#f6f7f8', RED if off else LINE)
        centre(logo(name, False, 620), x, yy, pw, ph)
        text(x, yy + ph + 10, name, 22, RED if off else INK, True)
        text(
            x + 30,
            yy + ph + 10,
            kets[name]['label'] + ('   \u2014   OFFICIAL' if off else ''),
            21,
            RED if off else GREY,
        )
    y += 2 * (ph + 60) + 20

    # 3 real sizes
    y = heading(
        y,
        '3',
        'At real sizes',
        'README header at 720 px wide (horizontal crop, no margins), and the Sphinx '
        'furo sidebar, where the logo is shown about 200 px wide.',
    )
    pw = 800
    lg = [logo('horizontal', False, 720), logo('horizontal', True, 720)]
    ph = lg[0].size[1] + 70
    for k, (bg, lab) in enumerate(
        (
            ('#ffffff', 'README on GitHub light (#ffffff), 720 px'),
            ('#0d1117', 'README on GitHub dark (#0d1117), 720 px'),
        )
    ):
        x = M + k * (pw + 40)
        panel(x, y, pw, ph, bg)
        centre(lg[k], x, y, pw, ph)
        text(x, y + ph + 10, lab, 21)
    tx = M + 2 * (pw + 40) + 10
    for k, s in enumerate(
        (
            'Ket stroke at 720 px:',
            f'   official {OFFICIAL_KET}: {kets[OFFICIAL_KET]["lw"] * 720 / lg_em(G, kets[OFFICIAL_KET]):.1f} px',
            'Ket stroke at 200 px:',
            f'   official {OFFICIAL_KET}: {kets[OFFICIAL_KET]["lw"] * 200 / lg_em(G, kets[OFFICIAL_KET]):.1f} px',
            f'   sidebar variant: {kets["sidebar"]["lw"] * 200 / lg_em(G, kets["sidebar"]):.1f} px',
        )
    ):
        text(tx, y + 8 + 34 * k, s, 21)
    y += ph + 70
    cw = (W - 2 * M - 40) // 2
    for row, (dark, sbg, fg, bar) in enumerate(
        ((False, '#f8f9fb', '#5a5c63', '#e4e6ea'), (True, '#1a1c1e', '#9a9da3', '#2b2e33'))
    ):
        for col, key in enumerate(('horizontal', 'sidebar')):
            x = M + col * (cw + 40)
            panel(x, y, 240, 250, sbg)
            im = logo(key, dark, 200)
            place(im, x + 20, y + 22)
            yy = y + 22 + im.size[1] + 18
            d.rounded_rectangle([x + 16, yy, x + 223, yy + 30], 4, fill=None, outline=bar, width=1)
            text(x + 28, yy + 6, 'Search', 14, fg)
            for j, wbar in enumerate((120, 150, 96, 136)):
                d.rounded_rectangle([x + 20, yy + 50 + 24 * j, x + 20 + wbar, yy + 58 + 24 * j], 4, fill=bar)
            zx = x + 270
            panel(zx, y, cw - 270, 250, sbg)
            centre(im.resize((im.size[0] * 4, im.size[1] * 4), Image.NEAREST), zx, y, cw - 270, 250)
            lab = (
                ('official ket' if key == 'horizontal' else 'sidebar variant: heavier ket')
                + (', furo dark' if dark else ', furo light')
                + '  \u00b7  200 px actual, and \u00d74'
            )
            text(x, y + 260, lab, 21)
        y += 250 + 60
    y += 10

    # 4 favicon
    free, tile = favs[:2]
    y = heading(
        y,
        '4',
        'Favicon: the v of the logo',
        'A  free-standing v (official): the red focusing cone with the '
        'sphere at its waist, on a transparent ground.   B  the same v on the dark anodised tile (runner-up).',
    )
    pw = (W - 2 * M - 3 * 30) // 4
    for k, (svgs, bg, lab, off) in enumerate(
        (
            (free, '#ffffff', 'A  free-standing v  \u2014  OFFICIAL  \u00b7  icon-512.png', True),
            (free, '#202124', 'A  on a dark ground', True),
            (tile, '#ffffff', 'B  v on anodised tile  \u2014  runner-up  \u00b7  512 px', False),
            (tile, '#202124', 'B  on a dark ground', False),
        )
    ):
        x = M + k * (pw + 30)
        panel(x, y, pw, pw, bg, RED if off else LINE)
        centre(fav_png(svgs, 512), x, y, pw, pw)
        text(x, y + pw + 10, lab, 21, RED if off else GREY)
    y += pw + 70
    text(
        M,
        y,
        'Actual pixels on four browser tab backgrounds: 48, 32 and 16 px; then 16 px \u00d78 and 32 px \u00d74. '
        'Small sizes are separate hand-tuned drawings (wider cone, bigger sphere with a darker edge, no soft light):',
        21,
    )
    text(
        M,
        y + 30,
        'favicon-16.png is one drawing; favicon.svg = favicon-32.png (and the 48 px of the .ico) is another; '
        'the 512 px drawing above is used for 192 and 512 px and for the apple-touch icon.',
        21,
    )
    y += 76
    lab_w, cw, chh = 230, (W - 2 * M - 230) // 4, 150
    for i, bg in enumerate(TABS):
        text(M + lab_w + i * cw + 6, y, bg + ('  light tab' if i < 2 else '  dark tab'), 19)
    y += 30
    for j, (svgs, lab, off) in enumerate(((free, 'A  free-standing', True), (tile, 'B  tile', False))):
        text(M, y + 50, lab, 22, RED if off else INK, True)
        text(M, y + 82, 'official' if off else 'runner-up', 20, RED if off else GREY)
        for i, bg in enumerate(TABS):
            x = M + lab_w + i * cw
            panel(x, y, cw - 10, chh, bg, bg)
            xx = x + 18
            for s in (48, 32, 16):
                place(fav_png(svgs, s), xx, y + (chh - s) // 2)
                xx += s + 18
            xx += 8
            place(fav_png(svgs, 16).resize((128, 128), Image.NEAREST), xx, y + 11)
            place(fav_png(svgs, 32).resize((128, 128), Image.NEAREST), xx + 144, y + 11)
        y += chh + 12
    y += 30
    text(M, y, 'Mock browser tab strips (actual pixels at 1x, and the same strip as a HiDPI screen draws it, 2x).', 21)
    y += 44
    mw = (W - 2 * M - 40) // 2
    for svgs, lab, off in ((free, 'A  free-standing v (official)', True), (tile, 'B  tile (runner-up)', False)):
        for k, dark in enumerate((False, True)):
            place(tab_mock(svgs, dark, 1, mw, font), M + k * (mw + 40), y)
        text(M, y + 92, lab + '  \u00b7  1x', 21, RED if off else GREY)
        y += 92 + 50
    for k, dark in enumerate((False, True)):
        place(tab_mock(free, dark, 2, mw, font), M + k * (mw + 40), y)
    text(M, y + 174, 'A  free-standing v (official)  \u00b7  2x (HiDPI)', 21, RED)
    y += 174 + 60
    touch_img = raster(favs[2], 180, 180)
    mask = Image.new('L', (180, 180), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, 179, 179], 40, fill=255)
    rounded = touch_img.copy()
    rounded.putalpha(mask)
    cells = (
        (rounded, '#e9ebee', 'apple-touch-icon.png', '180 px, as iOS masks it'),
        (touch_img, '#e9ebee', 'apple-touch-icon.png', 'as stored (opaque)'),
        (fav_png(free, 192), '#ffffff', 'icon-192.png', 'on white'),
        (fav_png(free, 192), '#202124', 'icon-192.png', 'on a dark ground'),
        (raster(free[32], 192, 192), '#ffffff', 'favicon.svg enlarged', 'to 192 px, on white'),
        (raster(free[32], 192, 192), '#202124', 'favicon.svg enlarged', 'to 192 px, on dark'),
    )
    for k, (img, bg, l1, l2) in enumerate(cells):
        x = M + k * 300
        panel(x, y, 230, 230, bg)
        centre(img, x, y, 230, 230)
        text(x, y + 240, l1, 20)
        text(x, y + 266, l2, 20)
    y += 230 + 100

    # palette
    d.line([M, y, W - M, y], fill=LINE, width=2)
    y += 24
    x = M
    for name, c in (
        ('ink', INK),
        ('ink on dark', SNOW),
        ('laser', RED),
        ('cone top', V_TOP),
        ('glass', '#dfe6ec'),
        ('ket grey', BRACKET),
        ('anodised', ANOD_DARK),
        ('anodised lit', ANOD_LIT),
        ('dark ground', NIGHT),
    ):
        d.rounded_rectangle([x, y, x + 44, y + 44], 6, fill=c, outline=LINE)
        text(x + 54, y + 1, name, 19, INK)
        text(x + 54, y + 24, c, 17)
        x += 250
    y += 70
    text(
        M,
        y,
        'Font: DejaVu Sans Mono Bold (free Bitstream Vera / DejaVu licence), converted to outlines. '
        'All files are drawn by make_brand_assets.py (matplotlib + pillow + cairosvg).',
        20,
    )
    y += 30 + M
    sh.crop((0, 0, W, y)).convert('RGB').save(path, optimize=True)


def lg_em(G, K):
    """Width in em of the horizontal logo crop (the one that is scaled to a given pixel width)."""
    v = crop(logo_extent(G, K, glow=True), PAD_TIGHT)
    return (v[2] - v[0]) / PPE


def tab_mock(svgs, dark, s, width, font):
    """A browser tab strip `width` device pixels wide at device-pixel ratio s, with the favicon in an active
    and an inactive tab (frame / active-tab colours from TABS)."""
    from PIL import Image, ImageDraw

    frame, active = ('#202124', '#35363a') if dark else ('#f1f3f4', '#ffffff')
    fg, fg2 = ('#e3e3e3', '#aeb1b6') if dark else ('#1f1f1f', '#5f6368')
    im = Image.new('RGBA', (width, 82 * s), frame)
    d = ImageDraw.Draw(im)
    icon = fav_png(svgs, 16 * s)
    d.rectangle([0, 42 * s, width, 82 * s], fill=active)
    tabs = [(10, 236, 'levisim documentation', False), (254, 330, 'levisim \u2014 Interactive 3D Optical Labs', True)]
    for x, w, title, act in tabs:
        if act:
            d.rounded_rectangle([x * s, 8 * s, (x + w) * s, 50 * s], 9 * s, fill=active)
        bg = active if act else frame
        layer = Image.new('RGBA', ((w - 60) * s, 34 * s), bg)
        ImageDraw.Draw(layer).text((0, 17 * s), title, font=font(12 * s), fill=fg if act else fg2, anchor='lm')
        im.paste(layer, ((x + 38) * s, 8 * s))
        im.alpha_composite(icon, ((x + 13) * s, 17 * s))
        d.text(((x + w - 16) * s, 25 * s), '\u00d7', font=font(14 * s), fill=fg2, anchor='mm')
    d.rectangle([0, 42 * s, width, 82 * s], fill=active)
    d.text((22 * s, 62 * s), '\u2190', font=font(16 * s), fill=fg2, anchor='mm')
    d.text((54 * s, 62 * s), '\u2192', font=font(16 * s), fill=fg2, anchor='mm')
    d.rounded_rectangle([84 * s, 48 * s, width - 20 * s, 76 * s], 14 * s, fill=frame)
    d.text((104 * s, 62 * s), 'julianiacoponi.github.io/levisim/labs/', font=font(13 * s), fill=fg, anchor='lm')
    return im


# ------------------------------------------------------------------ build everything
PAD = 0.16  # em of margin around the padded official logo (soft light included in the box)
PAD_TIGHT = 0.04  # em of margin of the horizontal (README / sidebar) crops

README = """# levisim brand assets

The official logo of levisim is the ident wordmark inside a ket, `|levisim\u2588\u27e9`; the favicon is the `v` of that
logo: the red focusing tweezer cone with a silica sphere at its waist.

All files here are drawn by `make_brand_assets.py` (`python make_brand_assets.py --kit DIR`; it needs matplotlib,
pillow and cairosvg and nothing else, and its output is deterministic). Do not edit the files by hand.

## Logo (`logo/`)

| file | use |
|---|---|
| `levisim_logo_light.svg`, `.png` (1600 px), `@2x.png` (3200 px) | official logo for light backgrounds, transparent, padded |
| `levisim_logo_dark.svg`, `.png`, `@2x.png` | official logo for dark backgrounds (ink #eceef1), transparent, padded |
| `levisim_logo_horizontal_light.svg`, `_dark.svg`, `.png` (1440 px) | same logo cropped with no margins: README header |
| `levisim_logo_sidebar_light.svg`, `_dark.svg`, `.png` (400 px) | variant with a heavier ket (0.050 em instead of 0.034 em) for the ~200 px wide Sphinx furo sidebar (`light_logo` / `dark_logo`) |
| `levisim_logo_1280x720.png`, `.svg` | light logo on white in the 1280 x 720 ident frame; the word is exactly where the ident animation lands |
| `../logo_geometry.json` | glyph boxes, ket polylines, stroke widths, cursor box, sphere centres and radii, colours; in frame pixels and in em |

The SVGs are hand-clean: letters as outlines (no font needed), linear and radial gradients for the cone, the
beam, the halos and the spheres, no filters and no embedded rasters, so browsers, librsvg and cairosvg draw them
alike. Their user space is the pixel frame of the 1280 x 720 ident frame (the viewBox is a crop of it), so
coordinates in `logo_geometry.json` can be used in the SVGs directly.

The PNGs are rasterised from the SVGs with cairosvg, with one refinement: the beam through the focus is seven
stacked faint layers, which an 8-bit rasteriser rounds one by one (a slight cream tint in the faint ends), so
the generator evaluates the same seven layers in floating point and composites them once.

The word (glyph positions, cone, spheres, cursor) is geometrically identical to `ident5_final_logo_dejavu`.
The ket is a 0.034 em grey stroke (#8a9098 on light, #7d838b on dark), 1.08 em tall, centred on the middle of the
x-height, 0.20 em from the ink; the chevron is 0.17 em deep.

## Favicon (`favicon/`)

| file | use |
|---|---|
| `favicon.svg` | any size; `<link rel="icon" type="image/svg+xml" href="favicon.svg">` |
| `favicon.ico` | 16, 32 and 48 px in one file, for browsers without SVG favicons |
| `favicon-16.png`, `favicon-32.png` | hand-tuned small sizes (wider cone, bigger sphere with a darker edge, no soft light) |
| `apple-touch-icon.png` | 180 px, opaque anodised ground (iOS rounds the corners itself) |
| `icon-192.png`, `icon-512.png` | large icons, transparent, with the soft light of the logo |
| `alt/` | runner-up: the same v on a dark anodised rounded tile (`favicon-tile.svg`, 16 / 32 / 512 px PNG) |

The free-standing v is official because it stays legible at 16 px on light (#ffffff, #f1f3f4) and dark
(#35363a, #202124) tab strips, where it is about 14 px wide; on the tile the v has to shrink to about 11 px, and
the tile itself disappears on dark tab strips.

## Font and licence

The letters are DejaVu Sans Mono Bold, taken from the copy that ships with matplotlib and converted to outlines.
DejaVu is free to use, embed and modify under the Bitstream Vera / DejaVu fonts licence
(https://dejavu-fonts.github.io/License.html); no font file is distributed with these assets.
Palette: ink #2a2d32 (on dark #eceef1), laser #e8452c, anodised #3b3f45 / #55595f, glass #dfe6ec, dark ground #1d2024.

## Other files

`design_sheet.png` shows the logo, the ket alternatives, the logo at README and sidebar widths, and the favicon
options at real sizes. `make_brand_assets.py` is the generator.
"""


def save_png(img, path):
    img.save(path, optimize=True)


# ------------------------------------------------------------------ the files tracked in the repository
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
SITE_DIR = REPO / 'docs' / '_static' / 'brand'  # canonical files: documentation site, README, PyPI page
WEB_DIR = REPO / 'levisim' / 'web' / 'static'  # what `levisim-labs` serves; shipped in its wheel
GEOMETRY_JSON = HERE / 'logo_geometry.json'  # where the ident animation reads the logo's geometry
# canonical file in SITE_DIR -> its copy under WEB_DIR (kept byte-identical; tests/test_brand.py checks)
WEB_COPIES = {
    'favicon.svg': 'favicon.svg',
    'favicon.ico': 'favicon.ico',
    'apple-touch-icon.png': 'apple-touch-icon.png',
    'levisim_logo_light.svg': 'brand/levisim_logo_light.svg',
    'levisim_logo_dark.svg': 'brand/levisim_logo_dark.svg',
}
PYPI_LOGO_WIDTH = 1200  # px; PyPI does not render SVG, so its page shows this PNG (at about half the width)
SVG_TOLERANCE = 0.02  # user units; coordinates are written to 0.01


def logo_views(G, kets):
    """The crops (frame pixels) of the logo files"""
    K, KS = kets[OFFICIAL_KET], kets['sidebar']
    return {
        'levisim_logo': crop(logo_extent(G, K), PAD),
        'levisim_logo_horizontal': crop(logo_extent(G, K), PAD_TIGHT),
        'levisim_logo_sidebar': crop(logo_extent(G, KS), PAD_TIGHT),
        'levisim_logo_1280x720': (0, 0) + FRAME,
    }


def repo_drawings():
    """Everything the tracked files are made from: the SVGs by file name, the apple-touch drawing, the favicon
    drawings by size, and the geometry record (matplotlib only; nothing is rasterised here)"""
    f = Font()
    G = word_geometry(f)
    kets = {k: ket_geometry(f, G, k) for k in KETS}
    views = logo_views(G, kets)
    svgs = {}
    for dark in (False, True):
        tag = 'dark' if dark else 'light'
        svgs[f'levisim_logo_{tag}.svg'] = logo_svg(G, kets[OFFICIAL_KET], dark, views['levisim_logo'])
        svgs[f'levisim_logo_sidebar_{tag}.svg'] = logo_svg(G, kets['sidebar'], dark, views['levisim_logo_sidebar'])
    free, _, touch = favicons(f)
    svgs['favicon.svg'] = free[32]
    geometry = json.dumps(geometry_json(f, G, kets, views), indent=1, ensure_ascii=False) + '\n'
    return svgs, touch, free, geometry


def write_repo_files():
    """Rewrites the tracked brand files: SITE_DIR, their copies under WEB_DIR, and logo_geometry.json"""
    svgs, touch, free, geometry = repo_drawings()
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    for name, svg in svgs.items():
        (SITE_DIR / name).write_text(svg, encoding='utf-8', newline='\n')
    raster(svgs['levisim_logo_light.svg'], PYPI_LOGO_WIDTH).save(SITE_DIR / 'levisim_logo_light.png', optimize=True)
    i16, i32, i48 = fav_png(free, 16), fav_png(free, 32), fav_png(free, 48)
    i48.save(SITE_DIR / 'favicon.ico', format='ICO', sizes=[(16, 16), (32, 32), (48, 48)], append_images=[i16, i32])
    raster(touch, 180, 180).convert('RGB').save(SITE_DIR / 'apple-touch-icon.png', optimize=True)
    GEOMETRY_JSON.write_text(geometry, encoding='utf-8', newline='\n')
    for name, copy in WEB_COPIES.items():
        (WEB_DIR / copy).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SITE_DIR / name, WEB_DIR / copy)
    return sorted(
        str(p.relative_to(REPO))
        for p in [*SITE_DIR.iterdir(), *(WEB_DIR / c for c in WEB_COPIES.values()), GEOMETRY_JSON]
    )


_NUMBER = re.compile(r'-?\d+(?:\.\d+)?')


def same_drawing(a, b, tolerance=SVG_TOLERANCE):
    """True if two SVG texts have the same markup and their numbers agree to within `tolerance`"""
    if _NUMBER.sub('#', a) != _NUMBER.sub('#', b):
        return False
    return all(abs(float(x) - float(y)) <= tolerance for x, y in zip(_NUMBER.findall(a), _NUMBER.findall(b)))


def check_repo_files():
    """
    Lists what is wrong with the tracked brand files (an empty list if nothing is)

    A tracked SVG must be the drawing this script writes (same markup, numbers to within SVG_TOLERANCE, so a
    different matplotlib build may round a coordinate differently), and every copy under WEB_DIR must be
    byte-identical to its canonical file. The PNG and ICO files are not re-rendered: that needs cairosvg, and
    their bytes depend on its version.
    """
    problems = []
    svgs = repo_drawings()[0]
    for name, svg in svgs.items():
        path = SITE_DIR / name
        if not path.is_file():
            problems.append(f'{path.relative_to(REPO)} is missing')
        elif not same_drawing(path.read_text(encoding='utf-8'), svg):
            problems.append(f'{path.relative_to(REPO)} is not what docs/brand/make_brand_assets.py draws')
    for name, copy in WEB_COPIES.items():
        source, target = SITE_DIR / name, WEB_DIR / copy
        if not source.is_file() or not target.is_file():
            problems.append(f'{(target if source.is_file() else source).relative_to(REPO)} is missing')
        elif source.read_bytes() != target.read_bytes():
            problems.append(f'{target.relative_to(REPO)} differs from {source.relative_to(REPO)}')
    return problems


def build_kit(out='levisim_brand_assets', sheet=True, reference=None):
    """Writes the full kit into `out` and zips it: every logo and favicon size, the alternatives, the design sheet"""
    from PIL import Image

    f = Font()
    G = word_geometry(f)
    kets = {k: ket_geometry(f, G, k) for k in KETS}
    K, KS = kets[OFFICIAL_KET], kets['sidebar']
    for sub in ('logo', 'favicon', os.path.join('favicon', 'alt')):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    files = []

    def write(rel, data):
        p = os.path.join(out, rel)
        if isinstance(data, str):
            with open(p, 'w', encoding='utf-8', newline='\n') as fh:
                fh.write(data)
        elif isinstance(data, bytes):
            with open(p, 'wb') as fh:
                fh.write(data)
        else:
            save_png(data, p)
        files.append(rel)
        return p

    # ---- logo
    views = logo_views(G, kets)
    logos = {}
    for dark in (False, True):
        tag = 'dark' if dark else 'light'
        logos['official', dark] = logo_svg(G, K, dark, views['levisim_logo'])
        logos['horizontal', dark] = logo_svg(G, K, dark, views['levisim_logo_horizontal'])
        logos['sidebar', dark] = logo_svg(G, KS, dark, views['levisim_logo_sidebar'])
        write(f'logo/levisim_logo_{tag}.svg', logos['official', dark])
        write(f'logo/levisim_logo_{tag}.png', raster(logos['official', dark], 1600))
        write(f'logo/levisim_logo_{tag}@2x.png', raster(logos['official', dark], 3200))
        write(f'logo/levisim_logo_horizontal_{tag}.svg', logos['horizontal', dark])
        write(f'logo/levisim_logo_horizontal_{tag}.png', raster(logos['horizontal', dark], 1440))
        write(f'logo/levisim_logo_sidebar_{tag}.svg', logos['sidebar', dark])
        write(f'logo/levisim_logo_sidebar_{tag}.png', raster(logos['sidebar', dark], 400))
    for name in 'ABCDEF':
        logos[name, False] = logo_svg(G, kets[name], False, crop(logo_extent(G, kets[name]), 0.06))
    framed = logo_svg(G, K, False, views['levisim_logo_1280x720'], bg='#ffffff')
    write('logo/levisim_logo_1280x720.svg', framed)
    write('logo/levisim_logo_1280x720.png', raster(framed, 1280).convert('RGB'))
    write('logo_geometry.json', json.dumps(geometry_json(f, G, kets, views), indent=1, ensure_ascii=False) + '\n')

    # ---- favicon
    free, tile, touch = favicons(f)
    write('favicon/favicon.svg', free[32])
    i16, i32, i48 = fav_png(free, 16), fav_png(free, 32), fav_png(free, 48)
    write('favicon/favicon-16.png', i16)
    write('favicon/favicon-32.png', i32)
    buf = io.BytesIO()
    i48.save(buf, format='ICO', sizes=[(16, 16), (32, 32), (48, 48)], append_images=[i16, i32])
    write('favicon/favicon.ico', buf.getvalue())
    write('favicon/apple-touch-icon.png', raster(touch, 180, 180).convert('RGB'))
    write('favicon/icon-192.png', fav_png(free, 192))
    write('favicon/icon-512.png', fav_png(free, 512))
    write('favicon/alt/favicon-tile.svg', tile['large'])
    for s in (16, 32, 512):
        write(f'favicon/alt/favicon-tile-{s}.png', fav_png(tile, s))

    # ---- check against the matplotlib PNG the ident lands on
    check = None
    if reference:
        ref = np.asarray(Image.open(reference).convert('RGB'), int)
        word = logo_svg(G, None, False, bg='#ffffff')
        check = {}
        for name, img in (
            ('svg_by_cairosvg', _cairo(str(word), 1280, None)),
            ('png_export', np.asarray(raster(word, 1280), float) / 255),
        ):
            dd = np.abs(np.round(img[..., :3] * 255) - ref).max(-1)
            check[name] = dict(
                mean_abs_diff=round(float(dd.mean()), 4),
                max_abs_diff=int(dd.max()),
                fraction_over_16=round(float((dd > 16).mean()), 5),
            )
        print('word without ket at 1280 x 720 against', reference, check)

    if sheet:
        design_sheet(f, G, kets, logos, (free, tile, touch), os.path.join(out, 'design_sheet.png'))
        files.append('design_sheet.png')
    write('README.md', README)
    with open(os.path.abspath(__file__), 'rb') as fh:
        write('make_brand_assets.py', fh.read())
    zpath = out.rstrip('/\\') + '.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for rel in sorted(files):
            zi = zipfile.ZipInfo('levisim_brand_assets/' + rel.replace(os.sep, '/'), date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            with open(os.path.join(out, rel), 'rb') as fh:
                z.writestr(zi, fh.read())
    return dict(out=out, zip=zpath, files=sorted(files), check=check)


def main(argv=None):
    """Command line: no argument rewrites the tracked files, --check verifies them, --kit DIR writes the full kit"""
    args = sys.argv[1:] if argv is None else list(argv)
    if '--check' in args:
        problems = check_repo_files()
        for problem in problems:
            print(problem)
        if problems:
            print('Regenerate them with: python docs/brand/make_brand_assets.py')
            return 1
        print('The tracked brand files are up to date.')
        return 0
    if '--kit' in args:
        res = build_kit(
            out=args[args.index('--kit') + 1],
            sheet='--no-sheet' not in args,
            reference=args[args.index('--reference') + 1] if '--reference' in args else None,
        )
        print(f'{len(res["files"])} files in {res["out"]}/ and {res["zip"]}')
        return 0
    if args:
        print(__doc__)
        return 2
    for path in write_repo_files():
        print(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
