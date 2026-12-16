#!/usr/bin/env python3
"""
Draws the levibots logo, ``|levibots>``, in the style of levisim's: the same font (DejaVu Sans Mono Bold,
from its glyph outlines), the same ket, the focus-v with its trapped pearl at the x-height (no taller than
the other letters), the pearl dots of the i, and the cursor; its 'o' is a robot's head. Its laser is in the
labs' spectrum (docs/brand/make_lab_logos.py), as the levibots live in the labs.

Usage (from the repo root)::

    python docs/brand/make_levibots_logo.py            # levisim/web/static/brand/levibots_logo_{light,dark}.svg
    python docs/brand/make_levibots_logo.py --heads DIR  # the 'o' head variants A-D, light and dark, in DIR

Builds on docs/brand/make_brand_assets.py, so the two logos share every number.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_brand_assets as B  # noqa: E402
import make_lab_logos as L  # noqa: E402

B.WORD = 'levıbots'
EYE = '#38e1ff'      # cyan LED eyes, as on the robots
LED = '#ff4d6d'      # the antenna's LED
VISOR = '#0d1522'
HEAD_DEFAULT = 'B'
HEADS = {
    'A': 'the o itself, with two LED eyes and an antenna',
    'B': 'a rounded visor head, eyes in a dark visor',
    'C': 'the o with one pearl eye (a trapped bead) and side bolts',
    'D': 'a square-jawed head with a grille and a single antenna',
}


def head_svg(f, G, style, dark):
    """The robot head in place of the 'o', inside the o's box (em: pen .. pen + adv, 0 .. x-height); its
    antenna stops at the ascender height, so nothing rises above the l, b and t."""
    g = next(g for g in G['glyphs'] if g['ch'] == 'o')
    e = g['path'].get_extents()
    ink = B.SNOW if dark else B.INK
    X, Y, P, n = B.X, B.Y, B.PPE, B.n
    cx, xh, asc = 0.5 * (e.x0 + e.x1), G['xh'], G['asc']
    w = e.x1 - e.x0
    out = []

    def circle(x, y, r, fill):
        out.append(f'<circle cx="{n(X(x))}" cy="{n(Y(y))}" r="{n(P * r)}" fill="{fill}"/>')

    def rect(x0, y0, x1, y1, rr, fill):
        out.append(f'<rect x="{n(X(x0))}" y="{n(Y(y1))}" width="{n(P * (x1 - x0))}" height="{n(P * (y1 - y0))}" '
                   f'rx="{n(P * rr)}" fill="{fill}"/>')

    def antenna(top):
        # a stalk up from the head to an LED whose top is level with the ascenders
        r = 0.055
        out.append(f'<path d="M{n(X(cx))} {n(Y(top))}V{n(Y(asc - r))}" stroke="{ink}" '
                   f'stroke-width="{n(P * 0.045)}" stroke-linecap="round" fill="none"/>')
        circle(cx, asc - r, r, LED)

    if style == 'A':
        out.append(f'<path d="{B.path_d(g["path"])}" fill="{ink}"/>')
        for s in (-1, 1):
            circle(cx + s * 0.085, 0.5 * xh, 0.052, EYE)
        antenna(e.y1 - 0.02)
    elif style == 'B':
        rect(e.x0, e.y0, e.x1, e.y1, 0.16, ink)
        rect(e.x0 + 0.08, 0.5 * xh - 0.1, e.x1 - 0.08, 0.5 * xh + 0.1, 0.1, VISOR)
        for s in (-1, 1):
            circle(cx + s * 0.1, 0.5 * xh, 0.045, EYE)
        antenna(e.y1 - 0.02)
    elif style == 'C':
        out.append(f'<path d="{B.path_d(g["path"])}" fill="{ink}"/>')
        r = 0.62 * f.stem
        out.append(B.sphere_svg(X(cx), Y(0.5 * xh), P * r * 1.05, 'lv-pearl'))
        for s in (-1, 1):
            rect(cx + s * (0.5 * w + 0.02) - 0.035, 0.5 * xh - 0.07, cx + s * (0.5 * w + 0.02) + 0.035, 0.5 * xh + 0.07, 0.02, ink)
        antenna(e.y1 - 0.02)
    elif style == 'D':
        rect(e.x0 + 0.01, e.y0, e.x1 - 0.01, e.y1, 0.06, ink)
        rect(e.x0 + 0.07, 0.5 * xh + 0.0, e.x1 - 0.07, 0.5 * xh + 0.15, 0.04, VISOR)
        for s in (-1, 1):
            circle(cx + s * 0.09, 0.5 * xh + 0.075, 0.04, EYE)
        for k in range(3):
            x = cx + (k - 1) * 0.08
            rect(x - 0.018, 0.07, x + 0.018, 0.17, 0.01, VISOR)
        antenna(e.y1 - 0.02)
    return f'<g id="robot-o">{"".join(out)}</g>'


def levibots_svg(style=HEAD_DEFAULT, dark=False, theme=None):
    theme = theme or L.BOTS_THEME
    f = B.Font()
    G = B.word_geometry(f)
    K = B.ket_geometry(f, G, B.OFFICIAL_KET)
    view = B.crop(B.logo_extent(G, K), B.PAD_TIGHT)
    # the letters without the 'o' (its place goes to the robot's head); the v stays glyph 2
    Gl = dict(G, glyphs=[g for g in G['glyphs'] if g['ch'] != 'o'])
    svg = B.logo_svg(Gl, K, dark=dark, view=view, title='levibots')
    out = str(svg).replace('</svg>', head_svg(f, G, style, dark) + '\n</svg>')
    if theme in L.THEMES:
        return L.themed(out, theme, dark=dark)
    return L.rainbow(out) if theme == 'rainbow' else out


def main(argv):
    root = pathlib.Path(__file__).resolve().parents[2]
    if '--heads' in argv:
        out = pathlib.Path(argv[argv.index('--heads') + 1])
        out.mkdir(parents=True, exist_ok=True)
        for k in HEADS:
            for dark in (False, True):
                (out / f'levibots_head_{k}_{"dark" if dark else "light"}.svg').write_text(levibots_svg(k, dark))
        return
    brand = root / 'levisim' / 'web' / 'static' / 'brand'
    for dark in (False, True):
        (brand / f'levibots_logo_{"dark" if dark else "light"}.svg').write_text(levibots_svg(HEAD_DEFAULT, dark))


if __name__ == '__main__':
    main(sys.argv[1:])
