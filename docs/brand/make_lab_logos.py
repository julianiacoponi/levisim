#!/usr/bin/env python3
"""
Draws the logos of levisim's web pages in the style of levisim's own: ``|levilabs>`` for the web labs, in the
spectrum of the landing page's "six different ways" (one colour per lab), ``|levirotor>`` for the page of
scenes in geometric algebra, in orange, and their favicons (the focus-v alone, in the same colours).

Usage (from the repo root)::

    python docs/brand/make_lab_logos.py               # levisim/web/static/brand/ and docs/ga/brand/
    python docs/brand/make_lab_logos.py --names DIR    # the name candidates for the GA page, light and dark

The letters, ket, pearls and beam are levisim's (docs/brand/make_brand_assets.py); only the laser's colour
changes. The rainbow runs up the v and its beam from the focus, rose to violet; the cursor carries it across.
"""

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_brand_assets as B  # noqa: E402

# the landing page's spectrum: linear-gradient(90deg, #f43f5e, #f59e0b 30%, #10b981 55%, #38bdf8 75%, #a855f7)
SPECTRUM = [(0.0, '#f43f5e'), (0.3, '#f59e0b'), (0.55, '#10b981'), (0.75, '#38bdf8'), (1.0, '#a855f7')]
ORANGE = '#f97316'
ORANGE_TOP, ORANGE_TOP_DARK = '#fdba74', '#fb923c'
SENTINEL = '#e8452c'
GA_NAME = 'levirotor'
GA_CANDIDATES = {
    'levirotor': 'a rotor, R = exp(-B θ/2), is how geometric algebra turns things; and rotor reads both ways',
    'levispin': 'rotors are spinors: the even algebra that turns a beam or a bead',
    'levigrade': 'grades (scalar, vector, bivector, trivector) are the bones of the algebra',
    'leviwedge': 'the wedge, a ∧ b, the product that makes planes and volumes',
}


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def spectrum(t, stops=SPECTRUM):
    t = min(1.0, max(0.0, t))
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            a, b = _hex(c0), _hex(c1)
            return '#' + ''.join(f'{round(x + (y - x) * u):02x}' for x, y in zip(a, b))
    return stops[-1][1]


def _restop(grad, colour_at):
    """Recolours every <stop> of a gradient's markup by its offset (opacities kept)."""
    def one(m):
        tag = m.group(0)
        off = float(re.search(r'offset="([^"]+)"', tag).group(1))
        return re.sub(r'stop-color="#[0-9a-fA-F]{6}"', f'stop-color="{colour_at(off)}"', tag)
    return re.sub(r'<stop [^>]*/>', one, grad)


def rainbow(svg, prefix='lv'):
    """levisim's red laser made into the labs' spectrum: up the cone and the beam, across the cursor."""
    def regrad(gid, colour_at):
        nonlocal svg
        pat = re.compile(rf'<(linear|radial)Gradient id="{gid}"[^>]*>.*?</\1Gradient>', re.S)
        svg = pat.sub(lambda m: _restop(m.group(0), colour_at), svg, count=1)

    regrad(f'{prefix}-cone', spectrum)
    regrad(f'{prefix}-beam', lambda t: spectrum(t))
    regrad(f'{prefix}-glow', lambda t: '#f43f5e')      # the focus glows in the colour of the cone's tip
    regrad(f'{prefix}-halo', lambda t: '#38bdf8')      # the i's pearls in the cool end
    m = re.search(r'<rect id="cursor" x="([^"]+)" y="[^"]+" width="([^"]+)"', svg)
    if m:
        x0, w = float(m.group(1)), float(m.group(2))
        stops = ''.join(f'<stop offset="{t}" stop-color="{c}"/>' for t, c in SPECTRUM)
        grad = (f'<linearGradient id="{prefix}-cursor" gradientUnits="userSpaceOnUse" x1="{x0:.2f}" y1="0" '
                f'x2="{x0 + w:.2f}" y2="0">{stops}</linearGradient>')
        svg = svg.replace('</defs>', grad + '</defs>', 1)
        svg = re.sub(r'(<rect id="cursor"[^>]*fill=")#[0-9a-fA-F]{6}"', rf'\1url(#{prefix}-cursor)"', svg)
    return svg


def tinted(colour, top, top_dark):
    """Context: levisim's drawing code with its laser in another colour."""
    class Tint:
        def __enter__(self):
            self.keep = (B.RED, B.V_TOP, B.V_TOP_DARK)
            B.RED, B.V_TOP, B.V_TOP_DARK = colour, top, top_dark

        def __exit__(self, *exc):
            B.RED, B.V_TOP, B.V_TOP_DARK = self.keep
    return Tint()


def wordmark(word, dark, title):
    """`word` (dotless i's: the dots are pearls) in levisim's ket and style, its v at glyph index 2."""
    keep = B.WORD
    B.WORD = word
    try:
        f = B.Font()
        G = B.word_geometry(f)
        K = B.ket_geometry(f, G, B.OFFICIAL_KET)
        view = B.crop(B.logo_extent(G, K), B.PAD_TIGHT)
        return str(B.logo_svg(G, K, dark=dark, view=view, title=title))
    finally:
        B.WORD = keep


def levilabs_svg(dark=False):
    return rainbow(wordmark('levılabs', dark, 'levilabs'))


def ga_svg(name=GA_NAME, dark=False):
    with tinted(ORANGE, ORANGE_TOP, ORANGE_TOP_DARK):
        return wordmark(name.replace('i', 'ı'), dark, name)


def favicon(theme):
    """The focus-v alone, as levisim's official 32 px favicon, in the labs' spectrum or in orange."""
    f = B.Font()
    with tinted(ORANGE, ORANGE_TOP, ORANGE_TOP_DARK):
        svg = str(B.favicon_svg(f, 32, top=2, height=25.5, width=26, r=5.5, cy=24.5, v_top=ORANGE_TOP,
                                rim=B.FAV_RIM, rim_w=1.1))
    return svg if theme == 'orange' else rainbow(svg, prefix='fv')


def write_ico(svg, path):
    """16, 32 and 48 px in one .ico, for browsers without SVG favicons (needs cairosvg)."""
    imgs = [B.raster(svg, k, k) for k in (16, 32, 48)]
    imgs[2].save(path, format='ICO', sizes=[(16, 16), (32, 32), (48, 48)], append_images=imgs[:2])


def main(argv):
    root = pathlib.Path(__file__).resolve().parents[2]
    if '--names' in argv:
        out = pathlib.Path(argv[argv.index('--names') + 1])
        out.mkdir(parents=True, exist_ok=True)
        for name in GA_CANDIDATES:
            for dark in (False, True):
                (out / f'{name}_logo_{"dark" if dark else "light"}.svg').write_text(ga_svg(name, dark))
        return
    brand = root / 'levisim' / 'web' / 'static' / 'brand'
    ga = root / 'docs' / 'ga' / 'brand'
    ga.mkdir(parents=True, exist_ok=True)
    for dark in (False, True):
        tone = 'dark' if dark else 'light'
        (brand / f'levilabs_logo_{tone}.svg').write_text(levilabs_svg(dark))
        (ga / f'{GA_NAME}_logo_{tone}.svg').write_text(ga_svg(GA_NAME, dark))
    (brand / 'levilabs_favicon.svg').write_text(favicon('rainbow'))
    (ga / f'{GA_NAME}_favicon.svg').write_text(favicon('orange'))
    try:
        write_ico(favicon('rainbow'), brand / 'levilabs_favicon.ico')
        write_ico(favicon('orange'), ga / f'{GA_NAME}_favicon.ico')
    except ImportError:
        print('cairosvg is not installed: the .ico files were not written')


if __name__ == '__main__':
    main(sys.argv[1:])
