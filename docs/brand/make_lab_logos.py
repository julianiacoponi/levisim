#!/usr/bin/env python3
"""
Draws the logos of levisim's web pages in the style of levisim's own: ``|levilabs>`` for the web labs, in the
spectrum of the landing page's "six different ways" (one colour per lab), ``|levig∧a>`` for the page of
scenes in geometric algebra (g ∧ a set as mathematics, the v and the wedge in orange), and their favicons (the focus-v alone, in the same colours).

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
GA_NAME = 'levirotor'   # (a candidate name, no longer used)
# the geometric-algebra page's logo, favicons and ident: docs/brand/make_ga_logo.py (|g∧a>)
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


# ------------------------------------------------------------------ themes: smooth, glowing palettes
def _lin(c):
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c):
    c = min(1.0, max(0.0, c))
    return round(255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055))


def _oklab(h):
    r, g, b = (_lin(x) for x in _hex(h))
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _hexlab(L, a, b):
    l, m, s = ((L + 0.3963377774 * a + 0.2158037573 * b) ** 3, (L - 0.1055613458 * a - 0.0638541728 * b) ** 3,
               (L - 0.0894841775 * a - 1.2914855480 * b) ** 3)
    rgb = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
           -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
           -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)
    return '#' + ''.join(f'{_gam(c):02x}' for c in rgb)


def smooth(stops, t, lift=0.0):
    """The palette at t, blended in OKLab (no muddy or sharp seams), lifted towards white by `lift`."""
    t = min(1.0, max(0.0, t))
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            u = u * u * (3 - 2 * u)   # eased: each colour lingers, the change between them is soft
            a, b = _oklab(c0), _oklab(c1)
            L, A, B = (x + (y - x) * u for x, y in zip(a, b))
            return _hexlab(L + (1 - L) * lift, A * (1 - lift), B * (1 - lift))
    return stops[-1][1]


THEMES = {
    # name: palette up the v (bottom to top), cursor palette (left to right), lift, glow strength, halo colour
    'soft-spectrum': dict(v=[(0, '#fb7185'), (0.28, '#fbbf24'), (0.52, '#4ade80'), (0.76, '#38bdf8'), (1, '#c084fc')],
                          lift=0.12, bloom=0.55, halo='#f9a8d4', note='the six labs’ colours, blended softly, with a bloom'),
    'aurora': dict(v=[(0, '#34d399'), (0.35, '#22d3ee'), (0.65, '#818cf8'), (1, '#e879f9')],
                   lift=0.05, bloom=0.85, halo='#67e8f9', note='northern lights: green to cyan to violet, strong glow'),
    'prism': dict(v=[(0, '#ffffff'), (0.6, '#f5f3ff'), (1, '#e9d5ff')], cursor=[(0, '#ffffff'), (1, '#f5f3ff')],
                  bloom_v=[(0, '#f43f5e'), (0.3, '#f59e0b'), (0.55, '#10b981'), (0.75, '#38bdf8'), (1, '#a855f7')],
                  lift=0.0, bloom=1.0, halo='#ffffff', note='white light, with the spectrum in its glow'),
    'opal': dict(v=[(0, '#f9a8d4'), (0.35, '#fde68a'), (0.65, '#a5f3fc'), (1, '#c4b5fd')],
                 lift=0.0, bloom=0.6, halo='#fbcfe8', note='pearly pastels, like the pearls on the i'),
    'neon': dict(v=[(0, '#ff2d75'), (0.33, '#ff9f1c'), (0.62, '#2ee6a8'), (1, '#7c5cff')],
                 lift=0.0, bloom=1.2, halo='#ff6fa5', note='saturated, with a double neon bloom'),
    'spectrum-word': dict(v=[(0, '#ffffff'), (1, '#f5f3ff')], cursor=[(0, '#c084fc'), (1, '#e879f9')],
                          word=[(0, '#fb7185'), (0.25, '#fbbf24'), (0.5, '#4ade80'), (0.75, '#38bdf8'), (1, '#c084fc')],
                          bloom_v=[(0, '#fb7185'), (0.5, '#fbbf24'), (1, '#c084fc')],
                          lift=0.0, bloom=0.9, halo='#ffffff',
                          note='the letters in the landing page\u2019s spectrum, the v a glowing white beam'),
    'spectrum-across': dict(v=[(0, '#fbbf24'), (1, '#4ade80')], cursor=[(0, '#a78bfa'), (1, '#e879f9')],
                            word=[(0, '#fb7185'), (0.22, '#fbbf24'), (0.45, '#4ade80'), (0.7, '#38bdf8'), (1, '#c084fc')],
                            across=0.16, v_in_word=True, lift=0.0, bloom=0.9, halo='#ffffff',
                            note='one spectrum across the whole word, tilted a little, the v lit in its own colour'),
    'underglow': dict(v=[(0, '#fb7185'), (0.28, '#fbbf24'), (0.52, '#4ade80'), (0.76, '#38bdf8'), (1, '#c084fc')],
                      under=[(0, '#fb7185'), (0.25, '#fbbf24'), (0.5, '#4ade80'), (0.75, '#38bdf8'), (1, '#c084fc')],
                      lift=0.1, bloom=0.9, halo='#f9a8d4', note='ink letters over a soft rainbow glow, as if lit from below'),
    # orange, for levirotor
    'ember': dict(v=[(0, '#be123c'), (0.4, '#ea580c'), (0.75, '#fb923c'), (1, '#fde68a')],
                  lift=0.0, bloom=0.8, halo='#fb923c', note='embers: red at the focus, gold at the top'),
    'sunrise': dict(v=[(0, '#f472b6'), (0.45, '#fb923c'), (1, '#fcd34d')],
                    lift=0.08, bloom=0.6, halo='#fdba74', note='rose to tangerine to gold, soft'),
    'ember-word': dict(v=[(0, '#ffffff'), (1, '#fff7ed')], cursor=[(0, '#fb923c'), (1, '#fde68a')],
                       word=[(0, '#f43f5e'), (0.35, '#f97316'), (0.7, '#fb923c'), (1, '#fbbf24')],
                       bloom_v=[(0, '#f43f5e'), (0.5, '#f97316'), (1, '#fbbf24')],
                       lift=0.0, bloom=0.9, halo='#ffffff', note='the letters in warm orange, the v a glowing white beam'),
    'ember-underglow': dict(v=[(0, '#be123c'), (0.4, '#ea580c'), (0.75, '#fb923c'), (1, '#fde68a')],
                            under=[(0, '#f43f5e'), (0.4, '#f97316'), (0.8, '#fbbf24'), (1, '#fde68a')],
                            lift=0.0, bloom=0.8, halo='#fb923c', note='ink letters over a warm glow'),
    'amber-neon': dict(v=[(0, '#ff6a00'), (0.6, '#ffa31a'), (1, '#ffd166')],
                       lift=0.0, bloom=1.2, halo='#ffa31a', note='one warm neon, strong double glow'),
}


def _deepen(h, k):
    L, A, B = _oklab(h)
    return _hexlab(L * (1 - k), A * 1.1, B * 1.1)


def themed(svg, theme, prefix='lv', dark=True):
    """levisim's drawing with its laser in a theme: smooth gradients up the v, the beam and across the cursor,
    and a bloom (blurred copies of the v and the cursor) behind them."""
    T = dict(THEMES[theme])
    if not dark and 'word' in T and not T.get('v_in_word'):
        T['v'] = [(t, _deepen(c, 0.1)) for t, c in T['word'][-2:]]
        T['v'] = [(0, T['v'][0][1]), (1, T['v'][1][1])]
    pal, n_ = T['v'], 24
    col = lambda t: smooth(pal, t, T['lift'])

    def regrad(gid, colour_at, smooth_stops=True):
        nonlocal svg
        pat = re.compile(rf'<(linear|radial)Gradient id="{gid}"([^>]*)>(.*?)</\1Gradient>', re.S)
        m = pat.search(svg)
        if not m:
            return
        if smooth_stops and m.group(1) == 'linear' and gid.endswith('cone'):
            body = ''.join(f'<stop offset="{i / (n_ - 1):.3f}" stop-color="{colour_at(i / (n_ - 1))}"/>' for i in range(n_))
            new = f'<linearGradient id="{gid}"{m.group(2)}>{body}</linearGradient>'
        else:
            new = _restop(m.group(0), colour_at)
        svg = svg[:m.start()] + new + svg[m.end():]

    regrad(f'{prefix}-cone', col)
    regrad(f'{prefix}-beam', col)
    regrad(f'{prefix}-glow', lambda t: col(0.0) if theme != 'prism' else '#ffffff')
    regrad(f'{prefix}-halo', lambda t: T['halo'])
    # the cursor: the palette across it
    m = re.search(r'<rect id="cursor" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"', svg)
    blooms = ''
    if m:
        x0, y0, w, h = (float(m.group(i)) for i in range(1, 5))
        cp = T.get('cursor', pal)
        stops_ = ''.join(f'<stop offset="{i / 11:.3f}" stop-color="{smooth(cp, i / 11, T["lift"])}"/>' for i in range(12))
        grad = (f'<linearGradient id="{prefix}-cursor" gradientUnits="userSpaceOnUse" x1="{x0:.2f}" y1="{y0 + h:.2f}" '
                f'x2="{x0 + w:.2f}" y2="{y0:.2f}">{stops_}</linearGradient>')
        svg = svg.replace('</defs>', grad + '</defs>', 1)
        svg = re.sub(r'(<rect id="cursor"[^>]*fill=")#[0-9a-fA-F]{6}"', rf'\1url(#{prefix}-cursor)"', svg)
    ink = re.search(r'<path id="letters" d="([^"]+)" fill="([^"]+)"', svg)
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', svg).group(1).split()]
    if 'word' in T and ink:
        # the letters in the spectrum: lighter on a dark ground, deeper on a light one
        xs = [float(v) for v in re.findall(r'M(-?[0-9.]+) ', ink.group(1))]
        x0, x1 = min(xs), max(xs) + 60
        wl = T['word']
        wstops = ''.join(f'<stop offset="{i / 15:.3f}" stop-color="{smooth(wl, i / 15, 0.18 if dark else -0.0)}"/>' for i in range(16))
        if not dark:
            wstops = ''.join(f'<stop offset="{i / 15:.3f}" stop-color="{_deepen(smooth(wl, i / 15), 0.28)}"/>' for i in range(16))
        # across the word; tilted (rising to the right) by `across` of its length
        tilt = T.get('across', 0) * (x1 - x0)
        ym = vb[1] + 0.5 * vb[3]
        svg = svg.replace('</defs>', f'<linearGradient id="{prefix}-word" gradientUnits="userSpaceOnUse" x1="{x0:.1f}" y1="{ym + tilt / 2:.1f}" x2="{x1:.1f}" y2="{ym - tilt / 2:.1f}">{wstops}</linearGradient></defs>', 1)
        if T.get('v_in_word'):
            # the v takes its place in the same spectrum (brighter: it is lit by the laser)
            svg = svg.replace(f'<path id="cone" d=', f'<path id="cone" fill-opacity="1" d=', 1)
            svg = re.sub(r'(<path id="cone" [^>]*fill=")url\(#' + prefix + r'-cone\)"', rf'\1url(#{prefix}-word)"', svg, count=1)
        svg = svg.replace(f'<path id="letters" d="{ink.group(1)}" fill="{ink.group(2)}"', f'<path id="letters" d="{ink.group(1)}" fill="url(#{prefix}-word)"', 1)
    if 'under' in T and ink:
        xs = [float(v) for v in re.findall(r'M(-?[0-9.]+) ', ink.group(1))]
        ys = [float(v) for v in re.findall(r'M-?[0-9.]+ (-?[0-9.]+)', ink.group(1))]
        x0, x1, yb = min(xs), max(xs) + 40, max(ys)
        ul = T['under']
        ustops = ''.join(f'<stop offset="{i / 15:.3f}" stop-color="{smooth(ul, i / 15)}"/>' for i in range(16))
        svg = svg.replace('</defs>', f'<linearGradient id="{prefix}-under" gradientUnits="userSpaceOnUse" x1="{x0:.1f}" y1="0" x2="{x1:.1f}" y2="0">{ustops}</linearGradient>'
                          f'<filter id="{prefix}-haze" x="-30%" y="-200%" width="160%" height="500%"><feGaussianBlur stdDeviation="22"/></filter></defs>', 1)
        haze = (f'<rect x="{x0 + 10:.1f}" y="{yb - 70:.1f}" width="{x1 - x0 - 20:.1f}" height="60" rx="30" fill="url(#{prefix}-under)" '
                f'filter="url(#{prefix}-haze)" opacity="{0.85 if dark else 0.55}"/>')
        svg = svg.replace('<g id="halos">', f'<g id="underglow">{haze}</g>\n<g id="halos">', 1)
    # the bloom: blurred copies of the v and the cursor, under them
    k = T['bloom']
    if k > 0:
        cone = re.search(r'<path id="cone" d="([^"]+)"', svg)
        cur = re.search(r'<rect id="cursor" ([^/]*)/>', svg)
        bfill = f'url(#{prefix}-word)' if T.get('v_in_word') else f'url(#{prefix}-cone)'
        extra = ''
        if 'bloom_v' in T:
            bstops = ''.join(f'<stop offset="{i / 11:.3f}" stop-color="{smooth(T["bloom_v"], i / 11)}"/>' for i in range(12))
            cg = re.search(rf'<linearGradient id="{prefix}-cone"([^>]*)>', svg).group(1)
            extra = f'<linearGradient id="{prefix}-bloomgrad"{cg}>{bstops}</linearGradient>'
            bfill = f'url(#{prefix}-bloomgrad)'
        filt = (f'<filter id="{prefix}-bloom" x="-60%" y="-60%" width="220%" height="220%">'
                f'<feGaussianBlur stdDeviation="{14 * (1 + 0.3 * k):.1f}"/></filter>'
                f'<filter id="{prefix}-bloom2" x="-120%" y="-120%" width="340%" height="340%">'
                f'<feGaussianBlur stdDeviation="{38 * (1 + 0.3 * k):.1f}"/></filter>')
        svg = svg.replace('</defs>', extra + filt + '</defs>', 1)
        layers = ''
        op1, op2 = min(1, (0.95 if dark else 0.6) * k), min(1, (0.8 if dark else 0.45) * k)
        for fid, op in ((f'{prefix}-bloom2', op2), (f'{prefix}-bloom2', op2), (f'{prefix}-bloom', op1)):
            g = ''
            if cone:
                g += f'<path d="{cone.group(1)}" fill="{bfill}"/>'
            if cur:
                attrs = re.sub(r'id="cursor" ', '', cur.group(0)[6:-2])
                g += f'<rect {attrs}/>'.replace(f'url(#{prefix}-cursor)', f'url(#{prefix}-cursor)')
            layers += f'<g filter="url(#{fid})" opacity="{op:.2f}">{g}</g>'
        svg = svg.replace('<g id="halos">', f'<g id="bloom">{layers}</g>\n<g id="halos">', 1)
    return svg


def themed_word(word, theme, dark, title=None):
    return themed(wordmark(word.replace('i', 'ı'), dark, title or word), theme, dark=dark)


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


# the themes in use (see THEMES)
LABS_THEME = 'spectrum-across'    # levilabs
BOTS_THEME = 'spectrum-word'      # levibots
GA_THEME = 'ember-word'           # levirotor (kept for the record; the GA page wears |levig∧a>)
LABS_FAVICON_THEME, GA_FAVICON_THEME = 'soft-spectrum', 'ember'


def levilabs_svg(dark=False, theme=None):
    return themed(wordmark('levılabs', dark, 'levilabs'), theme or LABS_THEME, dark=dark)


def ga_svg(name=GA_NAME, dark=False, theme=None):
    return themed(wordmark(name.replace('i', 'ı'), dark, name), theme or GA_THEME, dark=dark)


def favicon(theme):
    """The focus-v alone, as levisim's official 32 px favicon, in the labs' spectrum or in orange."""
    f = B.Font()
    with tinted(ORANGE, ORANGE_TOP, ORANGE_TOP_DARK):
        svg = str(B.favicon_svg(f, 32, top=2, height=25.5, width=26, r=5.5, cy=24.5, v_top=ORANGE_TOP,
                                rim=B.FAV_RIM, rim_w=1.1))
    # smooth gradients up the v; no bloom at 16-32 px
    name = GA_FAVICON_THEME if theme == 'orange' else LABS_FAVICON_THEME
    keep = THEMES[name]['bloom']
    THEMES[name]['bloom'] = 0
    try:
        return themed(svg, name, prefix='fv')
    finally:
        THEMES[name]['bloom'] = keep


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
    for dark in (False, True):
        tone = 'dark' if dark else 'light'
        (brand / f'levilabs_logo_{tone}.svg').write_text(levilabs_svg(dark))
    (brand / 'levilabs_favicon.svg').write_text(favicon('rainbow'))
    # the landing page's logo, inline (so that the page's own link plays it, in both themes)
    page = root / 'levisim' / 'web' / 'static' / 'index.html'
    html = page.read_text(encoding='utf-8')
    a, b = '<!-- levilabs-logo:start -->', '<!-- levilabs-logo:end -->'
    if a in html and b in html:
        inline = f'{landing_logo_svg(True)}\n{landing_logo_svg(False)}'
        html = html[:html.index(a) + len(a)] + '\n' + inline + '\n          ' + html[html.index(b):]
        page.write_text(html, encoding='utf-8')
    try:
        write_ico(favicon('rainbow'), brand / 'levilabs_favicon.ico')
    except ImportError:
        print('cairosvg is not installed: the .ico files were not written')



# ------------------------------------------------------------------ the landing page's logo: |levisim> becomes |levilabs>
# What the pointer sets off [s after it arrives]: the cursor deletes m, i and s; 'levi' lights up from the l on; the
# cursor types l, a, b and s. When the pointer leaves, all of it runs backwards, BACK times as fast.
DELETE, LIGHT, TYPE, END, BACK = (0.08, 0.17, 0.26), 0.3, (0.56, 0.69, 0.81, 0.95), 1.02, 1.35
BEAT = 1.0   # one flash of the cursor: half of it off, half of it on [s]


def _geometry(word):
    keep = B.WORD
    B.WORD = word
    try:
        f = B.Font()
        G = B.word_geometry(f)
        K = B.ket_geometry(f, G, B.OFFICIAL_KET)
        return f, G, K
    finally:
        B.WORD = keep


def _parts(svg, ids):
    """The beam, the light, the v and the pearls of a word mark, whose own ids begin with `ids`."""
    group = lambda gid: re.search(rf'<g id="{gid}"[^>]*>(.*?)</g>\n', svg, re.S).group(1)
    return dict(beam=re.search(rf'<g id="{ids}beam-layers"[^>]*>.*?</g>', svg, re.S).group(0).replace(f' id="{ids}beam-layers"', ''),
                light=re.findall(r'<circle [^>]*/>', group('halos')), pearls=re.findall(r'<circle [^>]*/>', group('spheres')),
                cone=re.search(r'<path id="cone"[^>]* d="([^"]+)"', svg).group(1),
                cursor=re.search(r'<rect id="cursor" (.*?) fill=', svg).group(1),
                defs=re.search(r'<defs>(.*?)</defs>', svg, re.S).group(1))


def landing_logo_svg(dark=True):
    """
    An inline <svg> of |levisim>, whose cursor flashes three times and rests for three beats, over and over. While the
    link around it has the pointer or the keyboard's focus, the cursor deletes 'sim' and types 'labs', every letter in
    one of the labs' colours, and then goes on flashing.

    It takes no script, and nothing in it moves (so it is the same for a visitor who asks for less motion): all the
    letters are there from the start, and a cursor, with the ket's '>' behind it, for every step. A part appears (class
    `lg-in`), disappears (`lg-out`) or changes colour (`lg-lit`) at its time `--go`, and changes back at its time
    `--back`; so the pointer may come and go at any moment.
    """
    pid = 'lgd' if dark else 'lgl'
    n_, X, Y = B.n, B.X, B.Y
    _, Ga, Ka = _geometry('levısım')
    fb, Gb, Kb = _geometry('levılabs')
    view = B.crop(B.logo_extent(Gb, Kb), B.PAD_TIGHT)
    sim = str(B.logo_svg(Ga, Ka, dark=dark, view=view, title='levisim')).replace('lv-', f'{pid}a-')
    labs = themed(str(B.logo_svg(Gb, Kb, dark=dark, view=view, title='levilabs')), LABS_THEME, dark=dark).replace('lv-', f'{pid}b-')
    a, b = _parts(sim, f'{pid}a-'), _parts(labs, f'{pid}b-')   # levisim's and levilabs'
    ink, adv = B.SNOW if dark else B.INK, B.PPE * fb.adv('m')
    # the labs' spectrum across the word, as in `themed`, but one colour per letter
    word = THEMES[LABS_THEME]['word']
    at = (lambda t: smooth(word, t, 0.18)) if dark else (lambda t: _deepen(smooth(word, t), 0.28))
    colours = [at((i + 0.5) / 8) for i in range(8)]

    def when(t, **more):
        return 'style="' + ';'.join(f'--{k}:{v}' for k, v in dict(more, go=f'{t:.3g}s', back=f'{(END - t) / BACK:.3g}s').items()) + '"'

    def part(cls, t, body, **more):
        return f'<g class="lg-t lg-{cls}" {when(t, **more)}>{body}</g>'

    def letter(G, i, fill, more=''):
        return f'<path{more} d="{B.path_d(G["glyphs"][i]["path"])}" fill="{fill}"/>'

    # 'levi' stays: its letters change colour one after another, and so does the light in the v and on the ı
    def lit(i):
        return letter(Ga, i, ink, f' class="lg-t lg-lit" {when(LIGHT + 0.05 * i, c=colours[i])}')

    def relit(i, red, new):
        t = LIGHT + 0.05 * i
        return part('out', t, red, fade='.15s') + part('in', t, new, fade='.15s')

    v = [f'{p["beam"]}{p["light"][0]}<path d="{p["cone"]}" fill="{fill}"/>'
         for p, fill in ((a, f'url(#{pid}a-cone)'), (b, colours[2]))]
    levi = (lit(0) + lit(1) + relit(2, *v) + ''.join(a['pearls'][:2])
            + relit(3, a['light'][1], b['light'][1]) + lit(3) + ''.join(a['pearls'][2:4]))
    # s, ı (with its pearl) and m go, the last one first; l, a, b and s come
    gone = [letter(Ga, 4, ink), a['light'][2] + letter(Ga, 5, ink) + ''.join(a['pearls'][4:6]), letter(Ga, 6, ink)]
    letters = (''.join(part('out', t, g) for t, g in zip(reversed(DELETE), gone))
               + ''.join(part('in', t, letter(Gb, 4 + i, colours[4 + i])) for i, t in enumerate(TYPE)))
    # the cursor and the ket's '>' at every step: (from when, how many letters further on than in |levisim>, colour)
    steps = ([(0, 0, B.RED)] + [(t, -1 - i, B.RED) for i, t in enumerate(DELETE)] + [(LIGHT, -3, colours[4])]
             + [(t, i - 2, c) for i, (t, c) in enumerate(zip(TYPE, [*colours[4:7], at(1)]))])
    stroke = f'fill="none" stroke="{Ka["color_dark"] if dark else Ka["color"]}" stroke-width="{n_(Ka["lw"] * B.PPE)}" stroke-miterlimit="10"'
    (bx, y0), (_, y1) = Ka['bar']
    bar = f'<path d="M{n_(X(bx))} {n_(Y(y1))}V{n_(Y(y0))}" {stroke}/>'
    chevron = f'<path d="M{"L".join(f"{n_(X(x))} {n_(Y(y))}" for x, y in Ka["chevron"])}" {stroke}/>'
    cursors = ''
    for k, (t, on, colour) in enumerate(steps):
        flash = {0: ' class="lg-rest"', len(steps) - 1: ' class="lg-done"'}.get(k, '')
        body = f'<g transform="translate({n_(on * adv)})"><rect{flash} {a["cursor"]} fill="{colour}"/>{chevron}</g>'
        body = part('in', t, body) if k else body
        cursors += part('out', steps[k + 1][0], body) if k + 1 < len(steps) else body
    glow = re.search(r'<g id="bloom">(.*?</g>)</g>', labs, re.S).group(1)
    glow = part('in', TYPE[-1], f'<g class="lg-done"><g opacity=".75">{glow}</g></g>')   # the light of the last cursor
    drawing = f'{glow}{bar}{levi}{letters}{cursors}'.replace('xlink:href', 'href')
    defs = ''.join(m.group(0) for m in re.finditer(r'<(\w+) id="([^"]+)"[^>]*?(?:/>|>.*?</\1>)', a['defs'] + b['defs'], re.S)
                   if f'#{m.group(2)}' in drawing)
    on = f'a:is(:hover, :focus-visible) > #{pid}'
    style = f'''<style>
#{pid} {{ overflow: visible; }}
#{pid} .lg-t {{ transition: opacity var(--fade, 0s) var(--back), fill .15s var(--back); }}
{on} .lg-t {{ transition-delay: var(--go); }}
#{pid} .lg-in, {on} .lg-out {{ opacity: 0; }}
{on} .lg-in {{ opacity: 1; }}
{on} .lg-lit {{ fill: var(--c); }}
#{pid} .lg-rest {{ animation: {pid}-rest {6 * BEAT:g}s step-end {END / BACK + BEAT:.2g}s infinite; }}
{on} .lg-rest {{ animation: none; }}
{on} .lg-done {{ animation: {pid}-flash {BEAT:g}s step-end {END + BEAT / 2:.3g}s infinite; }}
@keyframes {pid}-rest {{ 0%, 16.67%, 33.33% {{ opacity: 0; }} 8.33%, 25%, 41.67% {{ opacity: 1; }} }}
@keyframes {pid}-flash {{ 0% {{ opacity: 0; }} 50% {{ opacity: 1; }} }}
</style>'''
    return (f'<svg id="{pid}" class="lg-logo on-{"dark" if dark else "light"}" xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="{n_(view[0])} {n_(view[1])} {n_(view[2] - view[0])} {n_(view[3] - view[1])}" '
            f'role="img" aria-label="levisim, becoming levilabs">{style}<defs>{defs}</defs>{drawing}</svg>')


# ------------------------------------------------------------------ |levig∧a>: the geometric-algebra visualisations
def _math_glyph(fontfile, ch):
    import os
    import matplotlib
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    from fontTools.ttLib import TTFont
    path = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', fontfile)
    tt = TTFont(path)
    adv = tt['hmtx'][tt.getBestCmap()[ord(ch)]][0] / tt['head'].unitsPerEm
    return TextPath((0, 0), ch, size=1, prop=FontProperties(fname=path)), adv


def wedge_geometry():
    """'levi' in levisim's letters, then g ∧ a as mathematics: g and a in bold math italic (STIX), and the
    wedge product ∧ between them. Returns (font, G, K) as word_geometry and ket_geometry do."""
    from matplotlib.path import Path
    from matplotlib.transforms import Affine2D
    keep = B.WORD
    B.WORD = 'levı'
    try:
        f = B.Font()
        G = B.word_geometry(f)
    finally:
        B.WORD = keep
    pen = G['x1']
    xh_mono = f.xh
    ital = 'STIXGeneralBolIta.ttf'
    gx, _ = _math_glyph(ital, 'x')
    k = 1.12 * xh_mono / gx.get_extents().y1   # math letters a touch larger than the mono x-height
    for ch, font, gap_before, gap_after, lift in (('g', ital, 0.04, 0.02, 0.0), ('∧', 'STIXGeneralBol.ttf', 0.07, 0.07, 0.0),
                                                ('a', ital, 0.0, 0.0, 0.0)):
        p, adv = _math_glyph(font, ch)
        if ch == '∧':
            # the wedge: as tall as the x-height, centred on it
            e = p.get_extents()
            kk = 0.98 * xh_mono / (e.y1 - e.y0)
            p = p.transformed(Affine2D().translate(-e.x0, -e.y0).scale(kk))
            w = (e.x1 - e.x0) * kk
            p = p.transformed(Affine2D().translate(pen + gap_before, 0))
            G['glyphs'].append(dict(ch=ch, pen=pen + gap_before, path=p))
            pen += gap_before + w + gap_after
            continue
        e = p.get_extents()
        p = p.transformed(Affine2D().scale(k).translate(pen + gap_before - e.x0 * k * 0.3, lift))
        G['glyphs'].append(dict(ch=ch, pen=pen, path=p))
        pen += gap_before + adv * k + gap_after
    G['x1'] = pen
    ink = Path.make_compound_path(*[g['path'] for g in G['glyphs']]).get_extents()
    G['ink'] = (ink.x0, ink.y0, ink.x1, ink.y1)
    cx0 = pen + 0.1
    G['cursor'] = (cx0, 0.0, cx0 + 0.5 * f.adv('m'), f.xh)
    K = B.ket_geometry(f, G, B.OFFICIAL_KET)
    return f, G, K


WEDGE_THEME = 'ember'


def wedge_svg(dark=False, theme=None):
    """|levig∧a>: levisim's logo with its laser in orange, the wedge in orange too, g and a as mathematics."""
    f, G, K = wedge_geometry()
    view = B.crop(B.logo_extent(G, K), B.PAD_TIGHT)
    wedge = next(g for g in G['glyphs'] if g['ch'] == '∧')
    Gl = dict(G, glyphs=[g for g in G['glyphs'] if g['ch'] != '∧'])
    svg = str(B.logo_svg(Gl, K, dark=dark, view=view, title='levig∧a'))
    svg = themed(svg, theme or WEDGE_THEME, dark=dark)
    # the wedge, in the theme's gradient across it, glowing like the v
    e = wedge['path'].get_extents()
    T = THEMES[theme or WEDGE_THEME]
    stops_ = ''.join(f'<stop offset="{i / 11:.3f}" stop-color="{smooth(T["v"], 0.25 + 0.6 * i / 11, T["lift"])}"/>' for i in range(12))
    grad = (f'<linearGradient id="lv-wedge" gradientUnits="userSpaceOnUse" x1="{B.X(e.x0):.1f}" y1="{B.Y(e.y0):.1f}" '
            f'x2="{B.X(e.x1):.1f}" y2="{B.Y(e.y1):.1f}">{stops_}</linearGradient>')
    d = B.path_d(wedge['path'])
    svg = svg.replace('</defs>', grad + '</defs>', 1)
    bloom = (f'<g filter="url(#lv-bloom)" opacity="{0.8 if dark else 0.5}"><path d="{d}" fill="url(#lv-wedge)"/></g>'
             if 'id="lv-bloom"' in svg else '')
    svg = svg.replace('<path id="cone"', f'{bloom}<path id="wedge" d="{d}" fill="url(#lv-wedge)" stroke="url(#lv-wedge)" stroke-width="5" stroke-linejoin="round"/>\n<path id="cone"', 1)
    return svg


if __name__ == '__main__':
    main(sys.argv[1:])
