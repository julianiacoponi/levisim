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
GA_FILE = 'levigwedgea'  # |levig∧a>: the geometric-algebra page's logo files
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


# the themes in use (see THEMES; `--options DIR` draws them all side by side)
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
    ga = root / 'docs' / 'ga' / 'brand'
    ga.mkdir(parents=True, exist_ok=True)
    for dark in (False, True):
        tone = 'dark' if dark else 'light'
        (brand / f'levilabs_logo_{tone}.svg').write_text(levilabs_svg(dark))
        (ga / f'{GA_FILE}_logo_{tone}.svg').write_text(wedge_svg(dark))
    (brand / 'levilabs_favicon.svg').write_text(favicon('rainbow'))
    (ga / f'{GA_FILE}_favicon.svg').write_text(favicon('orange'))
    # the landing page's logo, inline (it animates on hover)
    page = root / 'levisim' / 'web' / 'static' / 'index.html'
    html = page.read_text(encoding='utf-8')
    a, b = '<!-- levilabs-logo:start -->', '<!-- levilabs-logo:end -->'
    if a in html and b in html:
        inline = (landing_logo_svg(True).replace('class="lg-logo"', 'class="lg-logo on-dark"', 1) + '\n'
                  + landing_logo_svg(False).replace('class="lg-logo"', 'class="lg-logo on-light"', 1))
        html = html[:html.index(a) + len(a)] + '\n' + inline + '\n          ' + html[html.index(b):]
        page.write_text(html, encoding='utf-8')
    try:
        write_ico(favicon('rainbow'), brand / 'levilabs_favicon.ico')
        write_ico(favicon('orange'), ga / f'{GA_FILE}_favicon.ico')
    except ImportError:
        print('cairosvg is not installed: the .ico files were not written')



# ------------------------------------------------------------------ the landing page's logo: |levisim> becomes |levilabs>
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


def _part(svg, pattern):
    m = re.search(pattern, svg, re.S)
    return m.group(0) if m else ''


def landing_logo_svg(dark=True, theme=None, pid=None):
    """An inline <svg> that shows |levisim> and, on hover (class `.play` or :hover on its link), lifts 'sim' away
    on red tweezer beams and lowers 'labs' in on beams of the labs' theme, as the idents do: the ket's > and the
    cursor slide one letter right, and levisim's red laser in the v gives way to the labs' theme."""
    pid = pid or ('lgd' if dark else 'lgl')
    n_, X, Y, PPE = B.n, B.X, B.Y, B.PPE
    fa, Ga, Ka = _geometry('levısım')
    fb, Gb, Kb = _geometry('levılabs')
    view = B.crop(B.logo_extent(Gb, Kb), B.PAD_TIGHT)
    A = str(B.logo_svg(Ga, Ka, dark=dark, view=view, title='levisim')).replace('lv-', f'{pid}a-')
    Bs = themed(str(B.logo_svg(Gb, Kb, dark=dark, view=view, title='levilabs')), theme or LABS_THEME, dark=dark)
    Bs = Bs.replace('lv-', f'{pid}b-')
    defs = _part(A, r'<defs>.*?</defs>')[6:-7] + _part(Bs, r'<defs>.*?</defs>')[6:-7]
    ink = B.SNOW if dark else B.INK
    adv = fb.adv('m')
    shift = PPE * adv  # one letter, in frame pixels

    def glyph_paths(G, idx):
        return B.path_d(G['glyphs'][idx]['path'])

    # the ket: its bar stays, its > slides
    K = Ka
    col = K['color_dark'] if dark else K['color']
    (bx, b0), (_, b1) = K['bar']
    c = K['chevron']
    stroke = f'fill="none" stroke="{col}" stroke-width="{n_(K["lw"] * PPE)}" stroke-linejoin="miter" stroke-miterlimit="10"'
    bar = f'<path d="M{n_(X(bx))} {n_(Y(b1))}V{n_(Y(b0))}" {stroke}/>'
    chevron = (f'<path d="M{n_(X(c[0][0]))} {n_(Y(c[0][1]))}L{n_(X(c[1][0]))} {n_(Y(c[1][1]))}L{n_(X(c[2][0]))} '
               f'{n_(Y(c[2][1]))}" {stroke}/>')
    top = view[1] - 40

    def beam(x, colour, k):
        """a tweezer beam down onto a letter (a soft vertical line, brightest at the letter)"""
        g = f'{pid}-tw{k}'
        defs_ = (f'<linearGradient id="{g}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{colour}" stop-opacity="0"/>'
                 f'<stop offset="0.7" stop-color="{colour}" stop-opacity="0.55"/><stop offset="1" stop-color="{colour}" stop-opacity="0.9"/></linearGradient>')
        y1 = Y(fb.xh * 0.5)
        return defs_, (f'<rect class="lg-beam" x="{n_(x - 5)}" y="{n_(top - 260)}" width="10" height="{n_(y1 - top + 260)}" '
                       f'fill="url(#{g})" filter="url(#{pid}-soft)"/>'
                       f'<circle class="lg-beam" cx="{n_(x)}" cy="{n_(y1)}" r="16" fill="{colour}" opacity="0.35" filter="url(#{pid}-soft)"/>')

    extra_defs = f'<filter id="{pid}-soft" x="-200%" y="-20%" width="500%" height="140%"><feGaussianBlur stdDeviation="3"/></filter>'
    # 'levi': the l, e and ı, in ink (levisim) and in the labs' letters (levilabs)
    levi = ''.join(glyph_paths(Ga, i) for i in (0, 1, 3))
    word_fill = f'url(#{pid}b-word)' if f'{pid}b-word' in Bs else ink
    # the letters that leave: s, ı (with its pearl), m
    outs = []
    for k, i in enumerate((4, 5, 6)):
        g = Ga['glyphs'][i]
        e = g['path'].get_extents()
        x = X(0.5 * (e.x0 + e.x1))
        d_, b_ = beam(x, B.RED, f'a{k}')
        extra_defs += d_
        pearl = ''
        if g['ch'] == 'ı':
            dot = Ga['dots'][1]
            pearl = (f'<circle cx="{n_(X(dot["x"]))}" cy="{n_(Y(dot["y"]))}" r="{n_(PPE * dot["glow_r"])}" fill="url(#{pid}a-halo)"/>'
                     + B.sphere_svg(X(dot['x']), Y(dot['y']), PPE * dot['r'], f'{pid}a-pearl'))
        outs.append(f'<g class="lg-out lg-o{k}">{b_}<path d="{glyph_paths(Ga, i)}" fill="{ink}"/>{pearl}</g>')
    # the letters that arrive: l, a, b, s, in the labs' letters, on beams of the theme's colours
    ins = []
    pal = THEMES[theme or LABS_THEME].get('word') or THEMES[theme or LABS_THEME]['v']
    for k, i in enumerate((4, 5, 6, 7)):
        g = Gb['glyphs'][i]
        e = g['path'].get_extents()
        x = X(0.5 * (e.x0 + e.x1))
        d_, b_ = beam(x, smooth(pal, (i - 0.5) / 8), f'b{k}')
        extra_defs += d_
        ins.append(f'<g class="lg-in lg-i{k}">{b_}<path d="{glyph_paths(Gb, i)}" fill="{word_fill}"/></g>')
    # the light of each state: levisim's (red) and levilabs' (the theme), less the letters and the ket
    def light(S, p):
        parts = [_part(S, r'<g id="bloom">.*?</g>(?=\n<g id="halos">)'),
                 _part(S, rf'<g id="{p}-beam-layers".*?</g>'), _part(S, r'<g id="underglow">.*?</g>'),
                 _part(S, r'<g id="halos">.*?</g>')]
        halos = parts[3]
        if p == f'{pid}a':
            # levisim: its second pearl's halo goes with the ı that leaves
            hs = re.findall(r'<circle [^>]*/>', halos)
            halos = '<g>' + ''.join(hs[:2]) + '</g>'
        parts[3] = halos
        cone = _part(S, r'<path id="cone"[^>]*/>').replace('id="cone" ', '')
        sph = _part(S, r'<g id="spheres">.*?</g>')
        circles = re.findall(r'<circle [^>]*/>', sph)
        sph = '<g>' + ''.join(circles[:4]) + '</g>'   # the focus and the first pearl (edge + inner each)
        return ''.join(parts) + cone + sph
    cur_a = _part(A, r'<rect id="cursor"[^>]*/>').replace('id="cursor" ', '')
    cur_b = _part(Bs, r'<rect id="cursor"[^>]*/>').replace('id="cursor" ', '')
    vw, vh = view[2] - view[0], view[3] - view[1]
    style = f'''<style>
#{pid} {{ overflow: visible; }}
#{pid} .lg-a, #{pid} .lg-b, #{pid} .lg-beam, #{pid} .lg-out, #{pid} .lg-in, #{pid} .lg-slide, #{pid} .lg-cur-a, #{pid} .lg-cur-b {{
  transition: opacity .45s ease, transform .6s cubic-bezier(.5, 0, .3, 1); }}
#{pid} .lg-b, #{pid} .lg-cur-b, #{pid} .lg-beam, #{pid} .lg-in {{ opacity: 0; }}
#{pid} .lg-in {{ transform: translateY(-300px); }}
.play #{pid} .lg-a, .play #{pid} .lg-cur-a {{ opacity: 0; transition-delay: .45s; transition-duration: .8s; }}
.play #{pid} .lg-b, .play #{pid} .lg-cur-b {{ opacity: 1; transition-delay: .45s; transition-duration: .8s; }}
.play #{pid} .lg-out .lg-beam {{ opacity: 1; transition-delay: 0s; }}
.play #{pid} .lg-out {{ opacity: 0; transform: translateY(-300px); transition: transform .7s cubic-bezier(.55, 0, .7, .4), opacity .5s ease .25s; }}
.play #{pid} .lg-o1 {{ transition-delay: .08s; }} .play #{pid} .lg-o2 {{ transition-delay: .16s; }}
.play #{pid} .lg-in {{ opacity: 1; transform: translateY(0); transition: transform .75s cubic-bezier(.2, .7, .25, 1) .55s, opacity .3s ease .55s; }}
.play #{pid} .lg-i1 {{ transition-delay: .63s; }} .play #{pid} .lg-i2 {{ transition-delay: .71s; }} .play #{pid} .lg-i3 {{ transition-delay: .79s; }}
.play #{pid} .lg-in .lg-beam {{ opacity: 1; animation: {pid}-beam 1.9s ease forwards; }}
@keyframes {pid}-beam {{ 0% {{ opacity: 0; }} 35% {{ opacity: 1; }} 70% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}
.play #{pid} .lg-slide {{ transform: translateX({n_(shift)}px); transition-delay: .4s; }}
@media (prefers-reduced-motion: reduce) {{ #{pid} * {{ transition-duration: 0s !important; transition-delay: 0s !important; animation: none !important; }} }}
</style>'''
    return (
        f'<svg id="{pid}" class="lg-logo" xmlns="http://www.w3.org/2000/svg" viewBox="{n_(view[0])} {n_(view[1])} {n_(vw)} {n_(vh)}" '
        f'role="img" aria-label="levisim, becoming levilabs">{style}<defs>{defs}{extra_defs}</defs>'
        f'<g class="lg-a">{light(A, f"{pid}a")}<path d="{levi}" fill="{ink}"/></g>'
        f'<g class="lg-b">{light(Bs, f"{pid}b")}<path d="{levi}" fill="{word_fill}"/></g>'
        f'{bar}<g class="lg-slide">{chevron}<g class="lg-cur-a">{cur_a}</g></g><g class="lg-cur-b">{cur_b}</g>'
        + ''.join(outs) + ''.join(ins) + '</svg>'
    )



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
