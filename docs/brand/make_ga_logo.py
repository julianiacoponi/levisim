#!/usr/bin/env python3
"""
The logo, favicons and ident of levisim's scenes in geometric algebra: ``|g∧a⟩``.

g and a are set in Newsreader italic (the page's own face; ``docs/brand/fonts``, SIL OFL). The wedge ∧
is levisim's own v turned round, its pearl (levisim's focus) now at the apex, in orange; the ket is
levisim's. Everything is drawn in levisim's logo frame (docs/brand/make_brand_assets.py), at the size
of levisim's v, so that the ident can turn |levisim⟩ into |g∧a⟩ with the v itself.

Usage (from the repo root)::

    python docs/brand/make_ga_logo.py      # docs/ga/brand/: ga_logo_{light,dark}.svg, ga_favicon_{light,dark}.svg,
                                            # ga_favicon.ico, ga_ident_{light,dark}.svg (animated)

The ident's GIFs (docs/_static/brand/idents/ga_ident_{light,dark}.gif) are frames of the animated SVGs,
taken in a browser: ``node docs/brand/record_ga_ident.js && python docs/brand/make_ga_logo.py --gif``.
"""

import math
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_brand_assets as B  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FONT = HERE / 'fonts' / 'Newsreader-MediumItalic-latin.woff'
n = B.n

EASE = {
    'inout': 'cubic-bezier(.45,0,.55,1)', 'out': 'cubic-bezier(.2,.7,.3,1)',
    'pull': 'cubic-bezier(.6,-0.05,.8,.4)',          # slow start, then away
    'spring': 'cubic-bezier(.34,1.42,.5,1)',         # past the mark and back
    'fall': 'cubic-bezier(.55,0,.9,.55)', 'up': 'cubic-bezier(.1,.45,.45,1)',   # gravity: down speeding up, up slowing
}
STYLE = {
    # the light page (cream, navy and orange, as its title) and the dark one (the wedge lit like levisim's laser)
    False: dict(ink='#1c2340', ket='#8a8f98', w0='#f0a050', w1='#c0692c', glow=0.35, tile='#f4f2ec'),
    True: dict(ink='#eef0f4', ket='#9aa0aa', w0='#fde68a', w1='#f97316', glow=0.9, tile='#0b0f16'),
}
SIZE = 1.62        # font size of g and a, in heights of the wedge
GAP = 0.16         # ink gap between g, the wedge and a, in heights of the wedge
UPRIGHT = 0.0      # how far below the baseline the wedge's foot stands (in its heights)


def _glyph(ch, size, dx=0.0, dy=0.0):
    """the path of `ch` in Newsreader italic at font size `size` px, its baseline's origin at (dx, dy) (y down),
    and its ink box"""
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont
    font = TTFont(str(FONT))
    gs = font.getGlyphSet()
    name = font.getBestCmap()[ord(ch)]
    k = size / font['head'].unitsPerEm
    pen = SVGPathPen(gs)
    gs[name].draw(TransformPen(pen, (k, 0, 0, -k, dx, dy)))
    bp = BoundsPen(gs)
    gs[name].draw(TransformPen(bp, (k, 0, 0, -k, dx, dy)))
    return pen.getCommands(), bp.bounds   # (x0, y0, x1, y1), y down


def geometry():
    """levisim's logo and, in its frame, where |g∧a⟩ goes: a dict of everything the drawings need"""
    f = B.Font()
    G = B.word_geometry(f)
    K = B.ket_geometry(f, G, B.OFFICIAL_KET)
    X, Y, PPE = B.X, B.Y, B.PPE
    cone = G['glyphs'][2]['path'].get_extents()
    cx, cy = X(0.5 * (cone.x0 + cone.x1)), 0.5 * (Y(cone.y0) + Y(cone.y1))
    h = abs(Y(cone.y1) - Y(cone.y0))
    w = PPE * (cone.x1 - cone.x0)
    base = Y(0)
    F = G['focus']
    # the wedge: the v turned half round about its centre, then set down so that its foot stands on
    # the baseline (a little below it, as the v's tip did)
    foot = cy + h / 2
    dy = (base + UPRIGHT * h) - foot
    size = SIZE * h
    _, gb = _glyph('g', size)
    _, ab = _glyph('a', size)
    # g ends, and a starts, a gap from the wedge; then the whole of |g∧a⟩ is moved across (dx) to stand in
    # the middle of levisim's logo, where the ident grows it
    (bx, b0), (_, b1) = K['bar']
    c = K['chevron']
    pad = 0.32 * h
    left, right = cx - w / 2, cx + w / 2
    gx = left - GAP * h - gb[2]
    ax = right + GAP * h - ab[0]
    span = ((gx + gb[0] - pad) + (ax + ab[2] + pad + (X(c[1][0]) - X(c[0][0])))) / 2
    lv = B.crop(B.logo_extent(G, K), B.PAD_TIGHT)
    dx = 0.5 * (lv[0] + lv[2]) - span
    gx, ax = gx + dx, ax + dx
    gd, _ = _glyph('g', size, gx, base)
    ad, _ = _glyph('a', size, ax, base)
    bar_x = gx + gb[0] - pad
    chev_dx = (ax + ab[2] + pad) - X(c[0][0])
    gw = (ax + ab[2] + pad + (X(c[1][0]) - X(c[0][0]))) - (gx + gb[0] - pad)
    grow = round(min(1.9, 0.86 * (lv[2] - lv[0]) / gw), 3)
    return dict(f=f, G=G, K=K, cone_c=(cx, cy), h=h, w=w, dy=dy, dx=dx, grow=grow, grow_c=(0.5 * (lv[0] + lv[2]), 0.5 * (Y(b0) + Y(b1))), base=base, focus=(X(F['x']), Y(F['y']), PPE * F['r']),
                g=gd, a=ad, gbox=(gx + gb[0], base + gb[1], gx + gb[2], base + gb[3]),
                abox=(ax + ab[0], base + ab[1], ax + ab[2], base + ab[3]), bar_x=bar_x, bar_dx=bar_x - X(bx),
                bar=(X(bx), Y(b1), Y(b0)), chev=[(X(p[0]), Y(p[1])) for p in c], chev_dx=chev_dx, lw=K['lw'] * PPE)


def _wedge_defs(pid, dark, Gm):
    s = STYLE[dark]
    cx, cy = Gm['cone_c']
    h = Gm['h']
    # in the v's own frame (before it turns): bright at the focus, deeper towards the arms
    return (f'<linearGradient id="{pid}-w" gradientUnits="userSpaceOnUse" x1="0" y1="{n(cy + h / 2)}" x2="0" y2="{n(cy - h / 2)}">'
            f'<stop offset="0" stop-color="{s["w0"]}"/><stop offset="1" stop-color="{s["w1"]}"/></linearGradient>'
            f'<filter id="{pid}-glow" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="{n(0.16 * h)}"/></filter>'
            f'<filter id="{pid}-glow2" x="-150%" y="-150%" width="400%" height="400%"><feGaussianBlur stdDeviation="{n(0.42 * h)}"/></filter>')


def _cone_d(Gm):
    return B.path_d(Gm['G']['glyphs'][2]['path'])


def _wedge(pid, dark, Gm, cls=''):
    """the v and its pearl, as drawn in levisim's frame (a transform turns it into the wedge)"""
    s = STYLE[dark]
    d = _cone_d(Gm)
    fx, fy, fr = Gm['focus']
    glow = (f'<g opacity="{s["glow"] * 0.7}" filter="url(#{pid}-glow2)"><path d="{d}" fill="url(#{pid}-w)"/></g>'
            f'<g opacity="{s["glow"]}" filter="url(#{pid}-glow)"><path d="{d}" fill="url(#{pid}-w)"/></g>')
    return (f'<g class="{cls}">{glow}<path d="{d}" fill="url(#{pid}-w)"/>'
            + B.sphere_svg(fx, fy, fr, f'{pid}-pearl') + '</g>')


def _turn(Gm):
    cx, cy = Gm['cone_c']
    return f'translate({n(Gm["dx"])} {n(Gm["dy"])}) rotate(180 {n(cx)} {n(cy)})'


def _ket(Gm, dark, bar_dx=0.0, chev_dx=0.0, cls_bar='', cls_chev=''):
    col = STYLE[dark]['ket']
    bx, y1, y0 = Gm['bar']
    c = Gm['chev']
    st = f'fill="none" stroke="{col}" stroke-width="{n(Gm["lw"])}" stroke-linejoin="miter" stroke-miterlimit="10"'
    bar = f'<path class="{cls_bar}" d="M{n(bx + bar_dx)} {n(y1)}V{n(y0)}" {st}/>'
    chev = (f'<path class="{cls_chev}" d="M{n(c[0][0] + chev_dx)} {n(c[0][1])}L{n(c[1][0] + chev_dx)} {n(c[1][1])}'
            f'L{n(c[2][0] + chev_dx)} {n(c[2][1])}" {st}/>')
    return bar, chev


def _pearl_defs(pid):
    return re.search(r'<radialGradient id="lv-pearl".*?</radialGradient>', str(B.logo_svg(*_lv(), dark=False)), re.S).group(0).replace('lv-pearl', f'{pid}-pearl')


_LV = {}


def _lv():
    if not _LV:
        f = B.Font()
        G = B.word_geometry(f)
        K = B.ket_geometry(f, G, B.OFFICIAL_KET)
        _LV['v'] = (G, K)
    return _LV['v']


def _box(Gm, extra=0.0):
    bx = Gm['bar_x'] - Gm['lw']
    cx1 = max(p[0] for p in Gm['chev']) + Gm['chev_dx'] + Gm['lw']
    y0 = min(Gm['bar'][1], Gm['gbox'][1]) - Gm['lw']
    y1 = max(Gm['bar'][2], Gm['gbox'][3]) + Gm['lw']
    p = 0.12 * Gm['h'] + extra
    return (bx - p, y0 - p, cx1 + p, y1 + p)


def logo_svg(dark):
    Gm = geometry()
    pid = 'gad' if dark else 'gal'
    s = STYLE[dark]
    x0, y0, x1, y1 = (math.floor(v) if i < 2 else math.ceil(v) for i, v in enumerate(_box(Gm)))
    bar, chev = _ket(Gm, dark, Gm['bar_dx'], Gm['chev_dx'])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1 - x0} {y1 - y0}" width="{n((x1 - x0) / 4)}" '
            f'height="{n((y1 - y0) / 4)}" role="img" aria-label="g wedge a: levisim in geometric algebra">\n<title>|g∧a⟩</title>\n'
            f'<defs>{_wedge_defs(pid, dark, Gm)}{_pearl_defs(pid)}</defs>\n{bar}{chev}'
            f'<path d="{Gm["g"]}" fill="{s["ink"]}"/><path d="{Gm["a"]}" fill="{s["ink"]}"/>'
            f'<g transform="{_turn(Gm)}">{_wedge(pid, dark, Gm)}</g>\n</svg>\n')


def favicon_svg(dark):
    """the wedge alone, glowing, on a tile of the page's colour (light: cream; dark: night)"""
    Gm = geometry()
    pid = 'fvd' if dark else 'fvl'
    cx, cy = Gm['cone_c']
    h = Gm['h']
    # the wedge, turned, fills the tile's middle
    k = 24 / h
    s = STYLE[dark]
    # a stronger glow than the logo's: at 16 px it is the glow that reads
    defs = _wedge_defs(pid, dark, Gm).replace(f'stdDeviation="{n(0.16 * h)}"', f'stdDeviation="{n(0.2 * h)}"')
    wedge = _wedge(pid, dark, Gm).replace(f'opacity="{s["glow"]}"', f'opacity="{min(1, s["glow"] + 0.45)}"')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32" role="img" aria-label="g∧a">'
            f'<defs>{defs}{_pearl_defs(pid)}</defs><rect width="32" height="32" rx="7" fill="{s["tile"]}"/>'
            f'<g transform="translate(16 16.6) scale({n(k, 4)}) translate({n(-cx)} {n(-cy)}) rotate(180 {n(cx)} {n(cy)})">{wedge}</g></svg>\n')


def ident_svg(dark, period=7.0):
    """|levisim⟩ becomes |g∧a⟩ and back, as a looping CSS animation (`period` s): the letters of levisim
    are lifted away on red tweezer beams, the v turns round into the wedge (its focus now the apex), the
    ket closes in, and g and a are lowered in on orange beams."""
    Gm = geometry()
    G, K = Gm['G'], Gm['K']
    pid = 'idd' if dark else 'idl'
    s = STYLE[dark]
    X, Y, PPE = B.X, B.Y, B.PPE
    lv = str(B.logo_svg(G, K, dark=dark, view=B.crop(B.logo_extent(G, K), B.PAD_TIGHT), title='levisim'))
    lv = lv.replace('lv-', f'{pid}v-')
    lv_defs = re.search(r'<defs>(.*?)</defs>', lv, re.S).group(1)
    beams = re.search(rf'<g id="{pid}v-beam-layers".*?</g>', lv, re.S)
    beams = beams.group(0) if beams else ''
    halos = re.findall(r'<circle [^>]*/>', re.search(r'<g id="halos">(.*?)</g>', lv, re.S).group(1))
    ink = B.SNOW if dark else B.INK
    # the frame: levisim's, widened to hold |g∧a⟩
    lb = B.crop(B.logo_extent(G, K), B.PAD_TIGHT)
    x0, y0, x1, y1 = lb
    T = period
    pc = lambda t: f'{100 * t / T:.2f}%'   # seconds to keyframe percent

    def kf(name, frames):
        """keyframes at times (s); a third element eases the stretch that starts there"""
        def one(fr):
            t, v = fr[0], fr[1]
            ease = f'animation-timing-function:{EASE[fr[2]]};' if len(fr) > 2 else ''
            return f'{pc(t)} {{ {v};{ease} }}'
        return f'@keyframes {pid}-{name} {{ ' + ' '.join(one(fr) for fr in frames) + ' }'

    # times (s): levisim holds; its letters lift away (1.5 to 2.4); the v turns into the wedge and |g∧a⟩
    # grows to fill the frame (2.0 to 3.2); the ket closes in (2.3 to 3.2); g and a come down (2.8 to 3.7);
    # |g∧a⟩ holds, then fades (6.0 to 6.4); with it out of sight everything resets (6.45 to 6.5 and,
    # for the letters that run late, to 6.66), and |levisim⟩ fades back in (6.5 to 7.0)
    UP = f'translateY({n(-3.2 * Gm["h"])}px)'
    G_ = Gm['grow']
    styles = [
        kf('beam', [(0, 'opacity:0'), (1.0, 'opacity:0'), (1.4, 'opacity:1'), (2.2, 'opacity:1'), (2.5, 'opacity:0'), (T, 'opacity:0')]),
        # each letter sinks a little before it is lifted (anticipation), then is pulled up and away
        kf('lift', [(0, 'transform:none;opacity:1'), (1.3, 'transform:none;opacity:1', 'inout'),
                    (1.55, f'transform:translateY({n(0.1 * Gm["h"])}px);opacity:1', 'pull'), (2.45, f'transform:{UP};opacity:0'),
                    (6.45, f'transform:{UP};opacity:0'), (6.5, 'transform:none;opacity:0', 'inout'), (6.99, 'transform:none;opacity:1'),
                    (T, 'transform:none;opacity:1')]),
        kf('red', [(0, 'opacity:1'), (2.0, 'opacity:1', 'inout'), (2.9, 'opacity:0'), (6.45, 'opacity:0'), (6.5, 'opacity:1'), (T, 'opacity:1')]),
        kf('orange', [(0, 'opacity:0'), (2.0, 'opacity:0', 'inout'), (2.9, 'opacity:1'), (6.45, 'opacity:1'), (6.5, 'opacity:0'), (T, 'opacity:0')]),
        # the v swings round past the half turn and settles back (a springy overshoot)
        kf('turn', [(0, 'transform:none'), (2.0, 'transform:none', 'spring'), (3.2, f'transform:{_css_turn(Gm)}'),
                    (6.45, f'transform:{_css_turn(Gm)}'), (6.5, 'transform:none'), (T, 'transform:none')]),
        kf('grow', [(0, 'transform:none'), (2.1, 'transform:none', 'spring'), (3.35, f'transform:scale({G_})'),
                    (6.45, f'transform:scale({G_})'), (6.5, 'transform:none'), (T, 'transform:none')]),
        kf('bar', [(0, 'transform:none'), (2.3, 'transform:none', 'spring'), (3.3, f'transform:translateX({n(Gm["bar_dx"])}px)'),
                   (6.45, f'transform:translateX({n(Gm["bar_dx"])}px)'), (6.5, 'transform:none'), (T, 'transform:none')]),
        kf('chev', [(0, 'transform:none'), (2.3, 'transform:none', 'spring'), (3.3, f'transform:translateX({n(Gm["chev_dx"])}px)'),
                    (6.45, f'transform:translateX({n(Gm["chev_dx"])}px)'), (6.5, 'transform:none'), (T, 'transform:none')]),
        # g and a fall (gathering speed), land and bounce twice
        kf('drop', [(0, f'transform:{UP};opacity:0'), (2.8, f'transform:{UP};opacity:0', 'fall'), (3.45, 'transform:none;opacity:1', 'up'),
                    (3.62, f'transform:translateY({n(-0.2 * Gm["h"])}px);opacity:1', 'fall'), (3.78, 'transform:none;opacity:1', 'up'),
                    (3.86, f'transform:translateY({n(-0.06 * Gm["h"])}px);opacity:1', 'fall'), (3.94, 'transform:none;opacity:1'),
                    (6.45, 'transform:none;opacity:1'), (6.5, f'transform:{UP};opacity:0'), (T, f'transform:{UP};opacity:0')]),
        # and squash as they land
        kf('land', [(0, 'transform:none'), (3.43, 'transform:none', 'out'), (3.5, 'transform:scale(1.12,0.84)', 'inout'),
                    (3.62, 'transform:scale(0.95,1.07)', 'inout'), (3.78, 'transform:scale(1.05,0.93)', 'inout'),
                    (3.88, 'transform:none'), (T, 'transform:none')]),
        kf('obeam', [(0, 'opacity:0'), (2.7, 'opacity:0'), (3.1, 'opacity:1'), (3.8, 'opacity:1'), (4.3, 'opacity:0'), (T, 'opacity:0')]),
        kf('cur', [(0, 'opacity:1'), (1.5, 'opacity:1'), (2.0, 'opacity:0'), (6.45, 'opacity:0'), (6.99, 'opacity:1'), (T, 'opacity:1')]),
        kf('stage', [(0, 'opacity:1'), (6.0, 'opacity:1', 'inout'), (6.4, 'opacity:0'), (6.68, 'opacity:0'), (6.99, 'opacity:1'), (T, 'opacity:1')]),
    ]
    # 'both': a part that starts late (a, the third letter...) keeps its first keyframe until it starts
    a = lambda name: f'animation:{pid}-{name} {T}s linear infinite both'
    gx_, gy_ = Gm['grow_c']
    css = '\n'.join(styles) + f'''
#{pid} .lift {{ {a("lift")}; }} #{pid} .lift.l2 {{ animation-delay:0.08s; }} #{pid} .lift.l3 {{ animation-delay:0.16s; }}
#{pid} .lbeam {{ {a("beam")}; }} #{pid} .red {{ {a("red")}; }} #{pid} .orange {{ {a("orange")}; }}
#{pid} .turn {{ {a("turn")}; transform-box: view-box; transform-origin: {n(Gm["cone_c"][0])}px {n(Gm["cone_c"][1])}px; }}
#{pid} .grow {{ {a("grow")}; transform-box: view-box; transform-origin: {n(gx_)}px {n(gy_)}px; }}
#{pid} .stage {{ {a("stage")}; }}
#{pid} .bar {{ {a("bar")}; }} #{pid} .chev {{ {a("chev")}; }} #{pid} .drop {{ {a("drop")}; }} #{pid} .drop.l2 {{ animation-delay:0.12s; }}
#{pid} .obeam {{ {a("obeam")}; }} #{pid} .cur {{ {a("cur")}; }}
#{pid} .land {{ {a("land")}; transform-box: fill-box; transform-origin: 50% 100%; }} #{pid} .drop.l2 .land {{ animation-delay:0.12s; }}
@media (prefers-reduced-motion: reduce) {{ #{pid} * {{ animation-play-state: paused !important; }} }}'''

    def beam(x, colour, i, cls):
        top = y0 - 4 * Gm['h']
        yb = Gm['base'] - 0.5 * X(0) * 0 - 0.25 * Gm['h']
        return (f'<defs><linearGradient id="{pid}-b{i}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{colour}" stop-opacity="0"/>'
                f'<stop offset="0.75" stop-color="{colour}" stop-opacity="0.55"/><stop offset="1" stop-color="{colour}" stop-opacity="0.9"/></linearGradient></defs>'
                f'<g class="{cls}"><rect x="{n(x - 5)}" y="{n(top)}" width="10" height="{n(yb - top)}" fill="url(#{pid}-b{i})" filter="url(#{pid}-soft)"/>'
                f'<circle cx="{n(x)}" cy="{n(yb)}" r="16" fill="{colour}" opacity="0.4" filter="url(#{pid}-soft)"/></g>')

    # the letters of levisim that leave (all but the v), each with its tweezer beam; the ı's carry their pearls
    leave = []
    dots = iter(G['dots'])
    for k, gl in enumerate(G['glyphs']):
        if k == 2:
            continue
        e = gl['path'].get_extents()
        x = X(0.5 * (e.x0 + e.x1))
        pearl = ''
        if gl['ch'] == 'ı':
            d = next(dots)
            pearl = (f'<circle cx="{n(X(d["x"]))}" cy="{n(Y(d["y"]))}" r="{n(PPE * d["glow_r"])}" fill="url(#{pid}v-halo)"/>'
                     + B.sphere_svg(X(d['x']), Y(d['y']), PPE * d['r'], f'{pid}v-pearl'))
        leave.append(f'<g class="lift l{1 + k % 3}">{beam(x, B.RED, f"r{k}", "lbeam")}<path d="{B.path_d(gl["path"])}" fill="{ink}"/>{pearl}</g>')
    c = G['cursor']
    cursor = (f'<rect class="cur" x="{n(X(c[0]))}" y="{n(Y(c[3]))}" width="{n(PPE * (c[2] - c[0]))}" height="{n(PPE * (c[3] - c[1]))}" fill="{B.RED}"/>')
    # the v: levisim's red (with its beam and glow) crossfading into the wedge's orange, as it turns
    fx, fy, fr = Gm['focus']
    red_v = (f'<g class="red">{beams}{"".join(halos[:1])}<path d="{_cone_d(Gm)}" fill="url(#{pid}v-cone)"/></g>')
    orange_v = f'<g class="orange">{_wedge(pid, dark, Gm)}</g>'
    pearl = B.sphere_svg(fx, fy, fr, f'{pid}v-pearl')
    turn = f'<g class="turn">{red_v}{orange_v}{pearl}</g>'
    bar, chev = _ket(Gm, dark, cls_bar='bar', cls_chev='chev')
    arrive = ''
    for k, (d, box) in enumerate(((Gm['g'], Gm['gbox']), (Gm['a'], Gm['abox']))):
        x = 0.5 * (box[0] + box[2])
        arrive += f'<g class="drop l{k + 1}">{beam(x, STYLE[dark]["w1"], f"o{k}", "obeam")}<path class="land" d="{d}" fill="{s["ink"]}"/></g>'
    return (f'<svg id="{pid}" xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1 - x0} {y1 - y0}" width="{n((x1 - x0) / 3)}" '
            f'height="{n((y1 - y0) / 3)}" style="overflow:visible" role="img" aria-label="levisim becomes g wedge a">\n<title>|levisim⟩ → |g∧a⟩</title>\n'
            f'<style>{css}</style>\n<defs>{lv_defs}{_wedge_defs(pid, dark, Gm)}{_pearl_defs(pid)}'
            f'<filter id="{pid}-soft" x="-200%" y="-20%" width="500%" height="140%"><feGaussianBlur stdDeviation="3"/></filter></defs>\n'
            f'{"".join(leave)}{cursor}<g class="stage"><g class="grow">{bar}{chev}{turn}{arrive}</g></g>\n</svg>\n')


def _css_turn(Gm):
    """the wedge's transform, in CSS"""
    # about the v's centre (the rule's transform-origin): across and down, turned half round
    return f'translate({n(Gm["dx"])}px, {n(Gm["dy"])}px) rotate(180deg)'


def write_ico(svg, path):
    imgs = [B.raster(svg, k, k) for k in (16, 32, 48)]
    imgs[2].save(path, format='ICO', sizes=[(16, 16), (32, 32), (48, 48)], append_images=imgs[:2])


def gif(root, width=320, step=2, colours=48):
    """the ident's GIFs, kept small (for READMEs): the frames that record_ga_ident.js took (every 30 ms),
    every `step`-th of them, cropped to what moves, `width` px wide, on one palette of `colours`"""
    from PIL import Image, ImageChops
    for tone in ('light', 'dark'):
        frames = sorted((root / 'build' / 'ga_ident' / tone).glob('*.png'))[::step]
        ims = [Image.open(f).convert('RGB') for f in frames]
        bg = Image.new('RGB', ims[0].size, ims[0].getpixel((0, 0)))
        box = None
        for im in ims:
            b = ImageChops.difference(im, bg).point(lambda v: 255 if v > 10 else 0).getbbox()
            if b:
                box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
        pad = 10
        box = (max(0, box[0] - pad), max(0, box[1] - pad), min(ims[0].width, box[2] + pad), min(ims[0].height, box[3] + pad))
        h = round(width * (box[3] - box[1]) / (box[2] - box[0]))
        ims = [im.crop(box).resize((width, h), Image.LANCZOS) for im in ims]
        # one palette for every frame, from a strip of them all
        strip = Image.new('RGB', (width, h * len(ims[::6])))
        for k, im in enumerate(ims[::6]):
            strip.paste(im, (0, k * h))
        pal = strip.quantize(colors=colours, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
        q[0].save(root / 'docs' / '_static' / 'brand' / 'idents' / f'ga_ident_{tone}.gif', save_all=True,
                  append_images=q[1:], duration=30 * step, loop=0, optimize=True, disposal=1)


def main():
    root = HERE.parents[1]
    if '--gif' in sys.argv:
        return gif(root)
    out = root / 'docs' / 'ga' / 'brand'
    out.mkdir(parents=True, exist_ok=True)
    for dark in (False, True):
        tone = 'dark' if dark else 'light'
        (out / f'ga_logo_{tone}.svg').write_text(logo_svg(dark))
        (out / f'ga_favicon_{tone}.svg').write_text(favicon_svg(dark))
        (out / f'ga_ident_{tone}.svg').write_text(ident_svg(dark))
    try:
        write_ico(favicon_svg(False), out / 'ga_favicon.ico')
    except ImportError:
        print('cairosvg is not installed: ga_favicon.ico was not written')


if __name__ == '__main__':
    main()
