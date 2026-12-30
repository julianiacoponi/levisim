"""Draw the design-philosophy diagram shown in the README and on docs/philosophy.md.

A cavity on an optical table: physics is the table, verification and engineering are the two mirrors, and the mode they build
between them holds the purpose. The screen on the table shows what comes out: a measured line, with its uncertainties. Writes docs/_static/brand/philosophy_light.png and philosophy_dark.png (2400 px wide) and their SVG
sources beside this script's output. Needs the Inter font installed and a `google-chrome` on the PATH to render the PNGs.

Run from anywhere: python docs/brand/make_philosophy_diagram.py
"""
import math
import subprocess
import tempfile
from pathlib import Path

BRAND = Path(__file__).resolve().parents[1] / '_static' / 'brand'

V = ['Independent routes', 'Explicit assumptions', 'Guided by|peer-reviewed literature']
E = ['Fast core', 'Smart warnings', 'Objects build systems,|functions analyse them']
T = {
    'dark': dict(bg="<radialGradient id='bg' cx='50%' cy='42%' r='75%'><stop offset='0' stop-color='#16223a'/><stop offset='1' stop-color='#070b12'/></radialGradient>", bgc='#0b1220',
                 ink='#eef2f8', dim='#93a1b8', card='#111a2a', edge='#2a3852', teal='#4da6ff', orange='#ff6a4d', violet='#c3a6ff', red='#ff4b33',
                 table0='#2b3750', table1='#141c2b', hole='#05080d', m0='#5b6a88', m1='#161d2b', mhi='#8d9bb8', g0='#ffffff', g1='#aebbd2', g2='#55637d',
                 shadow=.55, beam=.5, halo='#0b1220'),
    'white': dict(bg="<linearGradient id='bg'><stop offset='0' stop-color='#ffffff'/><stop offset='1' stop-color='#ffffff'/></linearGradient>", bgc='#ffffff',
                  ink='#151c28', dim='#5c6676', card='#ffffff', edge='#d5d9e0', teal='#1f62d6', orange='#d8361f', violet='#7a4fd0', red='#e03a22',
                  table0='#e3e6ec', table1='#b9bfca', hole='#7a8290', m0='#aab3c2', m1='#565f6e', mhi='#e6eaf0', g0='#ffffff', g1='#dfe6f0', g2='#93a0b5',
                  shadow=.16, beam=.2, halo='#ffffff'),
}
F = 'Inter'


def text(x, y, s, size, fill, weight='500', extra='', fam=F):
    lines = s.split('|')
    y0 = y - (len(lines) - 1) * size * 1.28 / 2
    return ''.join(f"<text x='{x}' y='{y0 + i * size * 1.28:.1f}' font-size='{size}' fill='{fill}' text-anchor='middle' font-weight='{weight}' "
                   f"dominant-baseline='central' font-family='{fam}' {extra}>{l}</text>" for i, l in enumerate(lines))


def screen(key, t):
    """The detector's screen on the table: a line with its band, and measured points with their error bars"""
    x, y, w, h = 486, 352, 228, 104
    dark = key == 'dark'
    glass, ink, line = ('#0b1322', '#eef2f8', '#c3a6ff') if dark else ('#ffffff', '#151c28', '#7a4fd0')
    b = (f"<ellipse cx='600' cy='489' rx='74' ry='9' fill='#000' opacity='{t['shadow'] * .7}' filter='url(#soft)'/>"
         f"<path d='M 560 484 h 80 l -14 -12 h -52 Z' fill='url(#metalV)' stroke='{t['edge']}' stroke-width='.6'/>"
         f"<rect x='589' y='{y + h - 2}' width='22' height='22' fill='url(#metalH)' stroke='{t['edge']}' stroke-width='.5'/>"
         f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='9' fill='url(#metalV)' stroke='{t['edge']}' filter='url(#shadow)'/>"
         f"<rect x='{x + 7}' y='{y + 7}' width='{w - 14}' height='{h - 14}' rx='5' fill='{glass}'/>")
    left, width, base, height = x + 14, w - 28, y + h - 18, h - 54

    def at(u, v):
        return f'{left + u * width:.1f} {base - v * height / 1.21:.1f}'

    def peak(u):
        return 1 / (1 + ((u - .5) / .085) ** 2)

    us = [i / 120 for i in range(121)]
    band = [at(u, peak(u) * 1.16 + .05) for u in us] + [at(u, max(0, peak(u) * .84 - .05)) for u in reversed(us)]
    curve = [at(u, peak(u)) for u in us]
    b += (f"<path d='M {' L '.join(band)} Z' fill='{line}' opacity='{.28 if dark else .2}'/>"
          f"<path d='M {' L '.join(curve)}' fill='none' stroke='{line}' stroke-width='2.2'/>")
    points = ((.06, .02), (.16, -.02), (.26, .03), (.35, -.03), (.42, .05), (.47, -.06),
              (.53, .05), (.58, -.04), (.65, .03), (.74, -.02), (.84, .02), (.94, -.01))
    for u, off in points:
        v, e, col = peak(u) + off, .05 + .09 * peak(u), t['teal'] if u < .5 else t['orange']
        cap = 2.5 / width
        b += (f"<path d='M {at(u, v + e)} L {at(u, v - e)} M {at(u - cap, v + e)} L {at(u + cap, v + e)} M {at(u - cap, v - e)} L {at(u + cap, v - e)}' "
              f"stroke='{col}' stroke-width='1.3'/><circle cx='{left + u * width:.1f}' cy='{base - v * height / 1.21:.1f}' r='2.4' fill='{col}'/>")
    return b + text(600, y + 21, 'Uncertainty on every result', 13.5, ink, '600')


def cavity(key):
    t = T[key]
    W, H = 1200, 600
    xL, xR, cy = 400, 800, 262
    ry, rx = 100, 30                      # the mirror face, foreshortened
    b = (f"<defs>{t['bg']}"
         f"<linearGradient id='metalH' x1='0' x2='1'><stop offset='0' stop-color='{t['m1']}'/><stop offset='.35' stop-color='{t['mhi']}'/><stop offset='.6' stop-color='{t['m0']}'/><stop offset='1' stop-color='{t['m1']}'/></linearGradient>"
         f"<linearGradient id='metalV' x1='0' x2='0' y1='0' y2='1'><stop offset='0' stop-color='{t['mhi']}'/><stop offset='.5' stop-color='{t['m0']}'/><stop offset='1' stop-color='{t['m1']}'/></linearGradient>"
         f"<linearGradient id='plate' x1='0' x2='1' y1='0' y2='1'><stop offset='0' stop-color='{t['mhi']}'/><stop offset='.4' stop-color='{t['m0']}'/><stop offset='1' stop-color='{t['m1']}'/></linearGradient>"
         f"<radialGradient id='face' cx='38%' cy='30%' r='80%'><stop offset='0' stop-color='{t['g0']}'/><stop offset='.5' stop-color='{t['g1']}'/><stop offset='1' stop-color='{t['g2']}'/></radialGradient>"
         f"<radialGradient id='dish' cx='50%' cy='50%' r='50%'><stop offset='.55' stop-color='#000' stop-opacity='0'/><stop offset='1' stop-color='#000' stop-opacity='.28'/></radialGradient>"
         f"<linearGradient id='mode' gradientUnits='userSpaceOnUse' x1='{xL}' x2='{xR}' y1='0' y2='0'><stop offset='0' stop-color='{t['teal']}'/><stop offset='.5' stop-color='{t['violet']}'/><stop offset='1' stop-color='{t['orange']}'/></linearGradient>"
         f"<linearGradient id='glassL' x1='0' x2='1'><stop offset='0' stop-color='{t['g2']}'/><stop offset='.75' stop-color='{t['g0']}'/><stop offset='1' stop-color='{t['g1']}'/></linearGradient>"
         f"<linearGradient id='glassR' x1='1' x2='0'><stop offset='0' stop-color='{t['g2']}'/><stop offset='.75' stop-color='{t['g0']}'/><stop offset='1' stop-color='{t['g1']}'/></linearGradient>"
         f"<filter id='wash'><feColorMatrix type='saturate' values='0'/></filter>"
         f"<linearGradient id='top' x1='0' x2='0' y1='0' y2='1'><stop offset='0' stop-color='{t['table1']}'/><stop offset='1' stop-color='{t['table0']}'/></linearGradient>"
         f"<linearGradient id='front' x1='0' x2='0' y1='0' y2='1'><stop offset='0' stop-color='{t['table0']}'/><stop offset='1' stop-color='{t['table1']}'/></linearGradient>"
         f"<filter id='glow' x='-50%' y='-200%' width='200%' height='500%'><feGaussianBlur stdDeviation='10'/></filter>"
         f"<filter id='defocus' x='-20%' y='-60%' width='140%' height='220%'><feGaussianBlur stdDeviation='2.2'/></filter>"
         f"<filter id='bokeh' x='-100%' y='-100%' width='300%' height='300%'><feGaussianBlur stdDeviation='7'/></filter>"
         f"<filter id='soft' x='-50%' y='-80%' width='200%' height='260%'><feGaussianBlur stdDeviation='6'/></filter>"
         f"<filter id='shadow' x='-20%' y='-20%' width='140%' height='160%'><feDropShadow dx='0' dy='4' stdDeviation='6' flood-color='#000' flood-opacity='{t['shadow'] * .9}'/></filter></defs>"
         f"<rect width='{W}' height='{H}' fill='url(#bg)'/>")

    # optical table in perspective
    ty0, ty1 = 452, 516
    xa0, xb0, xa1, xb1 = 170, 1030, 70, 1130
    b += f"<polygon points='{xa0},{ty0} {xb0},{ty0} {xb1},{ty1} {xa1},{ty1}' fill='url(#top)' stroke='{t['edge']}'/>"
    for r in range(5):
        f = (r + 0.6) / 5.2
        y = ty0 + f * (ty1 - ty0)
        xa, xb = xa0 + f * (xa1 - xa0), xb0 + f * (xb1 - xb0)
        for i in range(30):
            b += f"<ellipse cx='{xa + (i + 0.5) * (xb - xa) / 30:.1f}' cy='{y:.1f}' rx='{2.2 + 1.4 * f:.1f}' ry='{1 + 0.7 * f:.1f}' fill='{t['hole']}' opacity='.8'/>"
    b += (f"<path d='M {xa1} {ty1} H {xb1} V 564 Q {xb1} 572 {xb1 - 8} 572 H {xa1 + 8} Q {xa1} 572 {xa1} 564 Z' fill='url(#front)' stroke='{t['edge']}'/>"
          f"<text x='600' y='545' text-anchor='middle' dominant-baseline='central' font-family='{F}' font-size='25' font-weight='700' fill='{t['ink']}'>Physics"
          f"<tspan font-size='18' font-weight='400' fill='{t['dim']}' dx='14'>invariants and exact cases</tspan></text>")

    # the mode, out of focus behind the words
    z0, z1 = xL - 10, xR + 10
    w = lambda x: 12 * math.sqrt(1 + ((x - 600) / 54.0) ** 2)
    xs = [z0 + i * (z1 - z0) / 400 for i in range(401)]
    env = 'M ' + ' L '.join(f"{x:.1f} {cy - w(x):.1f}" for x in xs) + ' L ' + ' L '.join(f"{x:.1f} {cy + w(x):.1f}" for x in reversed(xs)) + ' Z'
    k = 15 * math.pi / (z1 - z0)
    b += f"<path d='{env}' fill='url(#mode)' opacity='{t['beam'] * 1.1}' filter='url(#glow)'/><path d='{env}' fill='url(#mode)' opacity='{t['beam'] * .4}' filter='url(#defocus)'/>"
    for sgn, op in ((1, .75), (-1, .3)):
        p = 'M ' + ' L '.join(f"{x:.1f} {cy + sgn * w(x) * math.sin(k * (x - z0)):.1f}" for x in xs)
        b += f"<path d='{p}' fill='none' stroke='url(#mode)' stroke-width='2.4' opacity='{op}' stroke-linejoin='round' filter='url(#defocus)'/>"
    b += (f"<circle cx='600' cy='{cy}' r='30' fill='{t['violet']}' opacity='{.45 if key == 'dark' else .22}' filter='url(#bokeh)'/>"
          f"<circle cx='600' cy='{cy}' r='13' fill='#ffffff' opacity='{.5 if key == 'dark' else .9}' filter='url(#bokeh)'/>")

    # mirrors: plano-concave glass seen side on, in a bar mount, on a round post and disc base
    hh = 104
    for x, s, col, g in ((xL, -1, t['teal'], 'glassL'), (xR, 1, t['orange'], 'glassR')):
        back = x + s * 30
        px = x + s * 44
        b += (f"<ellipse cx='{px}' cy='487' rx='62' ry='11' fill='#000' opacity='{t['shadow'] * .7}' filter='url(#soft)'/>"
              f"<path d='M {px - 40} 474 v 9 a 40 9 0 0 0 80 0 v -9 Z' fill='url(#metalH)' stroke='{t['edge']}' stroke-width='.6'/>"
              f"<ellipse cx='{px}' cy='474' rx='40' ry='9' fill='url(#metalV)' stroke='{t['edge']}' stroke-width='.6'/>"
              f"<path d='M {px - 9} {cy + hh} V 474 a 9 2.6 0 0 0 18 0 V {cy + hh} Z' fill='url(#metalH)' stroke='{t['edge']}' stroke-width='.5'/>"
              f"<rect x='{min(back, back + s * 28)}' y='{cy - hh - 14}' width='28' height='{2 * hh + 28}' rx='6' fill='url(#metalH)' stroke='{t['edge']}'/>")
        for yy in (cy - hh + 6, cy + hh - 6):
            b += f"<rect x='{min(back + s * 28, back + s * 40)}' y='{yy - 5}' width='12' height='10' rx='2' fill='{t['m0']}' stroke='{t['edge']}' stroke-width='.6'/>"
        b += (f"<path d='M {x} {cy - hh} Q {x + s * 24} {cy} {x} {cy + hh} L {back} {cy + hh} L {back} {cy - hh} Z' fill='url(#{g})' stroke='{t['g2']}' stroke-width='1' filter='url(#shadow)'/>"
              f"<path d='M {x} {cy - hh} Q {x + s * 24} {cy} {x} {cy + hh}' fill='none' stroke='{col}' stroke-width='4' stroke-linecap='round'/>"
              f"<path d='M {x + s * 14} {cy - hh + 12} Q {x + s * 30} {cy - 30} {x + s * 22} {cy - 6}' fill='none' stroke='#ffffff' stroke-width='2.5' opacity='.55' stroke-linecap='round'/>")

    logo = (BRAND / f"levisim_logo_{'dark' if key == 'dark' else 'light'}.svg").as_uri()
    b += (f"<image href='{logo}' x='338' y='38' width='194' height='54' opacity='.28' filter='url(#wash)'/>"
          f"<text x='548' y='66' dominant-baseline='central' font-family='{F}' font-size='25' font-weight='600' font-style='italic' fill='{t['dim']}' opacity='.6' letter-spacing='.2'>design philosophy</text>")
    # the purpose, held in the trap
    halo = f"stroke='{t['halo']}' stroke-width='7' stroke-linejoin='round' paint-order='stroke' stroke-opacity='.55'"
    b += text(600, cy - 4, 'Play, learn, research', 33, t['ink'], '700', f"letter-spacing='-0.6' {halo}", 'Inter Display, Inter')
    b += text(600, cy + 66, 'Take control at any layer', 18, t['violet'], '600', halo)
    b += screen(key, t)

    # the two sets of principles, each wired to its mirror
    for x0, s, col, lab, items, mx in ((48, -1, t['teal'], 'Verification', V, xL - 58), (872, 1, t['orange'], 'Engineering', E, xR + 58)):
        cw, ch = 280, 68
        b += text(x0 + cw / 2, 116, lab.upper(), 17, col, '700', "letter-spacing='3'")
        for i, it in enumerate(items):
            y = cy - 122 + i * 88
            ex = x0 + cw if s < 0 else x0
            b += (f"<path d='M {ex} {y + ch / 2} C {(ex + mx) / 2} {y + ch / 2}, {(ex + mx) / 2} {cy}, {mx} {cy}' fill='none' stroke='{col}' stroke-width='1.4' opacity='.6'/>"
                  f"<rect x='{x0}' y='{y}' width='{cw}' height='{ch}' rx='10' fill='{t['card']}' stroke='{t['edge']}' filter='url(#shadow)'/>"
                  f"<rect x='{ex - (5 if s < 0 else 0)}' y='{y + 12}' width='5' height='{ch - 24}' rx='2.5' fill='{col}'/>"
                  f"{text(x0 + cw / 2, y + ch / 2, it, 17, t['ink'])}")
    return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 14 {W} {H - 14}' width='{W}' height='{H - 14}'>{b}</svg>", W, H - 14


if __name__ == '__main__':
    for key, name in (('white', 'light'), ('dark', 'dark')):
        svg, W, H = cavity(key)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / f'philosophy_{name}.svg'
            source.write_text(svg, encoding='utf-8')
            subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--hide-scrollbars', '--force-device-scale-factor=2',
                            f'--window-size={W},{H}', f"--screenshot={BRAND / f'philosophy_{name}.png'}", source.as_uri()], capture_output=True, timeout=120, check=True)
        print(f'wrote {BRAND / f"philosophy_{name}.png"}')
