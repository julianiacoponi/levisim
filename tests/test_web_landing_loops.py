"""Tests of the landing page's hover loops: each lab card lays a strip of rendered frames, in which
the trapped particles move, exactly over the crop of its still round the particles, and steps
through it on hover or keyboard focus"""

import io
import re
import struct

import pytest

from levisim.web.server import STATIC_DIR, dispatch_request

LABS = ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement',
        'dark_focus_tweezer')
MAX_LOOP_BYTES = 60_000
STILL = (960, 600)


def _page() -> str:
    return (STATIC_DIR / 'index.html').read_text(encoding='utf-8')


def _loops() -> dict[str, dict]:
    """Each card's loop: its crop in % of the still, frame count, duration and strip image."""
    page = _page()
    out = {}
    for card in re.findall(r'<article class="card".*?</article>', page, flags=re.S):
        lab = re.search(r'<a class="card-link" href="\./([a-z_]+)/"', card).group(1)
        m = re.search(
            r'<div class="shot"><div class="frame"><img src="\./landing/(\w+)\.webp" width="960" height="600" class="still"[^>]*/>'
            r'<span class="loop" style="--x: ([\d.]+)%; --y: ([\d.]+)%; --w: ([\d.]+)%; --h: ([\d.]+)%; --n: (\d+); --t: ([\d.]+)s;" aria-hidden="true">'
            r'<img src="\./landing/(\w+)\.webp" width="(\d+)" height="(\d+)" alt="" decoding="async" '
            r'style="animation: lab-loop ([\d.]+)s steps\((\d+)\) infinite paused;" /></span></div></div>',
            card)
        assert m, lab
        still, x, y, w, h, n, t, strip, sw, sh, t_img, n_img = m.groups()
        # the image's own (paused) animation has the loop's duration and frame count
        assert (float(t_img), int(n_img)) == (float(t), int(n)), lab
        out[lab] = dict(still=still, x=float(x), y=float(y), w=float(w), h=float(h), n=int(n), t=float(t),
                        strip=strip, sw=int(sw), sh=int(sh))
    return out


def _webp_size(data: bytes) -> tuple[int, int]:
    assert data[:4] == b'RIFF' and data[8:12] == b'WEBP'
    chunk = data[12:16]
    if chunk == b'VP8 ':
        w, h = struct.unpack('<HH', data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if chunk == b'VP8L':
        b = data[21:25]
        return 1 + (((b[1] & 0x3F) << 8) | b[0]), 1 + (((b[3] & 0x0F) << 10) | (b[2] << 2) | ((b[1] & 0xC0) >> 6))
    if chunk == b'VP8X':
        return 1 + int.from_bytes(data[24:27], 'little'), 1 + int.from_bytes(data[27:30], 'little')
    raise AssertionError(f'unknown WebP chunk {chunk!r}')


def _travel(frames, np, ndimage) -> float:
    """Peak-to-peak travel, in pixels of the strip, of the moving bright blobs of a loop: each blob is
    found where the frames rise above their darkest (the background), and tracked by its brightness
    weighted centroid; the travel is the largest distance between two of a blob's centroids."""
    lum = np.stack([f @ np.array([0.2126, 0.7152, 0.0722]) for f in frames])
    fg = lum - lum.min(0)
    path = ndimage.gaussian_filter(fg.max(0), 1.0)
    blobs, nb = ndimage.label(path > 0.35 * path.max())
    yy, xx = np.indices(path.shape)
    best = 0.0
    for b in range(1, nb + 1):
        m = blobs == b
        if m.sum() < 6:
            continue
        w = np.where(m[None], fg, 0.0) ** 2
        if (w.sum(axis=(1, 2)) <= 0).any():
            continue
        cs = np.stack([(w * xx).sum(axis=(1, 2)), (w * yy).sum(axis=(1, 2))], axis=1) / w.sum(axis=(1, 2))[:, None]
        best = max(best, float(np.max(np.linalg.norm(cs[:, None] - cs[None], axis=-1))))
    return best


def test_every_card_has_a_loop_laid_exactly_over_its_still():
    loops = _loops()
    assert sorted(loops) == sorted(LABS)
    for lab, lp in loops.items():
        assert lp['still'] == lab and lp['strip'] == f'{lab}_loop'
        data = (STATIC_DIR / 'landing' / f'{lab}_loop.webp').read_bytes()
        assert len(data) <= MAX_LOOP_BYTES, (lab, len(data))
        width, height = _webp_size(data)
        assert (width, height) == (lp['sw'], lp['sh'])
        # n frames side by side, each the crop: its size in pixels of the 960 x 600 still
        assert 12 <= lp['n'] <= 32 and width % lp['n'] == 0
        fw = width // lp['n']
        assert abs(lp['w'] / 100 * STILL[0] - fw) < 0.01 and abs(lp['h'] / 100 * STILL[1] - height) < 0.01
        # inside the still, and small (a crop round the particles, not the whole picture)
        assert lp['x'] >= 0 and lp['y'] >= 0 and lp['x'] + lp['w'] <= 100.001 and lp['y'] + lp['h'] <= 100.001
        assert lp['w'] * lp['h'] < 0.12 * 100 * 100
        assert 0.5 <= lp['t'] <= 3.0
        status, _, body, _ = dispatch_request('GET', f'/landing/{lab}_loop.webp')
        assert status == 200 and body == data


def test_loops_start_on_the_still_and_move_the_particles():
    Image = pytest.importorskip('PIL.Image')
    np = pytest.importorskip('numpy')
    ndimage = pytest.importorskip('scipy.ndimage')
    for lab, lp in _loops().items():
        still = np.asarray(Image.open(STATIC_DIR / 'landing' / f'{lab}.webp').convert('RGB'), dtype=float)
        strip = np.asarray(Image.open(io.BytesIO((STATIC_DIR / 'landing' / f'{lab}_loop.webp').read_bytes())).convert('RGB'), dtype=float)
        n, fh = lp['n'], strip.shape[0]
        fw = strip.shape[1] // n
        x0, y0 = round(lp['x'] / 100 * STILL[0]), round(lp['y'] / 100 * STILL[1])
        crop = still[y0:y0 + fh, x0:x0 + fw]
        frames = [strip[:, k * fw:(k + 1) * fw] for k in range(n)]
        # frame 0 is the still under the overlay (up to the strip's own compression)
        assert np.abs(frames[0] - crop).mean() < 4.0, lab
        # the particles move: every later frame differs from the first somewhere, by a lot
        moved = [np.abs(f - frames[0]).max() for f in frames[1:]]
        assert min(moved) > 40, (lab, moved)
        # by a lot: the particles travel at least 10 px peak to peak on a 380 px wide card
        travel_px = _travel(frames, np, ndimage)
        on_card = travel_px * (lp['w'] / 100 * STILL[0] / fw) * 380 / STILL[0]
        assert on_card >= 10, (lab, round(travel_px, 1), round(on_card, 1))
        # and the edges, which the mask fades out, stay as in the still
        edge = np.concatenate([f[:3].ravel() for f in frames] + [f[-3:].ravel() for f in frames])
        ref = np.concatenate([crop[:3].ravel()] * n + [crop[-3:].ravel()] * n)
        assert np.abs(edge - ref).mean() < 6.0, lab


def test_loops_play_on_hover_and_focus():
    page = _page()
    css = page.split('<style>')[1].split('</style>')[0]
    assert '@keyframes lab-loop { to { transform: translateX(-100%); } }' in css
    # each strip's animation is set on the image itself, paused; pointing at the card only sets it running
    assert '.card:hover .shot .loop img, .card:focus-within .shot .loop img { animation-play-state: running !important; }' in css
    assert 'steps(var(' not in css
    assert '.card:hover .shot .loop, .card:focus-within .shot .loop { opacity: 1; }' in css
    assert 'width: calc(var(--n) * 100%)' in css and 'mask-image: radial-gradient(' in css
    # the loop zooms with the still: both are in the frame that the hover scales
    assert '.card:hover .shot .frame, .card:focus-within .shot .frame { transform: scale(1.06);' in css
    # under reduced motion the card neither lifts nor zooms, but the loop, which plays only while the
    # visitor points at the card, still shows
    reduced = css.split('@media (prefers-reduced-motion: reduce)')[1].split('\n    }\n')[0]
    assert '.card:hover, .card:focus-within { transform: none; }' in reduced
    assert '.shot .loop' not in reduced
    # the cards stay keyboard-reachable: the whole-card link takes the focus that starts the loop
    assert page.count('<a class="card-link" href="./') == len(LABS)
