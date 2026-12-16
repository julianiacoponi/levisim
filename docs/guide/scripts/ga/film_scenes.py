"""
Films the scenes of docs/ga/index.html as MP4, by stepping each scene's own clock

Each scene of the page has a scripted tour (`scene.tour(t)` in docs/ga/js/*.js). This script opens
the page in headless Chrome with the animation loop switched off (`window.GA_FILM`, which also
selects the night theme and leaves the play symbol out), shows one scene, steps its tour at 25
frames per second, reads each frame off the canvas and encodes with ffmpeg:

    docs/ga/media/<scene>.mp4    716 px wide, H.264
    docs/ga/media/<scene>.jpg    one still, for the contact sheet
    docs/ga/media/contact_sheet.jpg    the eleven stills side by side, for READMEs

Needs `playwright` (with Chrome or Chromium), `ffmpeg` and Pillow. Run from the repository root:

    python docs/guide/scripts/ga/film_scenes.py [focus scatter noise array dark paul magnetic traps binding libration gravity]
"""
import asyncio
import base64
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PAGE = ROOT / 'docs' / 'ga' / 'index.html'
MEDIA = ROOT / 'docs' / 'ga' / 'media'
FPS = 25
# scene key: (file name, the scene's #name on the page, time of the still [s])
SCENES = {
    'focus': ('tweezer_focus', 'tweezer-focus', 5.0), 'scatter': ('coherent_scattering', 'coherent-scattering', 1.0),
    'noise': ('directional_noise', 'directional-noise', 1.0), 'array': ('array_bright_mode', 'array-bright-mode', 2.0),
    'dark': ('dark_focus', 'dark-focus', 2.0), 'paul': ('paul_trap', 'paul-trap', 5.0),
    'magnetic': ('diamagnetic_levitation', 'diamagnetic-levitation', 3.0), 'traps': ('four_traps', 'four-traps', 2.0),
    'binding': ('optical_binding', 'optical-binding', 12.0), 'libration': ('libration', 'libration', 2.0),
    'gravity': ('gravity_entanglement', 'gravity-entanglement', 7.0),
}
# the order of the page's menu: traps, then the two cavity scenes, then forces and motions
SCENES = {key: SCENES[key] for key in ('focus', 'paul', 'magnetic', 'dark', 'traps', 'scatter', 'array', 'noise', 'binding', 'libration', 'gravity')}
NAMES = {key: value[0] for key, value in SCENES.items()}


async def film(scene, frames_dir):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        chrome = shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser')
        browser = await p.chromium.launch(executable_path=chrome, args=['--no-sandbox', '--allow-file-access-from-files'])
        page = await browser.new_page(viewport={'width': 390, 'height': 1400}, device_scale_factor=1)
        await page.add_init_script('window.GA_FILM = true; window.GA_FILM_SCALE = 2;')
        await page.goto(PAGE.as_uri() + '#' + SCENES[scene][1])
        await page.wait_for_function('window.GA && GA.scenes.%s' % scene)
        await page.evaluate('document.fonts.ready')
        duration = await page.evaluate('GA.scenes.%s.duration' % scene)
        count = round(duration * FPS)
        for k in range(count):
            data = await page.evaluate(
                '([name, t, dt]) => { GA.film(name, t, dt); return GA.scenes[name].canvas.toDataURL("image/jpeg", 0.93); }',
                [scene, k / FPS, 1 / FPS])
            (frames_dir / f'{k:05d}.jpg').write_bytes(base64.b64decode(data.split(',', 1)[1]))
        await browser.close()
    return count


def encode(scene, frames_dir):
    MEDIA.mkdir(parents=True, exist_ok=True)
    name = NAMES[scene]
    quiet = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(frames_dir / '%05d.jpg')]
    subprocess.run(quiet + ['-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '27', '-preset', 'slow',
                            '-movflags', '+faststart', str(MEDIA / f'{name}.mp4')], check=True)
    still = round(SCENES[scene][2] * FPS)
    shutil.copy(frames_dir / f'{still:05d}.jpg', MEDIA / f'{name}.jpg')
    print(f'{name}.mp4: {(MEDIA / f"{name}.mp4").stat().st_size / 1e6:.1f} MB')


def contact_sheet(height=420, gap=10):
    """The stills in two rows (the first one longer when their number is odd), each scaled to one height, on the night ground"""
    from PIL import Image
    stills = [MEDIA / f'{name}.jpg' for name in NAMES.values()]
    if not all(path.exists() for path in stills):
        return
    images = [Image.open(path).convert('RGB') for path in stills]
    images = [image.resize((round(image.width * height / image.height), height)) for image in images]
    first = (len(images) + 1) // 2
    rows = [images[:first], images[first:]]
    width = max(sum(image.width for image in row) + gap * (len(row) + 1) for row in rows)
    sheet = Image.new('RGB', (width, 2 * height + 3 * gap), (11, 15, 34))
    for index, row in enumerate(rows):
        x = (width - sum(image.width for image in row) - gap * (len(row) - 1)) // 2
        for image in row:
            sheet.paste(image, (x, gap + index * (height + gap)))
            x += image.width + gap
    sheet.save(MEDIA / 'contact_sheet.jpg', quality=86)
    print(f'contact_sheet.jpg: {(MEDIA / "contact_sheet.jpg").stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    for scene in (sys.argv[1:] or list(NAMES)):
        with tempfile.TemporaryDirectory() as tmp:
            frames = asyncio.run(film(scene, Path(tmp)))
            print(f'{scene}: {frames} frames')
            encode(scene, Path(tmp))
    contact_sheet()
