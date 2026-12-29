"""
The logo and the favicon: where they are linked, that they ship, and that the tracked files are current

The brand files are drawn by ``docs/brand/make_brand_assets.py`` into ``docs/_static/brand/`` (the
documentation site, the README and the PyPI page use them). ``levisim-labs`` cannot read ``docs/``, so the
package holds copies of the favicon and of the two full logos under ``levisim/web/static/``. These tests
keep the two sets from drifting apart and the web labs from losing their favicon:

- every page under ``levisim/web/static/`` links the favicon (a lab added later fails here until it does);
- every file under ``levisim/web/static/`` is covered by the package-data globs, so it is in the wheel;
- the copies are byte-identical to the canonical files, and the generator still draws the tracked SVGs;
- ``levisim-labs`` serves the icons, ``/favicon.ico`` included;
- the helpers that ``docs/check_favicons.py`` and the docs build use find, and fix, a page without a link.
"""
import importlib.util
import re
import struct
from importlib import resources
from pathlib import Path, PurePosixPath

import pytest

from levisim.web.server import STATIC_DIR, dispatch_request

REPO_ROOT = Path(__file__).resolve().parent.parent
BRAND_DIR = REPO_ROOT / 'docs' / '_static' / 'brand'
ICONS = ('favicon.svg', 'favicon.ico', 'apple-touch-icon.png')
LABS_ICONS = ('levilabs_favicon.svg', 'levilabs_favicon.ico', 'apple-touch-icon.png')

# docs/ is in a clone but not in the source distribution, which does carry tests/
pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / 'docs' / 'brand').is_dir(), reason='needs docs/ (a clone of the repository)',
)
HOW_TO_LINK = (
    'Every page under levisim/web/static/ needs the three favicon links in its <head> '
    '(copy them from another lab page; docs/brand/README.md explains them):\n'
)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def favicons():
    """docs/_ext/favicons.py: the icon-link helpers of the docs build and of docs/check_favicons.py"""
    return load_module(REPO_ROOT / 'docs' / '_ext' / 'favicons.py', 'levisim_docs_favicons')


@pytest.fixture(scope='module')
def generator():
    """docs/brand/make_brand_assets.py (importing it needs matplotlib only)"""
    return load_module(REPO_ROOT / 'docs' / 'brand' / 'make_brand_assets.py', 'levisim_make_brand_assets')


def read_labs_pyproject():
    """levisim/web/pyproject.toml: the web labs are the distribution `levisim-labs`"""
    try:
        import tomllib  # Python 3.11+
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip('tomli')
    with open(REPO_ROOT / 'levisim' / 'web' / 'pyproject.toml', 'rb') as file:
        return tomllib.load(file)


def read_pyproject():
    try:
        import tomllib  # Python 3.11+
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip('tomli')
    with open(REPO_ROOT / 'pyproject.toml', 'rb') as file:
        return tomllib.load(file)


# ----------------------------------------------------------------------------------------------
# the web labs
# ----------------------------------------------------------------------------------------------
def test_every_web_lab_page_links_the_favicon(favicons):
    pages, problems = favicons.site_problems(STATIC_DIR)
    assert pages >= 7, 'the lab portal and the six labs'
    assert not problems, HOW_TO_LINK + '\n'.join(problems)
    for page in sorted(STATIC_DIR.rglob('*.html')):
        links, _ = favicons.icon_links(page.read_text(encoding='utf-8'))
        linked = {PurePosixPath(href).name for _, href in links}
        # the web labs wear levilabs' favicon (the focus-v in the labs' spectrum), from static/brand/
        missing = set(LABS_ICONS) - linked
        assert not missing, HOW_TO_LINK + f'{page.relative_to(STATIC_DIR)} does not link {sorted(missing)}'
        assert (STATIC_DIR / 'brand' / 'levilabs_favicon.svg').is_file()


def test_lab_portal_shows_the_logo_in_both_themes():
    portal = (STATIC_DIR / 'index.html').read_text(encoding='utf-8')
    # inline, so that it can play |levisim> becoming |levilabs> on hover; one drawing per theme
    assert 'id="lgd" class="lg-logo on-dark"' in portal and 'id="lgl" class="lg-logo on-light"' in portal
    for name in ('brand/levilabs_logo_dark.svg', 'brand/levilabs_logo_light.svg'):
        assert (STATIC_DIR / name).is_file()


def test_every_web_lab_file_is_listed_in_package_data():
    """A file under levisim/web/static/ that no package-data glob matches would be missing from the wheel"""
    globs = read_labs_pyproject()['tool']['setuptools']['package-data']['levisim.web']
    package = REPO_ROOT / 'levisim' / 'web'         # the checkout: an installed package lacks the files that no glob matches
    unlisted = [
        path.relative_to(package).as_posix()
        for path in sorted((package / 'static').rglob('*'))
        if path.is_file() and path.name != '.DS_Store'
        and not any(PurePosixPath(path.relative_to(package).as_posix()).match(glob) for glob in globs)
    ]
    assert not unlisted, f'add a glob for these to [tool.setuptools.package-data] in levisim/web/pyproject.toml: {unlisted}'


def test_icons_and_logos_are_package_resources():
    static = resources.files('levisim.web') / 'static'
    for name in (*ICONS, 'brand/levisim_logo_light.svg', 'brand/levisim_logo_dark.svg'):
        assert (static / name).is_file(), name


@pytest.mark.parametrize(('route', 'content_type'), [
    ('/favicon.ico', 'image/x-icon'),
    ('/favicon.svg', 'image/svg+xml'),
    ('/apple-touch-icon.png', 'image/png'),
    ('/brand/levisim_logo_dark.svg', 'image/svg+xml'),
])
def test_levisim_web_serves_the_icons(route, content_type):
    status, served_type, body, _ = dispatch_request('GET', route)
    assert status == 200
    assert served_type == content_type
    assert body == (STATIC_DIR / route.lstrip('/')).read_bytes()


# ----------------------------------------------------------------------------------------------
# the tracked files
# ----------------------------------------------------------------------------------------------
def test_tracked_brand_files_are_what_the_generator_draws(generator):
    """Each tracked SVG is the generator's drawing, and each copy in the package is byte-identical"""
    # the letters are glyph outlines from matplotlib's text-to-path: matplotlib 3.8.4 and 3.11.2 both draw the
    # tracked files byte for byte, and the comparison allows a coordinate to round differently elsewhere
    problems = generator.check_repo_files()
    assert not problems, '\n'.join([*problems, 'Regenerate with: python docs/brand/make_brand_assets.py'])


def test_package_copies_are_byte_identical(generator):
    assert set(generator.WEB_COPIES) >= set(ICONS)
    for name, copy in generator.WEB_COPIES.items():
        assert (STATIC_DIR / copy).read_bytes() == (BRAND_DIR / name).read_bytes(), f'{copy} differs from {name}'


def test_tracked_svgs_are_self_contained():
    """Outlines and gradients only: no font, no embedded raster, no filter, no external reference"""
    svgs = sorted(BRAND_DIR.glob('*.svg'))
    assert len(svgs) == 5
    for path in svgs:
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'<(text|image|filter|script|style)\b', text), path.name
        assert not re.search(r'href="(?!#)', text), path.name
        assert path.stat().st_size < 40_000, path.name


def test_favicon_ico_holds_16_32_and_48_pixels():
    data = (BRAND_DIR / 'favicon.ico').read_bytes()
    reserved, kind, count = struct.unpack_from('<HHH', data, 0)
    assert (reserved, kind) == (0, 1)
    sizes = sorted(struct.unpack_from('<B', data, 6 + 16 * k)[0] for k in range(count))
    assert sizes == [16, 32, 48]


def test_readmes_point_at_tracked_logo_files():
    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    for name in ('levisim_logo_light.svg', 'levisim_logo_dark.svg'):
        assert f'docs/_static/brand/{name}' in readme
        assert (BRAND_DIR / name).is_file()
    # PyPI renders neither SVG nor relative paths
    pypi = (REPO_ROOT / 'PYPI_README.md').read_text(encoding='utf-8')
    urls = re.findall(r'<img src="([^"]+)"', pypi)
    assert urls, 'PYPI_README.md shows the logo'
    for url in urls:
        prefix = 'https://raw.githubusercontent.com/julianiacoponi/levisim/main/'
        assert url.startswith(prefix) and url.endswith('.png'), url
        assert (REPO_ROOT / url[len(prefix):]).is_file(), url


# ----------------------------------------------------------------------------------------------
# the checks of the built site (docs/_ext/favicons.py, docs/check_favicons.py)
# ----------------------------------------------------------------------------------------------
def page(head=''):
    return f'<!DOCTYPE html><html><head><title>t</title>{head}</head><body></body></html>'


@pytest.fixture
def site(tmp_path):
    """A small built site: the icons, a linked page, an unlinked one two folders down, and a fragment"""
    icons = tmp_path / '_static' / 'brand'
    icons.mkdir(parents=True)
    for name in ICONS:
        (icons / name).write_bytes((BRAND_DIR / name).read_bytes())
    (tmp_path / 'index.html').write_text(page('<link rel="shortcut icon" href="_static/brand/favicon.svg">'))
    (tmp_path / 'a' / 'b').mkdir(parents=True)
    (tmp_path / 'a' / 'b' / 'standalone.html').write_text(page())
    (tmp_path / 'fragment.html').write_text('<div>included by a page</div>')
    return tmp_path


def test_a_page_without_an_icon_link_is_reported_and_then_linked(favicons, site):
    pages, problems = favicons.site_problems(site)
    assert pages == 2, 'the fragment has no <head> and is not a page'
    assert problems == ['a/b/standalone.html: no <link rel="icon"> in its <head>']

    assert favicons.link_standalone_pages(site) == ['a/b/standalone.html']
    links, _ = favicons.icon_links((site / 'a' / 'b' / 'standalone.html').read_text())
    assert ('icon', '../../_static/brand/favicon.svg') in links
    assert ('apple-touch-icon', '../../_static/brand/apple-touch-icon.png') in links
    assert favicons.site_problems(site) == (2, [])
    assert favicons.link_standalone_pages(site) == [], 'a second pass changes nothing'


def test_a_link_to_a_missing_or_root_relative_icon_is_reported(favicons, site):
    (site / 'missing.html').write_text(page('<link rel="icon" href="nowhere/favicon.ico">'))
    (site / 'rooted.html').write_text(page('<link rel="icon" href="/favicon.ico">'))
    (site / 'absolute.html').write_text(page('<link rel="icon" href="https://example.org/favicon.ico">'))
    favicons.link_standalone_pages(site)
    _, problems = favicons.site_problems(site)
    assert len(problems) == 2
    assert 'missing.html' in problems[0] and 'not in the site' in problems[0]
    assert 'rooted.html' in problems[1] and 'root-relative' in problems[1]


def test_check_favicons_script_exit_codes(favicons, site):
    check = load_module(REPO_ROOT / 'docs' / 'check_favicons.py', 'levisim_check_favicons')
    assert check.main(['check_favicons.py', str(site)]) == 1
    favicons.link_standalone_pages(site)
    assert check.main(['check_favicons.py', str(site)]) == 0
    assert check.main(['check_favicons.py', str(site / 'no_such_folder')]) == 2
