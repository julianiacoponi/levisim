"""Tests of the landing page of the web labs (levisim/web/static/index.html): one card per lab with
its rendered preview and its papers, a Papers section generated from shared/references.js, and
the light and dark themes"""

import mimetypes
import re
import struct
from html.parser import HTMLParser
from pathlib import Path

import pytest

from levisim.web.server import STATIC_DIR, dispatch_request

LABS = ('free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap', 'two_tone_entanglement',
        'dark_focus_tweezer')
MAX_PREVIEW_BYTES = 120_000


def _page() -> str:
    return (STATIC_DIR / 'index.html').read_text(encoding='utf-8')


def _references() -> list[dict]:
    """The records of shared/references.js (key, authors, title, journal, doi, labs)."""
    source = (STATIC_DIR / 'shared' / 'references.js').read_text(encoding='utf-8')
    records = []
    for block in re.findall(r'\{\s*key:(.*?)\n  \}', source, flags=re.S):
        rec = {'key': re.match(r"\s*'([^']+)'", block).group(1)}
        for field in ('authors', 'title', 'journal', 'doi'):
            rec[field] = re.search(rf"{field}: '([^']+)'", block).group(1)
        rec['labs'] = re.findall(r"'([a-z_]+)'", re.search(r'labs: \[([^\]]*)\]', block).group(1))
        rec['core'] = bool(re.search(r'\n\s*core: true,', block))
        nb_single = re.search(r"notebook: '([^']+)'", block)
        nb_multi = re.findall(r"path: '([^']+)'", block)
        rec['notebooks'] = ([nb_single.group(1)] if nb_single else []) + nb_multi
        records.append(rec)
    return records


def _cards(page: str) -> dict[str, str]:
    """Each card's HTML, by the lab it links to."""
    cards = re.findall(r'<article class="card".*?</article>', page, flags=re.S)
    out = {}
    for card in cards:
        lab = re.search(r'<a class="card-link" href="\./([a-z_]+)/"', card).group(1)
        out[lab] = card
    return out


def _webp_size(data: bytes) -> tuple[int, int]:
    assert data[:4] == b'RIFF' and data[8:12] == b'WEBP'
    chunk = data[12:16]
    if chunk == b'VP8 ':
        w, h = struct.unpack('<HH', data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if chunk == b'VP8L':
        b = data[21:25]
        w = 1 + (((b[1] & 0x3F) << 8) | b[0])
        h = 1 + (((b[3] & 0x0F) << 10) | (b[2] << 2) | ((b[1] & 0xC0) >> 6))
        return w, h
    if chunk == b'VP8X':
        return 1 + int.from_bytes(data[24:27], 'little'), 1 + int.from_bytes(data[27:30], 'little')
    raise AssertionError(f'unknown WebP chunk {chunk!r}')


def test_landing_page_has_one_card_per_lab_with_a_small_preview():
    page = _page()
    cards = _cards(page)
    assert sorted(cards) == sorted(LABS)
    for lab, card in cards.items():
        src = re.search(r'<img src="\./landing/([a-z_]+\.webp)" width="960" height="600"', card).group(1)
        assert src == f'{lab}.webp'
        assert re.search(r'alt="[^"]{30,}"', card), lab
        image = STATIC_DIR / 'landing' / src
        data = image.read_bytes()
        assert len(data) <= MAX_PREVIEW_BYTES, (lab, len(data))
        assert _webp_size(data) == (960, 600)
        # each card has an accent colour of its own
        assert re.search(r'style="--accent: #[0-9a-f]{6}; --accent2: #[0-9a-f]{6};"', card)
    accents = re.findall(r'--accent: (#[0-9a-f]{6});', page)
    assert len(set(accents)) == len(LABS)
    # the server sends the previews as images
    status, ctype, body, _ = dispatch_request('GET', '/landing/paul_trap.webp')
    assert status == 200 and body[:4] == b'RIFF'
    if mimetypes.guess_type('x.webp')[0] == 'image/webp':   # Python 3.11+, or a system mime.types
        assert ctype == 'image/webp'


def test_cards_cite_their_labs_papers_as_first_author_year():
    refs = _references()
    cards = _cards(_page())
    for lab, card in cards.items():
        cited = re.findall(r'<a class="paper kind-\w+" href="https://doi\.org/([^"]+)"[^>]*>([^<]+)</a>', card)
        # the card cites the papers its models are built on directly, then links to the rest
        core = [r for r in refs if lab in r['labs'] and r['core']]
        assert cited == [(r['doi'], r['key']) for r in core], lab
        more = sum(1 for r in refs if lab in r['labs']) - len(core)
        assert 'href="#papers"' in card and f'+{more} more' in card, lab
    for r in refs:
        assert re.fullmatch(r"(?:(?:van|von|de|del|la|der) )*[A-Z][^\W\d_]+(?:[-’' ][^\W\d_]+)* \d{4}[a-z]?", r['key']), r['key']


def test_every_reference_notebook_exists_on_disk():
    """Every Jupyter notebook path referenced in shared/references.js must exist under notebooks/."""
    nb_root = Path(__file__).resolve().parents[1] / 'notebooks'
    refs = _references()
    linked = [(r['key'], nb) for r in refs for nb in r['notebooks']]
    assert len(linked) >= 25, f'expected >= 25 notebook links, found {len(linked)}'
    missing = [(key, nb) for key, nb in linked if not (nb_root / nb).is_file()]
    assert not missing, f'missing notebooks referenced in references.js: {missing}'


def test_papers_section_lists_every_reference_in_full():
    page = _page()
    section = re.search(r'<section class="refs" id="papers".*?</section>', page, flags=re.S).group(0)
    import html
    text = html.unescape(section)
    refs = _references()
    assert len(refs) >= 8
    for r in refs:
        assert f'href="https://doi.org/{r["doi"]}"' in section, r['key']
        for field in ('key', 'authors', 'title', 'journal'):
            assert r[field] in text, (r['key'], field)
    assert section.count('<li id="ref-') == len(refs)


def test_landing_page_links_the_research_groups():
    page = _page()
    section = re.search(r'<section class="refs groups" id="groups".*?</section>', page, flags=re.S).group(0)
    links = re.findall(r'<li><a href="(https://[^"]+)" target="_blank" rel="noopener">', section)
    assert len(links) >= 10
    for site in ('ucloptomechanics.com', 'romeroisartgroup.com', 'univie.ac.at', 'ethz.ch', 'kcl.ac.uk', 'warwick.ac.uk'):
        assert any(site in u for u in links), site


def test_landing_page_has_no_prr_or_underscore_subscripts():
    page = _page()
    assert 'PRR' not in page
    assert 'href="./ux/"' not in page

    class Text(HTMLParser):
        def __init__(self):
            super().__init__()
            self.skip = 0
            self.parts = []

        def handle_starttag(self, tag, attrs):
            if tag in ('script', 'style'):
                self.skip += 1
            for name, value in attrs:
                if name in ('alt', 'title', 'aria-label') and value:
                    self.parts.append(value)

        def handle_endtag(self, tag):
            if tag in ('script', 'style'):
                self.skip -= 1

        def handle_data(self, data):
            if not self.skip:
                self.parts.append(data)

    parser = Text()
    parser.feed(page)
    visible = ' '.join(parser.parts)
    assert not re.search(r'[A-Za-zΩωΔγνθ]_[A-Za-z0-9{+−-]', visible), re.findall(r'\S*_\S*', visible)


def test_landing_page_follows_the_theme_and_respects_reduced_motion():
    page = _page()
    assert "localStorage.getItem('levisim_web_theme')" in page
    assert "localStorage.setItem('levisim_web_theme', mode)" in page
    assert "matchMedia('(prefers-color-scheme: light)')" in page
    assert '@media (prefers-color-scheme: light)' in page and 'body:not(.theme-dark)' in page
    assert 'body.theme-light {' in page
    reduced = page.split('@media (prefers-reduced-motion: reduce)')[1].split('\n    }\n')[0]
    assert 'transition: none' in reduced and 'transform: none' in reduced


def test_landing_previews_ship_with_the_package():
    tomllib = pytest.importorskip('tomllib')
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / 'levisim' / 'web' / 'pyproject.toml').read_text(encoding='utf-8'))
    data = pyproject['tool']['setuptools']['package-data']['levisim.web']
    assert 'static/landing/*' in data
    shipped = sorted(p.name for p in (STATIC_DIR / 'landing').iterdir())
    assert shipped == sorted([f'{lab}.webp' for lab in LABS] + [f'{lab}_loop.webp' for lab in LABS])


@pytest.mark.parametrize('lab', LABS)
def test_every_card_link_resolves_to_a_lab_page(lab):
    status, ctype, body, _ = dispatch_request('GET', f'/{lab}/')
    assert status == 200 and 'text/html' in ctype


def test_landing_page_counts_six_labs():
    """The hero and the description count the labs there are, and the grid fills whole rows of three"""
    page = _page()
    assert len(_cards(page)) == len(LABS) == 6
    assert 'six different ways' in page and 'content="Six interactive 3D laboratories' in page
    assert not re.search(r'\b[Ff]ive\b', page)
    assert 'grid-template-columns: repeat(auto-fill, minmax(330px, 1fr))' in page and 'max-width: 1180px' in page
    # the labs' own logo (levilabs, in the spectrum of the six labs) and its favicons
    for asset in ('./brand/levilabs_favicon.ico', './brand/levilabs_favicon.svg'):
        assert asset in page
    # the logo is drawn inline: |levisim>, which becomes |levilabs> on hover (sim lifted away, labs lowered in)
    assert page.count('class="lg-logo on-') == 2 and "logo.classList.add('play')" in page
    assert '.play #lgd .lg-out {' in page and '.play #lgd .lg-in {' in page


def test_papers_section_is_grouped_by_kind_without_the_first_author_year_note():
    page = _page()
    assert 'cited in the labs as First Author Year' not in page
    section = re.search(r'<section class="refs" id="papers".*?</section>', page, flags=re.S).group(0)
    kinds = re.findall(r'<details class="ref-group kind-(\w+)" open>\s*<summary class="ref-kind"><span class="paper-kind kind-\1">', section)
    assert kinds == ['experiment', 'proposal', 'foundation']
    # each kind is a timeline, newest first, with each year marked once
    for kind in kinds:
        part = re.search(rf'<ol class="reflist timeline kind-{kind}">(.*?)</ol>', section, flags=re.S).group(1)
        years = [int(y) for y in re.findall(r'data-year="(\d{4})"', part)]
        assert years == sorted(years, reverse=True)
        assert re.findall(r'<span class="tl-year" aria-hidden="true">(\d{4})</span>', part) == [str(y) for y in sorted(set(years), reverse=True)]
    # each card's paper chips are the papers its models are built on, each coloured by its kind
    refs = _references()
    for lab, card in _cards(page).items():
        chips = re.findall(r'<a class="paper kind-(\w+)" href="https://doi.org/([^"]+)"', card)
        assert sorted(doi for _, doi in chips) == sorted(r['doi'] for r in refs if lab in r['labs'] and r['core']), lab


def test_paper_summaries_span_the_card_and_the_theme_button_has_the_labs_icons():
    page = _page()
    # the <details> of each paper fills its card instead of the narrow column of the key
    assert 'ol.reflist details.more { grid-column: 1 / -1;' in page
    # the theme button shows a moon (darkroom) or a sun (studio light), as in the labs
    assert 'class="mode-btn icon-mode"' in page and 'Mode: Dark' not in page
    assert "btn.innerHTML = light ? SUN : MOON;" in page
