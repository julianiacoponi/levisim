"""
Sphinx extension: every page of the built site gets the levisim favicon

The site is a project page (https://julianiacoponi.github.io/levisim/), so a browser's default request for
``/favicon.ico`` at the root of the host finds nothing: each page needs its own ``<link rel="icon">`` whose
``href`` resolves from that page. Three kinds of page end up in the build:

- the Sphinx pages. The theme writes the link to ``html_favicon`` (the SVG); `add_icon_links` adds the
  ``.ico`` fallback for browsers without SVG favicons and the apple-touch icon;
- the web labs, which ``docs/conf.py`` copies from ``levisim/web/static/`` into ``labs/``. They carry their
  own links, relative to their own copies of the icons, because ``levisim-labs`` serves the same files
  locally (``tests/test_brand.py`` fails if a lab page has none);
- any other standalone HTML page that a build step writes. `link_standalone_pages` runs when the build has
  finished and gives every page that still has no icon link the three links, relative to that page.

``docs/check_favicons.py`` uses `site_problems` to check the result: it fails the docs workflow if a page
has no icon link or a link points at a file that is not there.
"""
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

# the icons, in the site's _static/brand/ (docs/_static/brand/, drawn by docs/brand/make_brand_assets.py)
ICON_DIR = '_static/brand'
ICON_LINKS = (
    '<link rel="icon" href="{prefix}favicon.ico" sizes="16x16 32x32 48x48"/>',
    '<link rel="icon" href="{prefix}favicon.svg" type="image/svg+xml"/>',
    '<link rel="apple-touch-icon" href="{prefix}apple-touch-icon.png"/>',
)
# rel values that make a <link> an icon link
ICON_RELS = {'icon', 'apple-touch-icon'}
_HEAD_END = re.compile(r'</head\s*>', re.IGNORECASE)


class IconLinks(HTMLParser):
    """Collects ``(rel, href)`` of the icon links of one page, and whether the page has a ``<head>``"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.has_head = False

    def handle_starttag(self, tag, attrs):
        if tag == 'head':
            self.has_head = True
        if tag != 'link':
            return
        attrs = dict(attrs)
        rels = set((attrs.get('rel') or '').lower().split())  # "shortcut icon" is two tokens
        if rels & ICON_RELS and attrs.get('href'):
            self.links.append((' '.join(sorted(rels)), attrs['href']))

    handle_startendtag = handle_starttag


def icon_links(html):
    """``(links, has_head)`` of a page's HTML: its icon links as ``(rel, href)``, and whether it has a ``<head>``"""
    parser = IconLinks()
    parser.feed(html)
    return parser.links, parser.has_head


def page_problems(page, site):
    """What is wrong with the icon links of one page of the site at `site` (an empty list if nothing is)"""
    links, has_head = icon_links(page.read_text(encoding='utf-8', errors='replace'))
    name = page.relative_to(site).as_posix()
    if not has_head:
        return []  # a fragment that other pages include, not a page a browser opens
    if not any('icon' in rel.split() for rel, _ in links):
        return [f'{name}: no <link rel="icon"> in its <head>']
    problems = []
    for rel, href in links:
        url = urlsplit(href)
        if url.scheme or url.netloc:
            continue  # an absolute URL: not checked
        if url.path.startswith('/'):
            problems.append(f'{name}: {rel} link {href!r} is root-relative, which breaks under /levisim/')
            continue
        target = Path(os.path.normpath(page.parent / unquote(url.path)))
        if not target.is_file():
            problems.append(f'{name}: {rel} link {href!r} points at a file that is not in the site')
    return problems


def site_problems(site):
    """
    Checks the icon links of every ``.html`` page under `site`

    Returns ``(pages, problems)``: the number of pages checked (files without a ``<head>`` are fragments and
    are not counted), and one line per page without an icon link and per icon link whose target is missing.
    """
    site = Path(site)
    pages, problems = 0, []
    for page in sorted(site.rglob('*.html')):
        if not icon_links(page.read_text(encoding='utf-8', errors='replace'))[1]:
            continue
        pages += 1
        problems += page_problems(page, site)
    return pages, problems


def links_for(page, site):
    """The three icon links for the page at `page`, relative to it, as one string"""
    prefix = Path(os.path.relpath(Path(site) / ICON_DIR, Path(page).parent)).as_posix() + '/'
    return ''.join(link.format(prefix=prefix) for link in ICON_LINKS)


def link_standalone_pages(site):
    """
    Adds the icon links to every page under `site` that has a ``<head>`` and no icon link yet

    Returns the pages it changed (paths relative to `site`). The Sphinx pages and the web labs have their
    links already, so this only touches standalone pages written by other build steps.
    """
    site = Path(site)
    changed = []
    for page in sorted(site.rglob('*.html')):
        html = page.read_text(encoding='utf-8', errors='replace')
        links, has_head = icon_links(html)
        if not has_head or any('icon' in rel.split() for rel, _ in links):
            continue
        new_html, count = _HEAD_END.subn(lambda match: links_for(page, site) + match.group(0), html, count=1)
        if count:
            page.write_text(new_html, encoding='utf-8')
            changed.append(page.relative_to(site).as_posix())
    return changed


def add_icon_links(app, pagename, templatename, context, doctree):
    """Adds the ``.ico`` and apple-touch links to a Sphinx page (the theme writes the ``html_favicon`` link)"""
    pathto = context.get('pathto')
    if pathto is None:
        return
    prefix = pathto(ICON_DIR + '/', 1)
    extra = ''.join(link.format(prefix=prefix) for link in ICON_LINKS if 'svg' not in link)
    context['metatags'] = (context.get('metatags') or '') + extra


def _link_standalone_pages(app, exception):
    if exception is not None or app.builder.format != 'html':
        return
    link_standalone_pages(app.outdir)


def setup(app):
    app.connect('html-page-context', add_icon_links)
    # after docs/conf.py has copied the web labs into the build (default priority 500)
    app.connect('build-finished', _link_standalone_pages, priority=900)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
