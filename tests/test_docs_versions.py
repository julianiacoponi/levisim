"""
The docs of every version in one site: docs/assemble_site.py puts them together, docs/version_picker.js switches

Each version here is a handful of invented pages, with the parts of furo's pages that the script and the switch look
for, and a small git repository holds the files at the tags. Nothing is built with Sphinx and nothing is downloaded.
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from conftest import run_node

from levisim.web.server import STATIC_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSEMBLE_SITE = REPO_ROOT / 'docs' / 'assemble_site.py'
SITE_URL = 'https://julianiacoponi.github.io/levisim/'
REPO_URL = 'https://github.com/julianiacoponi/levisim/'

# docs/ is in a clone but not in the source distribution, which does carry tests/
pytestmark = pytest.mark.skipif(not ASSEMBLE_SITE.is_file(), reason='needs docs/ (a clone of the repository)')

# ----------------------------------------------------------------------------------------------
# invented versions
# ----------------------------------------------------------------------------------------------
TRAP = 'class Trap:\n    """A trap"""\n\n    @property\n    def Ωx(self):\n        return 1\n'
# each release has the files of the one before, and these. Of the pages in docs/guide/ it has only its own
FILES_AT_TAGS = {
    'v1.0.0': {
        'levisim/trap.py': TRAP, 'levisim/examples/__init__.py': 'def main():\n    pass\n',
        'docs/index.md': '', 'docs/guide/traps.md': '', 'docs/guide/old.md': '', 'notebooks/tour.ipynb': '{}',
    },
    'v1.1.2': {
        'levisim/trap.py': f'import math\n\n\n{TRAP}', 'docs/guide/traps.md': '', 'docs/guide/first_name.md': '',
    },
    'v2.0.0': {'docs/guide/traps.md': '', 'docs/guide/second_name.md': ''},
}
# one page of each version that the others do not have
ONLY_IN = {
    '1.0.0': 'guide/old.html', '1.1.2': 'guide/first_name.html', '2.0.0': 'guide/second_name.html',
    'dev': 'guide/coming.html',
}
SPHINX_PAGE = '''<!doctype html>
<html class="no-js" lang="en" data-content_root="{up}">
<head><title>{title} - levisim</title><script src="{up}_static/theme.js?v=1"></script></head>
<body>
<aside>
  <a class="sidebar-brand" href="{up}index.html"><img src="{up}_static/brand/logo.png">levisim</a>
  <form class="sidebar-search-container" action="{up}search.html"></form>
</aside>
<div class="content-icon-container"><div class="view-this-page">
  <a class="muted-link" href="{REPO_URL}blob/main/{source}?plain=true" title="View this page"><svg></svg></a>
</div><div class="edit-this-page">
  <a class="muted-link" href="{REPO_URL}edit/main/{source}" rel="edit" title="Edit this page"><svg></svg></a>
</div></div>
<article role="main"><h1 id="title">{title}</h1>{body}</article>
</body></html>
'''
# strings in a listing of code, as Sphinx writes them
STRINGS = f'''<span class="s1">'{REPO_URL}blob/main/levisim/trap.py'</span>
<span class="s1">'{SITE_URL}guide/traps.html'</span>'''
TRAPS = f'''
<a href="{REPO_URL}blob/main/levisim/trap.py">code</a>
<a href="{REPO_URL}tree/main/notebooks">notebooks</a>
<a href="{REPO_URL}blob/main/levisim/gone.py">gone</a>
<a href="{SITE_URL}guide/traps.html#title">here</a>
<a href="../_autosummary/levisim.trap.html#levisim.trap.Trap">Trap</a>
<pre>{STRINGS}</pre>
'''
API = '''
<dt id="levisim.trap.Trap">Trap <a href="../_modules/levisim/trap.html#Trap">[source]</a></dt>
<dt id="levisim.trap.Trap.x">Ωx <a href="../_modules/levisim/trap.html#Trap.Ωx">[source]</a></dt>
'''
LISTING = '''
<div id="Trap"><a href="../../_autosummary/levisim.trap.html#levisim.trap.Trap">[docs]</a></div>
<div id="Trap.Ωx"></div>
'''
# a web lab, or the geometric algebra page
STANDALONE_PAGE = f'''<!doctype html>
<html lang="en">
<head><title>levisim: a lab</title></head>
<body>
<a href="{SITE_URL}guide/traps.html">traps</a>
<a href="{REPO_URL}blob/main/notebooks/tour.ipynb">tour</a>
</body></html>
'''


def sphinx_page(path, body='', source=None):
    """A page as furo writes it: the logo and the search in the sidebar, the eye, the pencil and the article"""
    return SPHINX_PAGE.format(
        up='../' * path.count('/') or './', title=Path(path).stem.replace('_', ' ').capitalize(), body=body,
        source=source or f'docs/{path.removesuffix(".html")}.md', REPO_URL=REPO_URL,
    )


def make_build(folder, version, head=lambda path: ''):
    """The docs of one invented version in `folder`; `head(path)` is what else stands in the head of a page"""
    pages = {path: sphinx_page(path) for path in ('search.html', 'genindex.html', ONLY_IN[version])}
    pages |= {path: STANDALONE_PAGE for path in ('labs/index.html', 'labs/trap/index.html', 'ga/index.html')}
    pages |= {
        'index.html': sphinx_page('index.html', '<a href="guide/traps.html#title">traps</a>'),
        'guide/traps.html': sphinx_page('guide/traps.html', TRAPS),
        # its icons are those of 1.0.0, which led to no file of the repository (issue #232)
        '_autosummary/levisim.trap.html': sphinx_page(
            '_autosummary/levisim.trap.html', API, source='docs/_autosummary/levisim.trap.rst'),
        '_autosummary/levisim.examples.html': sphinx_page(
            '_autosummary/levisim.examples.html', '<a href="../_modules/levisim/examples.html#main">[source]</a>',
            source='levisim/examples/__init__.py'),
        '_modules/levisim/trap.html': sphinx_page('_modules/levisim/trap.html', LISTING),
        '_modules/levisim/examples.html': sphinx_page('_modules/levisim/examples.html', '<div id="main"></div>'),
    }
    if version in ('1.0.0', '1.1.2'):
        pages['guide/both.html'] = sphinx_page('guide/both.html')
    files = {path: text.replace('</head>', f'{head(path)}</head>') for path, text in pages.items()}
    files |= {
        'objects.inv': f'inventory of {version}', '_sources/index.md.txt': '', '_static/brand/film.gif': 'x' * 101_000,
        '_static/theme.js': '',
        'labs/shared/links.js': f"const DOCS = '{SITE_URL}', code = (path) => `{REPO_URL}blob/main/${{path}}`;\n",
    }
    for path, text in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding='utf-8')
    # a big picture, which an older version keeps because its pages show it. It cannot be read as text
    (folder / '_static/brand/logo.png').write_bytes(b'\x89PNG' + bytes(101_000))
    return folder


def git(folder, *arguments):
    settings = ('user.name=levisim', 'user.email=levisim@example.org', 'commit.gpgsign=false', 'tag.gpgsign=false')
    options = [part for setting in settings for part in ('-c', setting)]
    subprocess.run(['git', *options, *arguments], cwd=folder, check=True, capture_output=True)


@pytest.fixture(scope='module')
def script(tmp_path_factory):
    """docs/assemble_site.py, in a repository that has the tags of the invented releases"""
    if shutil.which('git') is None:
        pytest.skip('needs git')
    # a hook or git rebase --exec names its own repository in these, and the commands below would write into it
    for name in [name for name in os.environ if name.startswith('GIT_')]:
        del os.environ[name]
    # nor do the settings of whoever runs the tests count, such as signed tags: release.yml makes a tag too
    os.environ['GIT_CONFIG_GLOBAL'] = os.devnull
    folder = tmp_path_factory.mktemp('repository')
    git(folder, 'init', '-q')
    for tag, files in FILES_AT_TAGS.items():
        shutil.rmtree(folder / 'docs/guide', ignore_errors=True)
        for path, text in files.items():
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text(text, encoding='utf-8')
        git(folder, 'add', '-A')
        git(folder, 'commit', '-q', '-m', tag)
        git(folder, 'tag', tag)
    spec = importlib.util.spec_from_file_location('levisim_assemble_site', ASSEMBLE_SITE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.REPO_ROOT = folder
    return module


@pytest.fixture(scope='module')
def builds(tmp_path_factory):
    """{release or 'dev': folder} of the four invented versions"""
    folder = tmp_path_factory.mktemp('builds')
    return {version: make_build(folder / version, version) for version in ONLY_IN}


@pytest.fixture(scope='module')
def assembled(script, builds, tmp_path_factory):
    """The site of the four versions, and what the script printed"""
    site, printed = tmp_path_factory.mktemp('assembled') / 'levisim', io.StringIO()
    with contextlib.redirect_stdout(printed):
        script.assemble(site, builds)
    return site, printed.getvalue()


@pytest.fixture(scope='module')
def site(assembled):
    return assembled[0]


def read(site, path):
    return (site / path).read_text(encoding='utf-8')


def links(site, path):
    """{text of the link: its address} of a page"""
    return {text: address for address, text in re.findall(r'<a [^>]*?href="([^"]*)"[^>]*>([^<]*)<', read(site, path))}


# ----------------------------------------------------------------------------------------------
# a page in a browser, for which node stands in
# ----------------------------------------------------------------------------------------------
OPEN_PAGES = r'''
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
const { dom, visits } = JSON.parse(readFileSync(0, 'utf8'));
const { installPage } = await import(dom);
const all = (selector) => document.querySelectorAll(selector);
// what a reader does
const press = (text) => all('button').find(button => button.textContent === text).click();
const choose = (version) => {
  const list = all('.lvv select')[0];
  if (!list.options.some(option => option.value === version)) throw new Error(`the list has no entry ${version}`);
  list.value = version;
  list.dispatchEvent(new Event('change', { bubbles: true }));
};

process.stdout.write(JSON.stringify(visits.map(([file, address, act]) => {
  const html = readFileSync(new URL(file), 'utf8'), at = new URL(address), opened = [];
  const open = (to) => { opened.push(new URL(to, at).href); };
  const page = installPage(html, { canvas: () => {} }), notes = () => all('.lvv-note').map(note => note.textContent);
  document.title = /<title>([^<]*)/.exec(html)[1];
  document.documentElement.className = /<html class="([^"]*)"/.exec(html)?.[1] ?? '';
  globalThis.location = {
    get href() { return at.href; }, set href(to) { open(to); },
    get hash() { return at.hash; }, set hash(to) { at.hash = to; dispatchEvent(new Event('hashchange')); },
    get search() { return at.search; }, replace: open,
  };
  globalThis.history = { replaceState: (state, title, to) => { at.href = new URL(to, at).href; } };
  const later = [], wait = () => later.splice(0).forEach(run => run());       // for what happens after some time
  globalThis.setTimeout = (run) => { later.push(run); };
  document.readyState = 'loading';
  for (const script of all('script')) {
    const source = script.getAttribute('src'), unread = [];
    // a script runs before the browser has read what comes after it: one in the page always, and one in a file may
    for (let node = script; node.parentElement; node = node.parentElement) {
      const siblings = node.parentElement.childNodes;
      unread.push([siblings, siblings.splice(siblings.indexOf(node) + 1)]);
    }
    vm.runInThisContext(source ? readFileSync(new URL(source, file), 'utf8') : script.textContent);
    unread.forEach(([siblings, rest]) => siblings.push(...rest));
  }
  page.frames();
  // when the page first shows, which may be long before its scripts are loaded
  const atFirst = notes(), htmlClass = document.documentElement.className;
  document.readyState = 'complete';
  page.frames();
  eval(act);
  return {
    opened,
    address: at.href,
    atFirst,
    htmlClass,
    chosen: all('.lvv select')[0]?.value,
    list: all('.lvv option').map(option => option.textContent),
    buttons: all('.lvv button').map(button => [button.textContent, button.getAttribute('aria-pressed')]),
    notes: notes(),
    classes: all('.lvv-note').map(note => note.className),
    style: all('style').map(style => style.textContent).join(''),
    links: Object.fromEntries(all('.lvv-note a').map(link => [link.textContent, link.href])),
  };
})));
'''


def open_pages(site, *visits):
    """
    What a reader sees of the switch in each visit, and which address opened

    A visit is an address of the site, or a pair of an address and the JS that stands for what the reader does there.
    """
    given = []
    for visit in visits:
        address, act = (visit, '') if isinstance(visit, str) else visit
        path = re.split('[?#]', address)[0]
        file = site / path / 'index.html' if path.endswith('/') or not path else site / path
        given.append((file.as_uri(), SITE_URL + address, act))
    dom = Path(__file__).with_name('web_page_dom.mjs').as_uri()
    run = run_node('--input-type=module', '-e', OPEN_PAGES, input=json.dumps({'dom': dom, 'visits': given}))
    return json.loads(run.stdout)


# ----------------------------------------------------------------------------------------------
# the site
# ----------------------------------------------------------------------------------------------
def test_the_latest_release_is_at_the_root_and_every_other_version_in_its_folder(site, builds):
    for version, folder in {'2.0.0': '', '1.1.2': '1.1/', '1.0.0': '1.0/', 'dev': 'dev/'}.items():
        for path in ('index.html', ONLY_IN[version], 'labs/trap/index.html', 'ga/index.html', 'search.html'):
            assert (site / folder / path).is_file(), f'{folder}{path}'
        assert read(site, f'{folder}objects.inv') == f'inventory of {version}'
    # nothing that is online today goes away: the root keeps every file of the build
    for path in builds['2.0.0'].rglob('*'):
        assert (site / path.relative_to(builds['2.0.0'])).exists(), path


def test_1_10_is_newer_than_1_9(script, builds, tmp_path):
    for tag in ('v1.9.0', 'v1.10.0'):
        git(script.REPO_ROOT, 'tag', tag)
    script.assemble(tmp_path / 'site', {'1.0.0': builds['1.0.0'], '1.9.0': builds['1.1.2'], '1.10.0': builds['2.0.0']})
    [page] = open_pages(tmp_path / 'site', '')
    assert page['list'] == ['1.10 (latest)', '1.9', '1.0']
    assert read(tmp_path / 'site', 'objects.inv') == 'inventory of 2.0.0', 'the docs given for 1.10.0 are at the root'


@pytest.mark.parametrize(('folder', 'tag', 'line'), [('', 'v2.0.0', 4), ('1.1/', 'v1.1.2', 4), ('1.0/', 'v1.0.0', 1)])
def test_links_to_the_code_lead_to_the_tag_of_the_release(site, folder, tag, line):
    at_tag = f'{REPO_URL}blob/{tag}/'
    traps = links(site, f'{folder}guide/traps.html')
    assert traps['code'] == f'{at_tag}levisim/trap.py'
    assert traps['notebooks'] == f'{REPO_URL}tree/{tag}/notebooks'
    assert traps['gone'] == f'{REPO_URL}blob/main/levisim/gone.py', 'the release has no such file'
    assert STRINGS in read(site, f'{folder}guide/traps.html'), 'the text of a page was changed'
    # [source] opens the line of the class or method, in a module and in a package
    source = re.findall(r'href="([^"]*)">\[source\]', read(site, f'{folder}_autosummary/levisim.trap.html'))
    assert source == [f'{at_tag}levisim/trap.py#L{line}', f'{at_tag}levisim/trap.py#L{line + 4}']
    in_package = links(site, f'{folder}_autosummary/levisim.examples.html')
    assert in_package['[source]'] == f'{at_tag}levisim/examples/__init__.py#L1'
    # the standalone pages, and an address that a script of theirs puts together
    for page in ('labs/index.html', 'labs/trap/index.html', 'ga/index.html'):
        assert links(site, folder + page)['tour'] == f'{at_tag}notebooks/tour.ipynb'
    assert f'`{at_tag}${{path}}`' in read(site, f'{folder}labs/shared/links.js')


def test_the_docs_in_development_keep_their_links_to_main(site):
    assert links(site, 'dev/guide/traps.html')['code'] == f'{REPO_URL}blob/main/levisim/trap.py'
    assert links(site, 'dev/_autosummary/levisim.trap.html')['[source]'] == '../_modules/levisim/trap.html#Trap.Ωx'
    assert (site / 'dev/_modules/levisim/trap.html').is_file()
    for title in ('View this page', 'Edit this page'):
        assert f'title="{title}"' in read(site, 'dev/guide/traps.html')


@pytest.mark.parametrize(('folder', 'tag'), [('', 'v2.0.0'), ('1.0/', 'v1.0.0')])
def test_a_release_has_no_pencil_and_no_eye_that_leads_nowhere(site, folder, tag):
    def icons(page):
        return re.findall(r'<a class="muted-link" href="([^"]*)"', read(site, folder + page))

    at_tag = f'{REPO_URL}blob/{tag}/'
    assert icons('guide/traps.html') == [f'{at_tag}docs/guide/traps.md?plain=true']
    # no other release has this page, so it takes the files at its own tag to keep the icon
    own = ONLY_IN[tag[1:]]
    assert icons(own) == [f'{at_tag}docs/{own.removesuffix(".html")}.md?plain=true']
    assert icons('_autosummary/levisim.examples.html') == [f'{at_tag}levisim/examples/__init__.py?plain=true']
    assert icons('_autosummary/levisim.trap.html') == [], 'docs/_autosummary/ is not in the repository'
    # what is left of an icon would take up space
    assert not re.search('(view|edit)-this-page', read(site, f'{folder}_autosummary/levisim.trap.html'))


def test_an_older_version_is_kept_without_what_no_page_needs(site):
    for folder in ('1.0', '1.1', 'dev'):
        assert not (site / folder / '_sources').exists()
        assert not (site / folder / '_static/brand/film.gif').exists(), 'no page of this version shows it'
    [listing] = open_pages(site, '1.0/_modules/levisim/trap.html')
    assert listing['opened'] == [f'{REPO_URL}blob/v1.0.0/levisim/trap.py']


# ----------------------------------------------------------------------------------------------
# old addresses
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(('page', 'version'), [
    ('guide/old.html', '1.0'), ('guide/first_name.html', '1.1'), ('guide/both.html', '1.1')])
def test_a_page_that_the_latest_release_lacks_forwards_to_the_newest_version_that_has_it(site, page, version):
    there = f'{SITE_URL}{version}/{page}'
    [forwarded] = open_pages(site, f'{page}?q=trap#title')
    assert forwarded['opened'] == [f'{there}?q=trap#title']
    assert links(site, page) == {there: f'../{version}/{page}'}
    assert f'not in the docs of levisim 2.0. It was last in those of {version}' in read(site, page)


def test_an_address_with_the_number_of_the_latest_release_works(site):
    targets = {
        '2.0/': '',
        '2.0/index.html': '',
        '2.0/guide/traps.html#title': 'guide/traps.html#title',
        '2.0/search.html?q=dark+focus': 'search.html?q=dark+focus',
        '2.0/_autosummary/levisim.trap.html#levisim.trap.Trap': '_autosummary/levisim.trap.html#levisim.trap.Trap',
        '2.0/labs/': 'labs/',
        '2.0/labs/trap/index.html?preset=a': 'labs/trap/?preset=a',
        '2.0/ga/#scene-3': 'ga/#scene-3',
    }
    pages = open_pages(site, *targets)
    assert [page['opened'] for page in pages] == [[SITE_URL + target] for target in targets.values()]


def test_the_link_targets_of_the_latest_release_are_under_its_number_too(site):
    """So that the docs of another project may name the version of levisim that they link to"""
    assert read(site, '2.0/objects.inv') == read(site, 'objects.inv')


# ----------------------------------------------------------------------------------------------
# the web labs and the geometric algebra page
# ----------------------------------------------------------------------------------------------
def test_the_standalone_pages_of_an_older_version_link_to_their_own_version(site):
    for page in ('labs/index.html', 'labs/trap/index.html', 'ga/index.html'):
        for folder in ('', '1.0/', '1.1/', 'dev/'):
            assert links(site, folder + page)['traps'] == f'{SITE_URL}{folder}guide/traps.html'
    assert f"DOCS = '{SITE_URL}1.0/'" in read(site, '1.0/labs/shared/links.js')
    assert links(site, '1.0/guide/traps.html')['here'] == f'{SITE_URL}1.0/guide/traps.html#title'


def test_the_scripts_of_the_real_labs_build_addresses_of_their_own_version(script, builds, tmp_path):
    build = shutil.copytree(builds['1.0.0'], tmp_path / 'build')
    shared = [path.name for path in (STATIC_DIR / 'shared').glob('*.js')]
    for name in shared:
        shutil.copy(STATIC_DIR / 'shared' / name, build / 'labs/shared')
    script.assemble(tmp_path / 'site', {'1.0.0': build, '2.0.0': builds['2.0.0']})
    before, after = (''.join(read(folder, name) for name in shared)
                     for folder in (build / 'labs/shared', tmp_path / 'site/1.0/labs/shared'))
    # if the labs come to write these addresses in another way, the script has to learn it
    assert len(re.findall(f"'{SITE_URL}'|'{REPO_URL}blob/main/'", before)) >= 4
    assert re.findall(f'{SITE_URL}(?!1.0/)|{REPO_URL}(?:blob|tree)/main', after) == []


# ----------------------------------------------------------------------------------------------
# search engines
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize('has_baseurl', [False, True])
def test_a_page_names_at_most_one_canonical_address(script, tmp_path, has_baseurl):
    def head(path):
        """What Sphinx writes if html_baseurl is set"""
        from_sphinx = has_baseurl and not path.startswith(('labs/', 'ga/'))
        return f'<link rel="canonical" href="{SITE_URL}{path}" />' if from_sphinx else ''

    script.assemble(tmp_path / 'site', {version: make_build(tmp_path / version, version, head) for version in ONLY_IN})

    def canonical(page):
        return re.findall(r'<link rel="canonical" href="([^"]*)"', read(tmp_path / 'site', page))

    # an older version names the page of the latest release, or else the newest release that has it
    assert canonical('1.0/guide/traps.html') == canonical('dev/guide/traps.html') == [f'{SITE_URL}guide/traps.html']
    assert canonical('1.0/index.html') == [SITE_URL]
    assert canonical('1.0/labs/trap/index.html') == [f'{SITE_URL}labs/trap/']
    assert canonical('1.0/ga/index.html') == [f'{SITE_URL}ga/']
    assert canonical('1.0/guide/old.html') == canonical('guide/old.html') == [f'{SITE_URL}1.0/guide/old.html']
    assert canonical('dev/guide/coming.html') == [], 'no release has this page yet'
    assert canonical('guide/traps.html') == ([f'{SITE_URL}guide/traps.html'] if has_baseurl else [])
    for path in (tmp_path / 'site').rglob('*.html'):
        assert path.read_text(encoding='utf-8').count('rel="canonical"') <= 1, path


# ----------------------------------------------------------------------------------------------
# the switch
# ----------------------------------------------------------------------------------------------
def test_nothing_moves_on_the_screen_when_the_switch_and_the_note_come_in(site):
    """The switch is made before the browser reads what stands below it, and the note is a part of the page"""
    def tag(page):
        return re.search(r'<script\b[^>]*\bdata-with-page\b[^>]*>', page)

    for folder in ('', '1.0/', 'dev/'):
        page = read(site, f'{folder}guide/traps.html')
        assert not re.search(r'\b(src|defer|async)\b', tag(page)[0]), 'the page may show before this script has run'
        assert page.index('class="sidebar-brand"') < tag(page).start() < page.index('class="sidebar-search-container"')
    # with the class no-js, furo hides its button for light and dark until the page is read to its end. Then the button
    # takes room from the note beside it, which may need one more line
    assert [page['htmlClass'] for page in open_pages(site, 'guide/traps.html', 'dev/guide/coming.html')] == ['', '']
    # the note of a web lab lies over the lab, whose own scripts do not wait for it
    assert re.search(r'\basync\b', tag(read(site, '1.0/labs/trap/index.html'))[0])


def test_an_older_version_says_so_without_javascript_too(site):
    def first_line(page):
        # in front of the article, because the search shows the text of the article under each result
        line = re.search(r'(?:<p class="lvv-note">(.*?)</p>)?<article\b', read(site, page))[1]
        return re.sub('<[^>]*>', '', line or '')

    assert first_line('1.0/guide/traps.html') == 'These docs describe levisim 1.0. Go to 2.0, the latest release.'
    assert first_line('1.0/guide/old.html') == (
        'These docs describe levisim 1.0. This page is not in the docs of 2.0, the latest release.')
    assert first_line('dev/index.html') == 'These docs describe levisim in development. Go to 2.0, the latest release.'
    assert first_line('guide/traps.html') == ''
    assert links(site, '1.0/guide/traps.html')['Go to 2.0'] == '../../guide/traps.html'
    assert links(site, '1.0/guide/old.html')['the docs of 2.0'] == '../../'


def test_the_switch_shows_the_versions_and_which_one_is_open(site):
    older, latest, first = open_pages(site, '1.1/guide/traps.html', 'guide/traps.html', '1.0/')
    assert older['list'] == ['in development', '2.0 (latest)', '1.1', '1.0']
    assert older['chosen'] == '1.1'
    assert older['buttons'] == [['Latest (2.0)', 'false'], ['1.0', 'false']]
    assert latest['buttons'] == [['Latest (2.0)', 'true'], ['1.0', 'false']]
    assert first['buttons'] == [['Latest (2.0)', 'false'], ['1.0', 'true']]


def test_the_switch_stays_on_the_page_at_the_same_place(site):
    targets = {
        ('guide/traps.html', 'press("1.0")'): '1.0/guide/traps.html',
        ('1.0/guide/traps.html', 'press("Latest (2.0)")'): 'guide/traps.html',
        ('1.1/guide/traps.html', 'choose("dev")'): 'dev/guide/traps.html',
        ('', 'choose("1.1")'): '1.1/',
        ('genindex.html', 'choose("1.1")'): '1.1/genindex.html',
        ('dev/search.html?q=dark+focus', 'choose("1.0")'): '1.0/search.html?q=dark+focus',
        # the reader has gone to a heading since the page was opened
        ('guide/traps.html', 'location.hash = "#title"; choose("1.0")'): '1.0/guide/traps.html#title',
    }
    pages = open_pages(site, *targets)
    assert [page['opened'] for page in pages] == [[SITE_URL + target] for target in targets.values()]
    # the list shows the choice until the other page is there, which may take seconds. After "back" it has to name the
    # version that is open
    assert [page['chosen'] for page in pages] == ['2.0', '1.0', 'dev', '1.1', '1.1', '1.0', '1.0']
    left = open_pages(site, *((address, f'{act}; dispatchEvent(new Event("pagehide"))') for address, act in targets))
    assert [page['chosen'] for page in left] == ['2.0', '1.0', '1.1', '2.0', '2.0', 'dev', '2.0']


def test_a_key_on_the_closed_list_opens_no_version_before_enter(site):
    """Whoever types 1.0 passes 1.1, which begins with the same key"""
    typed = '''const list = all('.lvv select')[0];
        const press = (key) => list.dispatchEvent(Object.assign(new Event('keydown', { bubbles: true }), { key }));
        press('1'); choose('1.1'); press('.'); press('0'); choose('1.0'); '''
    before_enter, with_enter, loaded, left, with_mouse = open_pages(
        site, *(('guide/traps.html', typed + last) for last in (
            '', "press('Enter')", "dispatchEvent(new Event('pageshow')); press('Enter')",
            "list.dispatchEvent(new Event('blur'))", "wait(); choose('1.1')")))
    assert before_enter['opened'] == []
    assert with_enter['opened'] == [f'{SITE_URL}1.0/guide/traps.html']
    assert loaded['opened'] == with_enter['opened'], 'the end of the loading of the page takes the choice away'
    assert (left['opened'], left['chosen']) == ([], '2.0'), 'the list names a version that is not open'
    assert with_mouse['opened'] == [f'{SITE_URL}1.1/guide/traps.html'], 'the key has an effect on a later choice'


@pytest.mark.parametrize(('address', 'act', 'folder', 'title', 'version'), [
    ('guide/second_name.html#title', 'choose("1.1")', '1.1/', 'Second name', '1.1'),
    ('1.0/guide/old.html', 'press("Latest (2.0)")', '', 'Old', '2.0'),
])
def test_a_page_that_the_chosen_version_lacks_leads_to_its_front_page(site, address, act, folder, title, version):
    [[target]] = [page['opened'] for page in open_pages(site, (address, act))]
    target = target.removeprefix(SITE_URL)
    assert re.split('[?#]', target)[0] == folder
    front, left_again = open_pages(site, target, (target, 'choose("dev")'))
    assert front['notes'][0] == f'"{title}" is not in the docs of levisim {version}. This is their front page.'
    assert front['atFirst'] == front['notes'], 'the note comes in later, and moves the page'
    # anybody can write an address with a text of their own, and MathJax would make a link or a script of the TeX in it
    assert front['classes'][0] == 'lvv-note mathjax_ignore'
    # the reader neither copies the title with the address nor takes it to another version
    assert front['address'] == SITE_URL + folder
    assert not any('missing' in link for link in front['links'].values())
    assert left_again['opened'] == [f'{SITE_URL}dev/']


def test_a_title_with_maths_is_named_without_its_marks(site):
    act = r'document.title = "Motion along \\(x\\) - levisim"; choose("1.1")'
    [page] = open_pages(site, ('guide/second_name.html', act))
    assert page['opened'] == [f'{SITE_URL}1.1/?missing=Motion+along+x']


def test_an_older_version_says_that_a_newer_one_exists(site):
    # the reader of the first page has gone to a heading since it was opened. The link has to know that before a click,
    # because the middle button and "Copy link" send none
    older, gone, in_development, latest = open_pages(
        site, ('1.0/guide/traps.html', 'location.hash = "#title"'), '1.0/guide/old.html', 'dev/guide/traps.html',
        'guide/traps.html')
    assert older['notes'] == ['These docs describe levisim 1.0. Go to 2.0, the latest release.']
    assert older['links'] == {'Go to 2.0': f'{SITE_URL}guide/traps.html#title'}
    assert gone['notes'] == [
        'These docs describe levisim 1.0. This page is not in the docs of 2.0, the latest release.']
    assert gone['links'] == {'the docs of 2.0': f'{SITE_URL}?missing=Old'}
    assert in_development['notes'] == [
        'These docs describe levisim in development. Go to 2.0, the latest release.']
    assert latest['notes'] == []


@pytest.mark.parametrize('page', ['labs/', 'labs/trap/', 'ga/'])
def test_the_standalone_pages_have_the_note_and_no_switch(site, page):
    older, closed, latest = open_pages(site, f'1.0/{page}', (f'1.0/{page}', 'press("×")'), page)
    assert older['notes'] == ['This page belongs to levisim 1.0. Go to 2.0, the latest release.×']
    assert older['links'] == {'Go to 2.0': f'{SITE_URL}{page}'}
    assert older['list'] == []
    # without its place, the note lies behind the lab or below it. One missing brace is enough for that
    assert older['classes'] == ['lvv-note lvv-floating']
    assert re.search(r'\.lvv-floating {[^}]*position: fixed', older['style'])
    assert older['style'].count('{') == older['style'].count('}')
    assert closed['notes'] == latest['notes'] == []


def test_the_style_has_the_rules_for_small_screens(site):
    """In a browser, long names of API pages stay inside the note, and in a low window the whole menu scrolls"""
    [page] = open_pages(site, 'guide/traps.html')
    assert re.search(r'\.lvv-note {[^}]*overflow-wrap: anywhere', page['style'])
    assert re.search(r'@media \(max-height: 28rem\) {\s*\.sidebar-sticky { overflow-y: auto }', page['style'])


def test_with_one_release_there_is_a_list_and_no_button(script, builds, tmp_path):
    script.assemble(tmp_path / 'site', {'1.0.0': builds['1.0.0'], 'dev': builds['dev']})
    [page] = open_pages(tmp_path / 'site', ('guide/traps.html', 'choose("dev")'))
    assert (page['buttons'], page['list']) == ([], ['in development', '1.0 (latest)'])
    assert page['opened'] == [f'{SITE_URL}dev/guide/traps.html']


# ----------------------------------------------------------------------------------------------
# when no site is made
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(('given', 'message'), [
    ({'1.0': 'good'}, r'1\.0 is not a version'),
    ({'1.1.0rc1': 'good'}, r'1\.1\.0rc1 is not a version'),
    ({'1.0.0': 'good', '0.1.1': 'good'}, r'0\.1\.1 is older than 1\.0\.0'),
    ({'1.0.0': 'good', '1.0.1': 'good'}, r'1\.0\.0 and 1\.0\.1 .* only the last'),
    ({'1.0.0': 'good', '1.1.0': 'missing'}, r'missing has no index\.html'),
    ({'1.0.0': 'empty'}, r'empty has no index\.html'),
    ({'1.0.0': 'good', '3.0.0': 'good'}, r'the tag v3\.0\.0, .* git fetch --tags'),
    ({'dev': 'good'}, 'there is no release'),
    ({}, 'there is no release'),
])
def test_wrong_input_stops_before_anything_is_written(script, builds, tmp_path, given, message):
    (tmp_path / 'empty').mkdir()
    folders = {'good': builds['1.0.0'], 'missing': tmp_path / 'missing', 'empty': tmp_path / 'empty'}
    with pytest.raises(SystemExit, match=message):
        script.assemble(tmp_path / 'site', {version: folders[folder] for version, folder in given.items()})
    assert [path.name for path in tmp_path.iterdir()] == ['empty']


def test_a_folder_that_exists_is_not_overwritten(script, github, builds, tmp_path):
    (tmp_path / 'site').mkdir()
    (tmp_path / 'site/mine.txt').write_text('mine', encoding='utf-8')
    with pytest.raises(SystemExit, match='site exists already'):
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)
    assert [path.name for path in tmp_path.rglob('*')] == ['site', 'mine.txt']
    assert not (github / 'log.txt').exists(), 'the stored docs were downloaded for nothing'


def test_a_site_inside_one_of_its_builds_is_refused(script, builds, tmp_path):
    build = shutil.copytree(builds['1.0.0'], tmp_path / 'build')
    with pytest.raises(SystemExit, match='is inside'):
        script.assemble(build / 'site', {'1.0.0': build})
    assert not (build / 'site').exists()


@pytest.mark.parametrize('version', ['1.0.0', '2.0.0', 'dev'])
@pytest.mark.parametrize(('body', 'link'), [
    ('<a href="nowhere.html">x</a>', 'nowhere.html'),
    ('<a href="../index.html#nowhere">x</a>', '../index.html#nowhere'),
    # only a listing of the code may miss a Greek anchor
    ('<a href="../_autosummary/levisim.trap.html#Ωx">x</a>', '../_autosummary/levisim.trap.html#Ωx'),
    ('<img src="../_images/nowhere.png">', '../_images/nowhere.png'),
    ('<script src="../_static/nowhere.js"></script>', '../_static/nowhere.js'),
    (f'<a href="{SITE_URL}guide/nowhere.html">x</a>', f'{SITE_URL}guide/nowhere.html'),
])
def test_a_broken_link_stops_the_run_and_leaves_nothing_behind(script, builds, tmp_path, version, body, link):
    broken = shutil.copytree(builds[version], tmp_path / 'broken')
    (broken / 'guide/traps.html').write_text(sphinx_page('guide/traps.html', body), encoding='utf-8')
    with pytest.raises(SystemExit) as stopped:
        script.assemble(tmp_path / 'site', {**builds, version: broken})
    folder = {'1.0.0': '1.0/', '2.0.0': '', 'dev': 'dev/'}[version]
    # a link in full stays in its version
    assert f'{folder}guide/traps.html -> {link.replace(SITE_URL, SITE_URL + folder)}' in str(stopped.value)
    assert [path.name for path in tmp_path.iterdir()] == ['broken']


@pytest.mark.parametrize(('old', 'new'), [
    ('sidebar-search-container', 'another-name'), ('<article role="main">', '<main role="main">')])
def test_a_page_without_a_place_for_the_switch_or_the_note_stops_the_run(script, builds, tmp_path, old, new):
    """Else they would be gone without a word when furo or html_sidebars writes the pages in another way"""
    build = shutil.copytree(builds['dev'], tmp_path / 'build')
    page = read(build, 'guide/coming.html').replace(old, new)
    (build / 'guide/coming.html').write_text(page, encoding='utf-8')
    with pytest.raises(SystemExit, match=r'dev/guide/coming\.html has no search box or no article'):
        script.assemble(tmp_path / 'site', {'2.0.0': builds['2.0.0'], 'dev': build})
    assert [path.name for path in tmp_path.iterdir()] == ['build']


def test_a_link_is_looked_at_in_every_version_that_has_it(script, builds, tmp_path):
    build = shutil.copytree(builds['dev'], tmp_path / 'build')
    (build / '_autosummary/levisim.trap.html').unlink()
    with pytest.raises(SystemExit, match=r'dev/guide/traps\.html -> \.\./_autosummary/levisim\.trap\.html'):
        script.assemble(tmp_path / 'site', {**builds, 'dev': build})


def test_every_page_with_a_broken_link_is_named(script, builds, tmp_path):
    build = shutil.copytree(builds['2.0.0'], tmp_path / 'build')
    # both pages also have a link to #here, and only the first has that place
    for page, place in {'guide/second_name.html': 'here', 'guide/traps.html': 'there'}.items():
        body = f'<a id="{place}" href="#here">x</a><a href="nowhere.html">x</a>'
        (build / page).write_text(sphinx_page(page, body), encoding='utf-8')
    with pytest.raises(SystemExit, match=r'guide/second_name\.html, guide/traps\.html -> nowhere\.html') as stopped:
        script.assemble(tmp_path / 'site', {'2.0.0': build})
    assert ' guide/traps.html -> #here' in str(stopped.value)


def test_a_link_in_full_to_a_page_that_is_gone_from_dev_is_broken(script, builds, tmp_path):
    """And does not lead to the docs of the latest release without a word"""
    build = shutil.copytree(builds['dev'], tmp_path / 'build')
    lab = STANDALONE_PAGE.replace('guide/traps.html', ONLY_IN['2.0.0'])
    (build / 'labs/index.html').write_text(lab, encoding='utf-8')
    with pytest.raises(SystemExit, match=r'dev/labs/index\.html -> \S*/dev/guide/second_name\.html'):
        script.assemble(tmp_path / 'site', {'2.0.0': builds['2.0.0'], 'dev': build})


def test_a_link_to_a_heading_with_the_number_of_the_latest_release_is_not_broken(script, builds, tmp_path):
    """The page there forwards, and keeps the part after #"""
    build = shutil.copytree(builds['dev'], tmp_path / 'build')
    link = f'<a href="{SITE_URL}2.0/guide/traps.html#title">x</a>'
    (build / 'guide/coming.html').write_text(sphinx_page('guide/coming.html', link), encoding='utf-8')
    script.assemble(tmp_path / 'site', {'2.0.0': builds['2.0.0'], 'dev': build})
    assert (tmp_path / 'site/index.html').is_file()


@pytest.mark.parametrize('link', [f'{SITE_URL}2.0/guide/traps.html#nowhere', '../gone.html#nowhere'])
def test_a_wrong_heading_behind_a_page_that_forwards_is_broken(script, builds, tmp_path, link):
    """Else it shows only when the next release puts another page there"""
    older, latest = (shutil.copytree(builds[version], tmp_path / version) for version in ('1.0.0', '2.0.0'))
    (older / 'gone.html').write_text(sphinx_page('gone.html'), encoding='utf-8')
    page = sphinx_page('guide/second_name.html', f'<a href="{link}">x</a>')
    (latest / 'guide/second_name.html').write_text(page, encoding='utf-8')
    with pytest.raises(SystemExit, match=re.escape(f'guide/second_name.html -> {link}')):
        script.assemble(tmp_path / 'site', {'1.0.0': older, '2.0.0': latest})


def test_html_that_a_page_shows_as_code_is_no_link(script, builds, tmp_path):
    """Its quotes stand in the page as they are"""
    build = shutil.copytree(builds['2.0.0'], tmp_path / 'build')
    code = '''<pre><span class="s1">'&lt;iframe width="900" src="my_lab.html"&gt;&lt;/iframe&gt;'</span></pre>'''
    (build / 'guide/traps.html').write_text(sphinx_page('guide/traps.html', code), encoding='utf-8')
    script.assemble(tmp_path / 'site', {'2.0.0': build})
    assert (tmp_path / 'site/index.html').is_file()


def test_the_one_known_broken_anchor_is_accepted(script, builds, tmp_path):
    """Sphinx leaves Greek letters out of an anchor, but not out of the [docs] link to it in a listing of the code"""
    build = shutil.copytree(builds['2.0.0'], tmp_path / 'build')
    to_property = '<a href="../../_autosummary/levisim.trap.html#levisim.trap.Trap.Ωx">[docs]</a>'
    listing = sphinx_page('_modules/levisim/trap.html', LISTING + to_property)
    (build / '_modules/levisim/trap.html').write_text(listing, encoding='utf-8')
    script.assemble(tmp_path / 'site', {'2.0.0': build})
    assert (tmp_path / 'site/index.html').is_file()
    # any other anchor has to be there
    (build / '_modules/levisim/trap.html').write_text(listing.replace('Trap.Ωx">[', 'Trap.x0">['), encoding='utf-8')
    with pytest.raises(SystemExit, match=r'_modules/levisim/trap\.html -> \S+#levisim\.trap\.Trap\.x0'):
        script.assemble(tmp_path / 'again', {'2.0.0': build})


def size_of(folder):
    """The size of all files in a folder [MB]"""
    return sum(path.stat().st_size for path in folder.rglob('*') if path.is_file()) / 1e6


def test_the_size_of_each_version_is_printed(assembled):
    site, printed = assembled
    sizes = {name: size_of(site / name) for name in ('dev', '1.1', '1.0')}
    sizes |= {'2.0': size_of(site) - sum(sizes.values()), 'all': size_of(site)}
    for name, size in sizes.items():
        assert re.search(rf'^{re.escape(name)} .* {size:.1f} MB$', printed, re.M), printed


def test_a_site_that_is_too_big_for_github_stops_the_run(script, builds, assembled, tmp_path, monkeypatch, capsys):
    # so near to the size of the whole site that every version has to count
    monkeypatch.setattr(script, 'LIMIT_MB', size_of(assembled[0]) - 0.001)
    with pytest.raises(SystemExit, match='the site is bigger than'):
        script.assemble(tmp_path / 'site', builds)
    assert list(tmp_path.iterdir()) == []
    assert re.search(r'^1\.0 .* MB$', capsys.readouterr().out, re.M), 'the sizes say what takes the space'


# ----------------------------------------------------------------------------------------------
# the stored docs of the releases on GitHub
# ----------------------------------------------------------------------------------------------
GH = '''
# stands in for gh, the command line of GitHub. A release is a folder, which holds the files that are attached to it
import json, os, shutil, sys
from pathlib import Path
github, (what, *arguments) = Path(__file__).parents[1], sys.argv[1:]
with open(github / 'log.txt', 'a') as log:
    print(*sys.argv[1:], file=log)
if arguments == ['--paginate', 'repos/julianiacoponi/levisim/releases', '--jq', '.[]']:
    for release in github.glob('[v0-9]*'):
        files = os.listdir(release)
        print(json.dumps({'tag_name': release.name, 'name': 'levisim', 'draft': 'draft' in files,
                          'prerelease': 'prerelease' in files,
                          'assets': [{'name': file, 'label': ''} for file in files]}))
elif what == 'release':
    options = [arguments.index(argument) for argument in arguments if argument.startswith('--')]
    action, tag, *files = arguments[:min(options)]
    if action == 'download':
        file, folder = (arguments[arguments.index(option) + 1] for option in ('--pattern', '--dir'))
        shutil.copy(github / tag / file, folder)
    for file in files:
        shutil.copy(file, github / tag)
'''


@pytest.fixture
def github(builds, tmp_path_factory, monkeypatch):
    """The folder of the invented releases on GitHub, on which a small gh works"""
    github = tmp_path_factory.mktemp('github')
    # the docs of 1.1.1 are not needed, because 1.1.2 replaces them
    for tag in ('v2.1.0', 'v2.1.0rc1', 'v2.0.0', 'v1.1.2', 'v1.1.1', 'v1.0.0', 'v0.1.1'):
        (github / tag).mkdir()
        if tag[1:] in builds:
            with tarfile.open(github / tag / f'docs-{tag[1:]}.tar.gz', 'w:gz') as archive:
                archive.add(builds[tag[1:]], '.')
                archive.addfile(tarfile.TarInfo('./._index.html'))       # what tar adds on a Mac
    (github / 'v2.1.0/draft').touch()
    (github / 'v2.1.0rc1/prerelease').touch()
    programs = github / 'programs'
    programs.mkdir()
    (programs / 'gh.py').write_text(GH, encoding='utf-8')
    (programs / 'gh').write_text(f'#!/bin/sh\nexec "{sys.executable}" "{programs}/gh.py" "$@"\n', encoding='utf-8')
    (programs / 'gh').chmod(0o755)
    monkeypatch.setenv('PATH', f'{programs}{os.pathsep}{os.environ["PATH"]}')
    # with this the real gh could neither read nor change anything, if a test ever reached it
    monkeypatch.setenv('GH_TOKEN', 'none')
    return github


def asked(github, command):
    """What gh was asked for with a command, such as 'release download'"""
    log = (github / 'log.txt').read_text(encoding='utf-8').splitlines()
    return [line.removeprefix(command).split() for line in log if line.startswith(command)]


def test_the_stored_docs_of_every_release_are_downloaded(script, github, builds, tmp_path):
    script.main([str(tmp_path / 'site'), '--stored', f'dev={builds["dev"]}'])
    assert sorted(tag for tag, *_ in asked(github, 'release download')) == ['v1.0.0', 'v1.1.2', 'v2.0.0']
    assert open_pages(tmp_path / 'site', '')[0]['list'] == ['in development', '2.0 (latest)', '1.1', '1.0']
    assert not list(tmp_path.rglob('._*'))
    assert [path.name for path in tmp_path.iterdir()] == ['site']


def test_a_release_stays_on_the_site_when_it_is_marked_as_a_pre_release(script, github, builds, tmp_path):
    """The box on GitHub can be ticked at any time. The number says what a release is, as in release.yml"""
    (github / 'v2.0.0/prerelease').touch()
    script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)
    assert open_pages(tmp_path / 'site', '')[0]['list'] == ['in development', '2.0 (latest)', '1.1', '1.0']


def test_a_failure_of_gh_stops_the_run(script, github, builds, tmp_path):
    (github / 'programs/gh').write_text('#!/bin/sh\nexit 1\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='this command failed.* gh api --paginate'):
        script.assemble(tmp_path / 'site', {'1.0.0': builds['1.0.0']}, stored=True)


def test_without_gh_the_message_says_what_to_do_instead(script, builds, tmp_path, monkeypatch):
    (tmp_path / 'git').symlink_to(shutil.which('git'))
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(SystemExit, match=r'gh is not installed: .* give X\.Y\.Z=FOLDER for each release'):
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)


def test_docs_given_by_hand_take_the_place_of_the_stored_ones(script, github, builds, tmp_path):
    """That is how a correction is previewed, and how a release is tried before its docs are stored"""
    (github / 'v2.0.0/docs-2.0.0.tar.gz').unlink()
    script.assemble(tmp_path / 'site', {'2.0.0': builds['2.0.0']}, stored=True)
    assert sorted(tag for tag, *_ in asked(github, 'release download')) == ['v1.0.0', 'v1.1.2']
    assert open_pages(tmp_path / 'site', '')[0]['list'] == ['2.0 (latest)', '1.1', '1.0']


def test_1_1_10_is_newer_than_1_1_2(script, github, builds, tmp_path):
    (github / 'v1.1.10').mkdir()
    with pytest.raises(SystemExit, match=r'no docs are stored on GitHub for 1\.1\.10'):
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)


def test_docs_that_a_later_patch_release_has_replaced_are_refused(script, github, builds, tmp_path):
    """Else a correction of 1.1.2 would show in the preview, and never on the site"""
    (github / 'v1.1.3').mkdir()
    with pytest.raises(SystemExit, match=r'1\.1\.3 has taken the place of 1\.1\.2'):
        script.assemble(tmp_path / 'site', {'1.1.2': builds['1.1.2']}, stored=True)


def test_a_release_without_stored_docs_stops_the_run(script, github, builds, tmp_path):
    (github / 'v2.0.0/docs-2.0.0.tar.gz').rename(github / 'v2.0.0/docs-2.0.tar.gz')
    (github / 'v1.0.0/docs-1.0.0.tar.gz').unlink()
    with pytest.raises(SystemExit) as stopped:
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)
    for release in ('2.0.0', '1.0.0'):
        assert f'gh release upload v{release} docs-{release}.tar.gz' in str(stopped.value)
    assert '1.1.2' not in str(stopped.value)
    assert (asked(github, 'release download'), list(tmp_path.iterdir())) == ([], [])


def test_the_page_about_corrections_names_the_file_that_the_script_downloads(script):
    """With another name, the corrected docs would be stored, and the site would go on with the old ones"""
    commands = read(REPO_ROOT, 'docs/contributing.md').partition('### Correct the docs of a release')[2]
    assert f'\ngh release upload v1.0.0 docs/_build/{script.stored_file("1.0.0")} --clobber\n' in commands


def test_a_patch_release_of_1_0_keeps_its_own_tests_yml():
    """A test of 1.0.0 compares it with pyproject.toml, and would stop the release once main tests other versions"""
    [paths] = re.findall(r'^git checkout main -- (.+)$', read(REPO_ROOT, 'docs/contributing.md'), re.M)
    needed = ['.github/actions/build-docs/action.yml', '.github/workflows/release.yml', 'docs/assemble_site.py',
              'docs/version_picker.js']
    brought = [file for file in [*needed, '.github/workflows/tests.yml']
               if any(f'{file}/'.startswith(f'{path}/') for path in paths.split())]
    assert brought == needed


def test_stored_docs_that_were_packed_with_their_folder_stop_the_run(script, github, builds, tmp_path):
    with tarfile.open(github / 'v1.0.0/docs-1.0.0.tar.gz', 'w:gz') as archive:
        archive.add(builds['1.0.0'], 'html')
    with pytest.raises(SystemExit, match=r'no index\.html at its top, .* the docs of 1\.0\.0: .* pack them again'):
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)
    assert list(tmp_path.iterdir()) == []


def test_a_release_whose_tag_lacks_the_v_is_not_called_a_pre_release(script, github, builds, tmp_path):
    (github / '2.2.0').mkdir()
    with pytest.raises(SystemExit, match=r'the tag 2\.2\.0 is not of the form vX\.Y\.Z, .* publish the release again'):
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)


def test_a_release_with_another_kind_of_number_is_not_left_out_silently(script, github, builds, tmp_path):
    (github / 'v2.1.0rc1/prerelease').unlink()
    with pytest.raises(SystemExit, match=r'v2\.1\.0rc1 .* mark it as a pre-release'):
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)


@pytest.mark.parametrize(('arguments', 'message'), [
    (['1.0.0'], r'1\.0\.0 is not VERSION=FOLDER'),
    (['1.0.0=a', '1.0.0=b'], r'1\.0\.0 is given twice'),
])
def test_an_argument_that_cannot_be_read_stops_the_run(script, tmp_path, arguments, message):
    with pytest.raises(SystemExit, match=message):
        script.main([str(tmp_path / 'site'), *arguments])


# ----------------------------------------------------------------------------------------------
# the workflows
# ----------------------------------------------------------------------------------------------
def jobs_of(workflow):
    yaml = pytest.importorskip('yaml')
    return yaml.safe_load((REPO_ROOT / '.github/workflows' / workflow).read_text(encoding='utf-8'))['jobs']


def test_the_docs_are_built_and_checked_in_one_place():
    yaml = pytest.importorskip('yaml')
    action = '.github/actions/build-docs'
    for workflow, job in {'docs.yml': 'build', 'release.yml': 'docs'}.items():
        assert f'./{action}' in [step.get('uses') for step in jobs_of(workflow)[job]['steps']]
    for path in (REPO_ROOT / '.github/workflows').iterdir():
        assert 'sphinx-build' not in path.read_text(encoding='utf-8'), path.name
    steps = yaml.safe_load((REPO_ROOT / action / 'action.yml').read_text(encoding='utf-8'))['runs']['steps']
    commands = [step['run'] for step in steps if 'run' in step]
    checks = [f'python docs/{path.name}' for path in sorted((REPO_ROOT / 'docs').glob('check_*.py'))]
    assert len(checks) >= 3
    assert sorted(command.rpartition(' ')[0] for command in commands[-len(checks):]) == checks


def test_nothing_is_uploaded_before_the_docs_are_built_nor_shown_before_the_upload():
    jobs = jobs_of('release.yml')
    assert jobs['docs'].get('needs') == 'build', 'with a wrong tag, it would advise to attach the docs to that release'
    assert set(jobs['publish-pypi']['needs']) == {'test', 'build', 'docs'}, 'an upload cannot be taken back'
    assert set(jobs['publish-docs']['needs']) == {'docs', 'publish-pypi'}
    assert '!github.event.release.prerelease' in jobs['publish-docs']['if']


@pytest.mark.parametrize(('version', 'is_ticked', 'passes'), [
    ('1.1.0', False, True), ('1.1.0', True, False), ('1.1.0rc1', True, True), ('1.1.0rc1', False, False)])
def test_a_release_with_the_wrong_box_for_pre_releases_is_not_uploaded(
        tmp_path, monkeypatch, version, is_ticked, passes):
    """Else 1.1.0 would be on PyPI and never on the site, and 1.1.0rc1 would stop docs.yml"""
    pytest.importorskip('tomllib')
    if shutil.which('bash') is None:
        pytest.skip('needs bash')
    files = {'pyproject.toml': f'[project]\nversion = "{version}"\n', 'CHANGELOG.md': f'## [{version}] - 2027-01-15\n',
             'CITATION.cff': f'version: {version}\ndate-released: 2027-01-15\n'}
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding='utf-8')
    (tmp_path / 'python').symlink_to(sys.executable)
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.setenv('GITHUB_REF_NAME', f'v{version}')
    [check] = [step['run'] for step in jobs_of('release.yml')['build']['steps'] if 'CITATION.cff' in str(step)]
    # what GitHub fills in before it runs the step
    for name, value in {'event_name': 'release', 'event.release.prerelease': str(is_ticked).lower()}.items():
        check = check.replace(f'${{{{ github.{name} }}}}', value)
    done = subprocess.run(['bash', '-e', '-c', check], cwd=tmp_path, capture_output=True, text=True)
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    assert passes or f'pre-release\' has to be {str(not is_ticked).lower()} for {version}' in done.stdout


def test_the_docs_of_a_new_release_reach_the_site(script, github, builds, tmp_path, monkeypatch):
    """
    The shell steps of the two workflows as GitHub runs them one after the other, for an invented release 2.1.0

    The settings around the steps are compared too, because publish-docs first runs when the package is on PyPI.
    """
    pytest.importorskip('tomllib')
    if shutil.which('bash') is None:
        pytest.skip('needs bash')
    (github / 'programs/python').symlink_to(sys.executable)
    monkeypatch.setenv('GITHUB_REF_NAME', 'v2.1.0')

    def checkout(folder, build, version='2.1.0'):
        """What a job has when its docs are built: a clone without tags, and docs/_build/html"""
        git(tmp_path, 'clone', '-q', '--depth', '1', '--no-tags', f'file://{origin}', folder)
        for name in ('assemble_site.py', 'version_picker.js'):
            shutil.copy(REPO_ROOT / 'docs' / name, tmp_path / folder / 'docs')
        (tmp_path / folder / 'pyproject.toml').write_text(f'[project]\nversion = "{version}"\n', encoding='utf-8')
        shutil.copytree(build, tmp_path / folder / 'docs/_build/html')

    def run(workflow, job, folder):
        for step in jobs_of(workflow)[job]['steps']:
            if 'run' in step:
                # gh takes the repository from a clone, which publish-docs does not have. The script names it itself
                needed = ['GH_TOKEN'] if 'gh ' in step['run'] or '--stored' in step['run'] else []
                needed += ['GH_REPO'] if 'gh ' in step['run'] else []
                assert set(needed) <= set(step.get('env', {})), step['name']
                command = ['bash', '-e', '-c', step['run']]
                done = subprocess.run(command, cwd=tmp_path / folder, capture_output=True, text=True)
                assert done.returncode == 0, done.stdout + done.stderr

    origin = tmp_path / 'origin'
    git(tmp_path, 'clone', '-q', script.REPO_ROOT, origin)
    # the docs of the release are packed, and tried in a site, before anything is uploaded and before it has a tag here
    checkout('release', builds['2.0.0'])
    run('release.yml', 'docs', 'release')
    assert (tmp_path / 'release/docs/_build/site/dev/index.html').is_file(), 'docs.yml puts dev/ into the site too'
    # a pre-release is packed too, and tried in no site
    checkout('candidate', builds['2.0.0'], '2.1.0rc1')
    run('release.yml', 'docs', 'candidate')
    assert (tmp_path / 'candidate/docs-2.1.0rc1.tar.gz').is_file()
    # a patch release takes the place of the one before it. This one has its tag, and is not in the list of GitHub yet
    git(origin, 'tag', 'v2.0.1')
    checkout('patch', builds['2.0.0'], '2.0.1')
    run('release.yml', 'docs', 'patch')
    assert (tmp_path / 'patch/docs/_build/site/index.html').is_file()
    assert asked(github, 'release upload') == asked(github, 'workflow run') == []
    # the release is out, and what it stored starts docs.yml
    git(origin, 'tag', 'v2.1.0')
    (github / 'v2.1.0/draft').unlink()
    (tmp_path / 'downloaded').mkdir()
    jobs = jobs_of('release.yml')
    [kept, fetched] = [step['with'] for job in ('docs', 'publish-docs') for step in jobs[job]['steps']
                       if 'load-artifact' in step.get('uses', '')]
    assert kept['name'] == fetched['name']
    for file in (tmp_path / 'release').glob(kept['path']):
        shutil.copy(file, tmp_path / 'downloaded')
    assert jobs['publish-docs']['permissions'] == {'contents': 'write', 'actions': 'write'}
    run('release.yml', 'publish-docs', 'downloaded')
    assert asked(github, 'workflow run') == [['docs.yml', '--ref', 'main']]
    checkout('main', builds['dev'])
    run('docs.yml', 'build', 'main')
    # what is published, and not only after a push
    jobs = jobs_of('docs.yml')
    [assemble, upload] = [step for step in jobs['build']['steps'] if 'docs/_build/site' in str(step)]
    assert assemble['if'] == upload['if'] == jobs['deploy']['if'] == "github.ref == 'refs/heads/main'"
    assert jobs['deploy']['needs'] == 'build'
    triggers = '\non:\n  push:\n    branches: [main]\n  pull_request:\n  workflow_dispatch:\n'
    assert triggers in read(REPO_ROOT, '.github/workflows/docs.yml'), 'release.yml starts it with the last of these'
    [page] = open_pages(tmp_path / 'main' / upload['with']['path'], '')
    assert page['list'] == ['in development', '2.1 (latest)', '2.0', '1.1', '1.0']
