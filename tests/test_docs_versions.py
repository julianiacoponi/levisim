"""
The docs of every version in one site: docs/assemble_site.py puts them together, docs/version_picker.js switches

Each version here is a handful of invented pages, with the parts of furo's pages that the script and the switch look
for, and a small git repository holds the files at the tags. Nothing is built with Sphinx and nothing is downloaded.
"""
import contextlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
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
# each release has the files of the one before, and these
FILES_AT_TAGS = {
    'v1.0.0': {
        'levisim/trap.py': TRAP, 'levisim/examples/__init__.py': 'def main():\n    pass\n',
        'docs/index.md': '', 'docs/guide/traps.md': '', 'docs/guide/old.md': '', 'notebooks/tour.ipynb': '{}',
    },
    'v1.1.2': {'levisim/trap.py': f'import math\n\n\n{TRAP}', 'docs/guide/first_name.md': ''},
    'v2.0.0': {'docs/guide/second_name.md': ''},
}
# one page of each version that the others do not have
ONLY_IN = {
    '1.0.0': 'guide/old.html', '1.1.2': 'guide/first_name.html', '2.0.0': 'guide/second_name.html',
    'dev': 'guide/coming.html',
}
SPHINX_PAGE = '''<!doctype html>
<html class="no-js" lang="en" data-content_root="{up}">
<head><title>{title} - levisim</title></head>
<body>
<aside>
  <a class="sidebar-brand" href="{up}index.html">levisim</a>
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
TRAPS = f'''
<a href="{REPO_URL}blob/main/levisim/trap.py">code</a>
<a href="{REPO_URL}tree/main/notebooks">notebooks</a>
<a href="{REPO_URL}blob/main/levisim/gone.py">gone</a>
<a href="{SITE_URL}guide/traps.html#title">here</a>
<a href="../_autosummary/levisim.trap.html#levisim.trap.Trap">Trap</a>
<pre>&quot;{REPO_URL}blob/main/levisim/trap.py&quot;</pre>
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
    files = {path: text.replace('</head>', f'{head(path)}</head>') for path, text in pages.items()}
    files |= {
        'objects.inv': f'inventory of {version}', '_sources/index.md.txt': '', '_static/brand/film.gif': 'x' * 101_000,
        'labs/shared/links.js': f"const DOCS = '{SITE_URL}', code = (path) => `{REPO_URL}blob/main/${{path}}`;\n",
    }
    for path, text in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding='utf-8')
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
    folder = tmp_path_factory.mktemp('repository')
    git(folder, 'init', '-q')
    for tag, files in FILES_AT_TAGS.items():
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
  list.value = version;
  list.dispatchEvent(new Event('change', { bubbles: true }));
};

process.stdout.write(JSON.stringify(visits.map(([file, address, act]) => {
  const html = readFileSync(new URL(file), 'utf8'), at = new URL(address), opened = [];
  const open = (to) => { opened.push(new URL(to, at).href); };
  installPage(html, { canvas: () => {} });
  document.title = /<title>([^<]*)/.exec(html)[1];
  globalThis.location = {
    get href() { return at.href; }, set href(to) { open(to); },
    get hash() { return at.hash; }, set hash(to) { at.hash = to; },
    get search() { return at.search; }, replace: open,
  };
  globalThis.history = { replaceState: (state, title, to) => { at.href = new URL(to, at).href; } };
  for (const script of all('script')) {
    const source = script.getAttribute('src');
    vm.runInThisContext(source ? readFileSync(new URL(source, file), 'utf8') : script.textContent);
  }
  eval(act);
  return {
    opened,
    address: at.href,
    chosen: all('.lvv select')[0]?.value,
    list: all('.lvv option').map(option => option.textContent),
    buttons: all('.lvv button').map(button => [button.textContent, button.getAttribute('aria-pressed')]),
    notes: all('.lvv-note').map(note => note.textContent),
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


@pytest.mark.parametrize(('folder', 'tag', 'line'), [('', 'v2.0.0', 4), ('1.1/', 'v1.1.2', 4), ('1.0/', 'v1.0.0', 1)])
def test_links_to_the_code_lead_to_the_tag_of_the_release(site, folder, tag, line):
    at_tag = f'{REPO_URL}blob/{tag}/'
    traps = links(site, f'{folder}guide/traps.html')
    assert traps['code'] == f'{at_tag}levisim/trap.py'
    assert traps['notebooks'] == f'{REPO_URL}tree/{tag}/notebooks'
    assert traps['gone'] == f'{REPO_URL}blob/main/levisim/gone.py', 'the release has no such file'
    in_text = f'&quot;{REPO_URL}blob/main/levisim/trap.py&quot;'
    assert in_text in read(site, f'{folder}guide/traps.html'), 'the text of a page was changed'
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
@pytest.mark.parametrize(('page', 'version'), [('guide/old.html', '1.0'), ('guide/first_name.html', '1.1')])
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
    # after "back" the list has to name the version that is open
    assert [page['chosen'] for page in pages] == ['2.0', '1.0', '1.1', '2.0', '2.0', 'dev', '2.0']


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
    # the reader neither copies the title with the address nor takes it to another version
    assert front['address'] == SITE_URL + folder
    assert not any('missing' in link for link in front['links'].values())
    assert left_again['opened'] == [f'{SITE_URL}dev/']


def test_an_older_version_says_that_a_newer_one_exists(site):
    older, gone, in_development, latest = open_pages(
        site, '1.0/guide/traps.html#title', '1.0/guide/old.html', 'dev/guide/traps.html', 'guide/traps.html')
    assert older['notes'] == ['These docs describe levisim 1.0. Go to 2.0, the latest release.']
    assert older['links'] == {'Go to 2.0': f'{SITE_URL}guide/traps.html#title'}
    assert gone['notes'] == [
        'These docs describe levisim 1.0. This page is not in the docs of 2.0, the latest release.']
    assert gone['links'] == {'the docs of 2.0': f'{SITE_URL}?missing=Old'}
    assert in_development['notes'] == [
        'These docs describe levisim as it is being developed. Go to 2.0, the latest release.']
    assert latest['notes'] == []


@pytest.mark.parametrize('page', ['labs/', 'labs/trap/', 'ga/'])
def test_the_standalone_pages_have_the_note_and_no_switch(site, page):
    older, closed, latest = open_pages(site, f'1.0/{page}', (f'1.0/{page}', 'press("×")'), page)
    assert older['notes'] == ['This page belongs to levisim 1.0. Go to 2.0, the latest release.×']
    assert older['links'] == {'Go to 2.0': f'{SITE_URL}{page}'}
    assert older['list'] == []
    assert closed['notes'] == latest['notes'] == []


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


def test_a_folder_that_exists_is_not_overwritten(script, builds, tmp_path):
    (tmp_path / 'site').mkdir()
    (tmp_path / 'site/mine.txt').write_text('mine', encoding='utf-8')
    with pytest.raises(SystemExit, match='site exists already'):
        script.assemble(tmp_path / 'site', {'1.0.0': builds['1.0.0']})
    assert [path.name for path in tmp_path.rglob('*')] == ['site', 'mine.txt']


def test_a_site_inside_one_of_its_builds_is_refused(script, builds, tmp_path):
    build = shutil.copytree(builds['1.0.0'], tmp_path / 'build')
    with pytest.raises(SystemExit, match='is inside'):
        script.assemble(build / 'site', {'1.0.0': build})
    assert not (build / 'site').exists()


@pytest.mark.parametrize('version', ['1.0.0', '2.0.0'])
@pytest.mark.parametrize(('body', 'link'), [
    ('<a href="nowhere.html">x</a>', 'nowhere.html'),
    ('<a href="../index.html#nowhere">x</a>', '../index.html#nowhere'),
    ('<img src="../_images/nowhere.png">', '../_images/nowhere.png'),
    (f'<a href="{SITE_URL}guide/nowhere.html">x</a>', f'{SITE_URL}guide/nowhere.html'),
])
def test_a_broken_link_stops_the_run_and_leaves_nothing_behind(script, builds, tmp_path, version, body, link):
    broken = shutil.copytree(builds[version], tmp_path / 'broken')
    (broken / 'guide/traps.html').write_text(sphinx_page('guide/traps.html', body), encoding='utf-8')
    with pytest.raises(SystemExit) as stopped:
        script.assemble(tmp_path / 'site', {**builds, version: broken})
    page = 'guide/traps.html' if version == '2.0.0' else '1.0/guide/traps.html'
    assert f'{page} -> {link}' in str(stopped.value)
    assert [path.name for path in tmp_path.iterdir()] == ['broken']


def test_the_one_known_broken_anchor_is_accepted(script, builds, tmp_path):
    """Sphinx leaves Greek letters out of an anchor, but not out of the [docs] link to it in a listing of the code"""
    build = shutil.copytree(builds['2.0.0'], tmp_path / 'build')
    to_property = '<a href="../../_autosummary/levisim.trap.html#levisim.trap.Trap.Ωx">[docs]</a>'
    listing = sphinx_page('_modules/levisim/trap.html', LISTING + to_property)
    (build / '_modules/levisim/trap.html').write_text(listing, encoding='utf-8')
    script.assemble(tmp_path / 'site', {'2.0.0': build})
    assert (tmp_path / 'site/index.html').is_file()


def test_the_size_of_each_version_is_printed(assembled):
    for name in ('dev', '2.0', '1.1', '1.0', 'all'):
        assert re.search(rf'^{re.escape(name)} .* \d+\.\d MB$', assembled[1], re.M), assembled[1]


def test_a_site_that_is_too_big_for_github_stops_the_run(script, builds, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(script, 'LIMIT_MB', 0.1)
    with pytest.raises(SystemExit, match=r'bigger than 0\.1 MB'):
        script.assemble(tmp_path / 'site', builds)
    assert list(tmp_path.iterdir()) == []
    assert re.search(r'^1\.0 .* MB$', capsys.readouterr().out, re.M), 'the sizes say what takes the space'


# ----------------------------------------------------------------------------------------------
# the stored docs of the releases on GitHub
# ----------------------------------------------------------------------------------------------
def on_github(tag, *files, draft=False, prerelease=False):
    return {'tag': tag, 'draft': draft, 'prerelease': prerelease, 'files': list(files)}


@pytest.fixture
def releases():
    """The releases on GitHub by their tags. The docs of 1.1.1 are not needed, because 1.1.2 replaces them"""
    return {release['tag']: release for release in [
        on_github('v2.1.0', draft=True), on_github('v2.1.0rc1', prerelease=True),
        on_github('v2.0.0', 'docs-2.0.0.tar.gz'), on_github('v1.1.2', 'docs-1.1.2.tar.gz'), on_github('v1.1.1'),
        on_github('v1.0.0', 'docs-1.0.0.tar.gz'), on_github('v0.1.1'),
    ]}


@pytest.fixture
def downloaded(script, builds, releases, monkeypatch):
    """The files that gh, the GitHub command line, was asked to download. An invented one stands in for it"""
    files, real = [], script.output_of

    def output_of(*command):
        if command[0] != 'gh':
            return real(*command)
        if command[1] == 'api':
            return '\n'.join(json.dumps(release) for release in releases.values()).encode()
        assert command[1:3] == ('release', 'download')
        file, folder = (command[command.index(option) + 1] for option in ('--pattern', '--dir'))
        assert file in releases[command[3]]['files']
        with tarfile.open(Path(folder) / file, 'w:gz') as archive:
            archive.add(builds[command[3].removeprefix('v')], '.')
            archive.addfile(tarfile.TarInfo('./._index.html'))       # what tar adds on a Mac
        files.append(file)
        return b''

    monkeypatch.setattr(script, 'output_of', output_of)
    return files


def test_the_stored_docs_of_every_release_are_downloaded(script, downloaded, builds, tmp_path):
    script.main([str(tmp_path / 'site'), '--stored', f'dev={builds["dev"]}'])
    assert sorted(downloaded) == ['docs-1.0.0.tar.gz', 'docs-1.1.2.tar.gz', 'docs-2.0.0.tar.gz']
    assert open_pages(tmp_path / 'site', '')[0]['list'] == ['in development', '2.0 (latest)', '1.1', '1.0']
    assert not list(tmp_path.rglob('._*'))
    assert [path.name for path in tmp_path.iterdir()] == ['site']


def test_docs_given_by_hand_take_the_place_of_the_stored_ones(script, downloaded, releases, builds, tmp_path):
    """That is how a correction is previewed, and how a release is tried before its docs are stored"""
    releases['v2.0.0']['files'] = []
    script.assemble(tmp_path / 'site', {'2.0.0': builds['2.0.0']}, stored=True)
    assert sorted(downloaded) == ['docs-1.0.0.tar.gz', 'docs-1.1.2.tar.gz']
    assert open_pages(tmp_path / 'site', '')[0]['list'] == ['2.0 (latest)', '1.1', '1.0']


def test_a_release_without_stored_docs_stops_the_run(script, downloaded, releases, builds, tmp_path):
    releases['v2.0.0']['files'], releases['v1.0.0']['files'] = ['docs-2.0.tar.gz'], []
    with pytest.raises(SystemExit) as stopped:
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)
    for release in ('2.0.0', '1.0.0'):
        assert f'gh release upload v{release} docs-{release}.tar.gz' in str(stopped.value)
    assert '1.1.2' not in str(stopped.value)
    assert (downloaded, list(tmp_path.iterdir())) == ([], [])


def test_a_release_with_another_kind_of_number_is_not_left_out_silently(script, downloaded, releases, builds, tmp_path):
    releases['v2.1.0rc1']['prerelease'] = False
    with pytest.raises(SystemExit, match=r'v2\.1\.0rc1 .* mark it as a pre-release'):
        script.assemble(tmp_path / 'site', {'dev': builds['dev']}, stored=True)


@pytest.mark.parametrize(('arguments', 'message'), [
    (['1.0.0'], r'1\.0\.0 is not VERSION=FOLDER'),
    (['1.0.0=a', '1.0.0=b'], r'1\.0\.0 is given twice'),
])
def test_an_argument_that_cannot_be_read_stops_the_run(script, tmp_path, arguments, message):
    with pytest.raises(SystemExit, match=message):
        script.main([str(tmp_path / 'site'), *arguments])
