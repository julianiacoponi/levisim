"""
Puts the docs of every version of levisim into one site

Usage (from the repo root, in a clone that has the tags of the releases: git fetch --tags):
    python docs/assemble_site.py docs/_build/site 1.0.0=FOLDER 1.1.2=FOLDER dev=docs/_build/html
    python docs/assemble_site.py docs/_build/site --stored dev=docs/_build/html

Each FOLDER holds the built docs of a release, or of main (dev). With --stored, the docs of every release since
1.0.0 that is not given by hand are downloaded from its page on GitHub (docs-X.Y.Z.tar.gz) with the GitHub
command line, gh. This is how .github/workflows/docs.yml makes the site that it publishes.

The latest release is at the root of the site, so existing links keep working. Each older one has a folder with
its number (1.0/, 1.1/, ...: the last patch release of each minor version), and main has dev/. Nothing is built
again. The pages are adapted as they are copied:

- every page with a sidebar gets the switch between the versions (docs/version_picker.js), and every page that is not
  from the latest release a line that says so;
- in a release, links to the code lead to its tag, because main moves on. The pencil ("Edit this page") goes, and
  so does the eye ("View this page") where it leads to a file that the release does not have;
- in an older version and in dev, links that name the site in full, as those of the web labs do, stay in that
  version, and a canonical link tells search engines which page to show instead: that of the latest release.

Three kinds of addresses have a small page that forwards to another one: a page that only older versions have, any
page under the number of the latest release (2.0/guide/... while 2.0 is the latest), and a listing of the code in an
older version, which forwards to the file on GitHub.

The script stops, and leaves nothing behind, if its input is wrong, if a page has no place for the switch or the note,
if a link from one page of the site to another is broken, or if the site is too big for GitHub Pages.
"""
import argparse
import ast
import html
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urljoin

REPO_ROOT = Path(__file__).resolve().parents[1]
PICKER = Path(__file__).with_name('version_picker.js')
REPOSITORY = 'julianiacoponi/levisim'
REPO_URL = f'https://github.com/{REPOSITORY}/'
SITE_URL = 'https://julianiacoponi.github.io/levisim/'
FIRST_RELEASE = '1.0.0'
RELEASE = r'\d+\.\d+\.\d+'
LIMIT_MB = 950  # GitHub Pages publishes at most 1 GB

# only the root of the site keeps these: no page links to them
LEFT_OUT = ('_sources', '.doctrees', '.buildinfo')
# [bytes] an older version and dev do without a brand file of this size that none of their pages shows
BIG = 100_000

# addresses in full, in an attribute of a page or in a string of a script. The quote in front of them tells them from
# the addresses in the text of a page, which stay as they are. In a listing of code, the quote follows a tag
REST = r'''((?:/[^"'`?#]*)?)(?=["'`?#])'''
TO_MAIN = re.compile(rf'''(?<!>.)(?<=["'`]){re.escape(REPO_URL)}(blob|tree)/main{REST}''')
TO_SITE = re.compile(rf'''(?<!>.)(?<=["'`]){re.escape(SITE_URL.rstrip('/'))}{REST}''')
# what Sphinx and furo write: [source], the eye and the pencil, and a canonical link if html_baseurl is set
TO_LISTING = re.compile(r'(?<=href=")(?:\.\./)*_modules/([^"#]+)\.html(?:#([^"]*))?(?=")')
ICON = re.compile(r'<div class="(view|edit)-this-page">.*?</div>', re.S)
CANONICAL = re.compile(r'<link rel="canonical"[^>]*>')
# where the switch and the note about a newer version go, in the pages that Sphinx and furo write
SEARCH = re.compile(r'<form\b[^>]*\bsidebar-search-container\b')
ARTICLE = re.compile(r'<article\b[^>]*>')


def output_of(*command):
    """What a command prints [bytes]"""
    try:
        return subprocess.run(command, cwd=REPO_ROOT, check=True, stdout=subprocess.PIPE).stdout
    except FileNotFoundError:
        instead = ', or give X.Y.Z=FOLDER for each release instead of --stored' if command[0] == 'gh' else ''
        raise SystemExit(f'{command[0]} is not installed: install it{instead}') from None
    except subprocess.CalledProcessError:
        raise SystemExit(f'this command failed, and its message is above: {" ".join(command)}') from None


def numbers(release):
    """'1.10.2' -> (1, 10, 2)"""
    return tuple(int(part) for part in release.split('.'))


def minor(release):
    """'1.10.2' -> '1.10': patch releases share the docs of their minor version"""
    return release.rpartition('.')[0]


def stored_file(release):
    """The name of the file that holds the docs of a release, on its page on GitHub"""
    return f'docs-{release}.tar.gz'


def fixed_part(rest):
    """'/docs/guide/${page}' -> 'docs/guide': the path in an address, up to where a script fills in the rest"""
    return unquote(rest.partition('${')[0]).strip('/')


def relative_address(path):
    """The address of a page from the root of the site: that of a front page ends with its folder"""
    folder, _, name = path.rpartition('/')
    return quote(path if name != 'index.html' else f'{folder}/' if folder else '')


@dataclass
class Version:
    """The docs of one version: the folder of their build, and their place in the site"""
    name: str       # '1.0', or 'dev'
    release: str    # '1.0.2', or '' for the docs in development
    build: Path
    home: str       # '' at the root of the site, else its folder there with a slash

    @cached_property
    def files(self):
        """The paths of all files and folders of the build"""
        return {path.relative_to(self.build).as_posix() for path in self.build.rglob('*')}

    @cached_property
    def pages(self):
        """The paths of all pages of the build"""
        return {path for path in self.files if path.endswith('.html')}

    @cached_property
    def code(self):
        """The paths of all files and folders of the repository at the tag of the release"""
        listing = output_of('git', 'ls-tree', '-r', '-t', '-z', '--name-only', f'v{self.release}')
        return set(listing.decode().split('\0'))

    @cached_property
    def lines(self):
        """{(file, 'Trap.Ωx'): line} of the classes, methods and functions of levisim at the tag of the release"""
        lines = {}

        def collect(file, parent, prefix=''):
            for node in ast.iter_child_nodes(parent):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    lines.setdefault((file, prefix + node.name), node.lineno)
                    collect(file, node, f'{prefix}{node.name}.')

        code = output_of('git', 'archive', f'v{self.release}', 'levisim')
        with tarfile.open(fileobj=io.BytesIO(code)) as archive:
            for member in archive:
                if member.name.endswith('.py'):
                    collect(member.name, ast.parse(archive.extractfile(member).read()))
        return lines

    def code_address(self, module, name=''):
        """
        The address on GitHub of a module at the tag of the release, or of a class or function in it

        It is empty if the release does not have the module.
        """
        for file in (f'{module}.py', f'{module}/__init__.py'):
            if file in self.code:
                line = self.lines.get((file, name))
                return f'{REPO_URL}blob/v{self.release}/{file}' + (f'#L{line}' if line else '')
        return ''


# ----------------------------------------------------------------------------------------------
# input
# ----------------------------------------------------------------------------------------------
def check(site, builds):
    """Stops if the site cannot be made from {release or 'dev': folder of its build}"""
    if site.exists():
        raise SystemExit(f'{site} exists already: delete it, or give another folder')
    for version, folder in builds.items():
        if version != 'dev' and not re.fullmatch(RELEASE, version):
            raise SystemExit(f'{version} is not a version: give X.Y.Z=FOLDER, such as 1.0.0=docs/_build/html, or '
                             'dev=FOLDER')
        if version != 'dev' and numbers(version) < numbers(FIRST_RELEASE):
            raise SystemExit(f'{version} is older than {FIRST_RELEASE}, the first release whose docs are on the site: '
                             'leave it out')
        if not (folder / 'index.html').is_file():
            raise SystemExit(f'{folder} has no index.html at its top, so it does not hold the docs of {version}: '
                             'build them, or pack them again if they are stored (docs/contributing.md says how)')
        if folder.resolve() in site.resolve().parents:
            raise SystemExit(f'{site} is inside {folder}, a build that goes into it: give another folder')
    releases = sorted(set(builds) - {'dev'}, key=numbers)
    for one, later in zip(releases, releases[1:]):
        if minor(one) == minor(later):
            raise SystemExit(f'{one} and {later} share the folder {minor(one)}/ of the site: give only the last, '
                             f'{later}')
    tags = output_of('git', 'tag').decode().split()
    unknown = [f'v{release}' for release in releases if f'v{release}' not in tags]
    if unknown:
        raise SystemExit(f'this clone does not have the tag {", ".join(unknown)}, and links to the code lead to the '
                         'files at the tag: run git fetch --tags')


def releases_to_download(given):
    """
    The releases whose stored docs the site needs besides those that are `given`

    These are the last patch releases of all minor versions since 1.0, without drafts and pre-releases. A number such as
    1.1.0 is no pre-release, whatever its box on GitHub says, which can be ticked at any time.
    """
    listing = output_of('gh', 'api', '--paginate', f'repos/{REPOSITORY}/releases', '--jq', '.[]')
    files = {}
    for release in map(json.loads, listing.splitlines()):
        tag = release['tag_name']
        has_number = re.fullmatch(f'v{RELEASE}', tag)
        if release['draft'] or release['prerelease'] and not has_number:
            continue
        if not has_number:
            raise SystemExit(f'the tag {tag} is not of the form vX.Y.Z, so its docs have no place on the site: publish '
                             'the release again with such a tag, or mark it as a pre-release if it is one')
        files[tag[1:]] = [file['name'] for file in release['assets']]
    since_first = sorted((release for release in files if numbers(release) >= numbers(FIRST_RELEASE)), key=numbers)
    last = {minor(release): release for release in since_first}
    for release in given:
        newest = last.get(minor(release), release)
        if numbers(newest) > numbers(release):
            raise SystemExit(f'{newest} has taken the place of {release} on the site: give its docs instead')
    wanted = [release for name, release in last.items() if name not in map(minor, given)]
    missing = [release for release in wanted if stored_file(release) not in files[release]]
    if missing:
        commands = '\n'.join(f'    gh release upload v{release} {stored_file(release)}' for release in missing)
        raise SystemExit(
            f'no docs are stored on GitHub for {", ".join(missing)}, and the site is not made without them.\n'
            'Just after a release this is normal: release.yml stores its docs once the package is on PyPI, and then '
            'publishes the site.\n'
            'Otherwise make the file as "Correct the docs of a release" in docs/contributing.md says, and attach it:\n'
            f'{commands}')
    return wanted


def download(release, folder):
    """The stored docs of a release, unpacked into a new folder inside `folder`"""
    file, build = folder / stored_file(release), folder / release
    output_of('gh', 'release', 'download', f'v{release}', '--repo', REPOSITORY, '--pattern', file.name,
              '--dir', str(folder))
    with tarfile.open(file) as archive:
        # a file that was packed on a Mac may hold a ._ file beside each file
        members = [member for member in archive if not PurePosixPath(member.name).name.startswith('._')]
        archive.extractall(build, members=members, filter='data')
    file.unlink()
    return build


# ----------------------------------------------------------------------------------------------
# pages
# ----------------------------------------------------------------------------------------------
def forwarding_page(target, address, reason):
    """
    A page that opens another one at the same place and with the same search, and says why

    `target` leads there from this page, and `address` is its address in full.
    """
    target, address = html.escape(target), html.escape(address)
    return ('<!doctype html>\n<meta charset="utf-8">\n<title>levisim</title>\n'
            f'<link rel="canonical" href="{address}">\n'
            f'<noscript><meta http-equiv="refresh" content="0; url={target}"></noscript>\n'
            f'<script>location.replace({json.dumps(target)} + location.search + location.hash)</script>\n'
            f'<p>{reason} <a href="{target}">{address}</a></p>\n')


def adapted(text, path, version, versions):
    """The text of a page or script of a version as it stands in the site"""
    def to_tag(match):
        kind, rest = match.groups()
        known = fixed_part(rest)
        return f'{REPO_URL}{kind}/v{version.release}{rest}' if not known or known in version.code else match[0]

    def to_own_page(match):
        # also if this version no longer has the page, so that the check of the links finds it
        names_version = fixed_part(match[1]).partition('/')[0] in {other.name for other in versions}
        return match[0] if names_version else f'{SITE_URL}{version.name}{match[1]}'

    def to_code(match):
        return version.code_address(match[1], unquote(match[2] or '')) or match[0]

    def without_dead_icons(match):
        # an eye that still leads to main has no file at the tag
        return '' if match[1] == 'edit' or f'{REPO_URL}blob/main/' in match[0] else match[0]

    if version.release:
        text = TO_MAIN.sub(to_tag, text)
    if version.home:
        text = TO_SITE.sub(to_own_page, text)
    if path not in version.pages or '</head>' not in text:
        return text
    if version.release:
        text = ICON.sub(without_dead_icons, TO_LISTING.sub(to_code, text))

    canonical = ''
    if version.home:
        text = CANONICAL.sub('', text)
        best = next((other for other in versions if other.release and path in other.pages), None)
        if best:
            canonical = f'<link rel="canonical" href="{SITE_URL}{relative_address(best.home + path)}">'
    up = '../' * (version.home + path).count('/') or './'
    names = ' '.join(other.name for other in versions)
    with_page = ' '.join(other.name for other in versions if path in other.pages)
    data = (f'data-root="{up}" data-version="{version.name}" data-page="{relative_address(path)}" '
            f'data-versions="{names}" data-with-page="{with_page}"')
    if path.startswith(('labs/', 'ga/')):
        # a web lab, or the geometric algebra page: its note lies over the page, and nothing there waits for the script
        picker = f'<script async src="{up}{PICKER.name}" {data}></script>'
        return text.replace('</head>', f'{canonical}{picker}</head>', 1)
    if not (SEARCH.search(text) and ARTICLE.search(text)):
        raise SystemExit(f'{version.home}{path} has no search box or no article, and the switch and the note go in '
                         'front of these: put them back (html_sidebars in docs/conf.py), or adapt SEARCH and ARTICLE '
                         'in docs/assemble_site.py to what furo writes now')
    # the script stands in the sidebar, and makes the switch before the browser reads the list of pages below it. The
    # note is a part of the page. So nothing moves once the page is on the screen, and the note needs no JavaScript. It
    # stands in front of the article, because the search shows the text of the article under each result
    switch = f'<script {data}>{PICKER.read_text(encoding="utf-8")}</script>'
    text = SEARCH.sub(lambda search: switch + search[0], text.replace('</head>', f'{canonical}</head>', 1), count=1)
    return ARTICLE.sub(lambda start: note(path, version, versions, up) + start[0], text, count=1)


def note(path, version, versions, up):
    """The line at the top of a page that is not from the latest release; `up` leads from the page to the root"""
    latest = next(other for other in versions if other.release)
    if version is latest:
        return ''
    if path in latest.pages:
        link = f'<a href="{up}{relative_address(path)}">Go to {latest.name}</a>'
    else:
        link = f'This page is not in <a href="{up}">the docs of {latest.name}</a>'
    name = version.name if version.release else 'in development'
    return f'<p class="lvv-note">These docs describe levisim {name}. {link}, the latest release.</p>'


def add(version, versions, site):
    """Adds the docs of one version to the site"""
    folder, shown = site / version.home, set()
    for path in sorted(version.files):
        source, target = version.build / path, folder / path
        if source.is_dir() or (version.home and path.partition('/')[0] in LEFT_OUT):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        # instead of the listings of its code, an older version has pages that forward to GitHub
        listing = re.fullmatch(r'_modules/(.+)\.html', path) if version.home and version.release else None
        code = version.code_address(listing[1]) if listing else ''
        if code:
            page = forwarding_page(code, code, f'The code of levisim {version.name} is on GitHub:')
            target.write_text(page, encoding='utf-8')
        elif source.suffix in ('.html', '.js'):
            text = adapted(source.read_text(encoding='utf-8'), path, version, versions)
            shown.update(re.findall(r'brand/[\w./-]+', text))
            target.write_text(text, encoding='utf-8')
        else:
            shutil.copyfile(source, target)
    if version.home:
        static = folder / '_static'
        for file in (static / 'brand').rglob('*'):
            if file.is_file() and file.stat().st_size > BIG and file.relative_to(static).as_posix() not in shown:
                file.unlink()


def add_forwarding_pages(releases, site):
    """Adds a page for each address that would otherwise lead nowhere, and returns {its path: the path of its target}"""
    forwards = {}

    def add_page(path, target, reason):
        forwards[path] = target
        target = relative_address(target)
        (site / path).parent.mkdir(parents=True, exist_ok=True)
        page = forwarding_page('../' * path.count('/') + target, SITE_URL + target, reason)
        (site / path).write_text(page, encoding='utf-8')

    latest, *older = releases
    for path in latest.pages:
        add_page(f'{latest.name}/{path}', path,
                 f'levisim {latest.name} is the latest release, so its docs are at the front of the site:')
    if 'objects.inv' in latest.files:
        shutil.copyfile(site / 'objects.inv', site / latest.name / 'objects.inv')
    last_with = {}
    for version in older:
        for path in version.pages - latest.pages:
            last_with.setdefault(path, version)
    for path, version in last_with.items():
        add_page(path, version.home + path,
                 f'This page is not in the docs of levisim {latest.name}. It was last in those of {version.name}:')
    return forwards


# ----------------------------------------------------------------------------------------------
# checks of the finished site
# ----------------------------------------------------------------------------------------------
def broken_links(site, forwards):
    """
    'page, page -> link' for each link from a page of the site to another one, or to a file, that leads nowhere

    It reads `href`, `src` and `poster` in double quotes, as Sphinx and the web labs write them, and addresses in full
    that begin with https. Links that a script writes are not seen. For the web labs, the tests compare them with the
    files in docs/.
    """
    files = {path.relative_to(site).as_posix() for path in site.rglob('*') if path.is_file()}
    anchors, links = {}, {}
    for page in sorted(files):
        if not page.endswith('.html'):
            continue
        text = (site / page).read_text(encoding='utf-8')
        # the script itself is dropped, but not the address of its file
        text = re.sub(r'(<script\b[^>]*>).*?</script>|<!--.*?-->', r'\1', text, flags=re.S)
        # only what stands inside a tag counts: HTML that a page shows as code has its quotes too
        text = ' '.join(re.findall(r'<[a-zA-Z](?:[^<>"]|"[^"]*")*>', text))
        anchors[page] = {html.unescape(anchor) for anchor in re.findall(r'\s(?:id|name)="([^"]*)"', text)}
        for link in set(re.findall(r'\s(?:href|src|poster)="([^"]*)"', text)):
            # a link that is on many pages of a folder is looked at once
            seen_from = page if link[:1] in ('', '#', '?') else page.rpartition('/')[0]
            links.setdefault((seen_from, link), []).append(page)

    broken = []
    for (_, link), pages in links.items():
        page = pages[0]
        address, _, anchor = urljoin(SITE_URL + quote(page), html.unescape(link)).partition('#')
        if not f'{address}/'.startswith(SITE_URL):
            continue
        path = unquote(address.partition('?')[0]).removeprefix(SITE_URL.rstrip('/')).strip('/')
        if path not in files:
            path = f'{path}/index.html'.lstrip('/')
        # a page that forwards keeps the part after #. One without any anchor is a listing, which forwards to GitHub
        path, anchor = forwards.get(path, path), unquote(anchor)
        has_anchor = not anchor or not anchors.get(path) or anchor in anchors[path]
        # the one known exception: Sphinx leaves Greek letters out of the anchor of a name such as Trap.Ωx, but not out
        # of the [docs] link to it in the listing of the code, which therefore opens the right page at its top
        is_known = '_modules/' in page and not anchor.isascii()
        if path not in files or not (has_anchor or is_known):
            more = f', and {len(pages) - 5} more' if len(pages) > 5 else ''
            broken.append(f'{", ".join(pages[:5])}{more} -> {html.unescape(link)}')
    return broken


def print_sizes(versions, site):
    """Prints how much space each version takes, and returns the size of the site [MB]"""
    def size(folder):
        return sum(path.stat().st_size for path in folder.rglob('*') if path.is_file()) / 1e6

    total = size(site)
    sizes = {version.name: size(site / version.home) for version in versions if version.home}
    for version in versions:
        place = f'in {version.home}' if version.home else 'at the root'
        in_version = sizes.get(version.name, total - sum(sizes.values()))
        print(f'{version.name:5s} {place:12s} {len(version.pages):5d} pages {in_version:7.1f} MB')
    print(f'{"all":31s} {total:7.1f} MB')
    return total


def assemble(site, builds, stored=False):
    """
    Makes the site from {release or 'dev': folder of its build}

    `stored` adds the docs that are stored on GitHub, of all releases that are not given. The site grows in a
    temporary folder beside its place, and appears there when it is finished and checked.
    """
    site, builds = Path(site), {version: Path(folder) for version, folder in builds.items()}
    check(site, builds)
    to_download = releases_to_download(set(builds) - {'dev'}) if stored else []
    if not to_download and not set(builds) - {'dev'}:
        raise SystemExit('there is no release, and the front page of the site is that of the latest one: add '
                         'X.Y.Z=FOLDER, or --stored for all releases on GitHub')
    site.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{site.name}-', dir=site.parent) as scratch:
        scratch = Path(scratch)
        for release in to_download:
            print(f'downloading the docs of {release}', flush=True)
            builds[release] = download(release, scratch)
        check(site, builds)
        latest, *older = sorted(set(builds) - {'dev'}, key=numbers, reverse=True)
        releases = [Version(minor(latest), latest, builds[latest], home='')]
        releases += [Version(minor(release), release, builds[release], home=f'{minor(release)}/') for release in older]
        in_development = [Version('dev', '', builds['dev'], home='dev/')] if 'dev' in builds else []
        versions = in_development + releases

        draft = scratch / 'site'
        for version in versions:
            add(version, versions, draft)
        forwards = add_forwarding_pages(releases, draft)
        shutil.copyfile(PICKER, draft / PICKER.name)

        if print_sizes(versions, draft) > LIMIT_MB:
            raise SystemExit(f'the site is bigger than {LIMIT_MB} MB, and GitHub Pages publishes at most 1 GB: make '
                             'the docs smaller, or leave more out of the older versions in docs/assemble_site.py')
        broken = broken_links(draft, forwards)
        if broken:
            raise SystemExit(f'{len(broken)} links from one page to another lead nowhere:\n    '
                             + '\n    '.join(broken[:50])
                             + '\nCorrect these pages. For those of a release, see "Correct the docs of a release" '
                             'in docs/contributing.md')
        draft.rename(site)
    print(f'{site} is ready, and every link between its pages leads somewhere')


def main(arguments):
    """Makes the site from the arguments of the command line"""
    parser = argparse.ArgumentParser(prog='assemble_site.py',
                                     description='Puts the docs of every version of levisim into one site')
    parser.add_argument('site', help='the folder to make')
    parser.add_argument('builds', nargs='*', metavar='VERSION=FOLDER',
                        help='the built docs of a release (X.Y.Z), or of main (dev)')
    parser.add_argument('--stored', action='store_true',
                        help='add the docs that are stored on GitHub, of all releases that are not given')
    given, builds = parser.parse_intermixed_args(arguments), {}
    for argument in given.builds:
        version, equals, folder = argument.partition('=')
        if not equals:
            raise SystemExit(f'{argument} is not VERSION=FOLDER, such as 1.0.0=docs/_build/html')
        if version in builds:
            raise SystemExit(f'{version} is given twice: give one folder for each version')
        builds[version] = folder
    assemble(given.site, builds, given.stored)


if __name__ == '__main__':
    main(sys.argv[1:])
