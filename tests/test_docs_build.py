"""
What docs/conf.py adds to a build of the documentation

- the two icons at the top of a page lead to files that exist (issue #232);
- a build that cannot reach the sites of Python and NumPy still has their link targets (issue #233).
"""
import importlib.util
import re
import sys
import zlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / 'docs'

pytestmark = pytest.mark.skipif(not (DOCS / 'conf.py').is_file(), reason='needs docs/ (a clone of the repository)')


def load_conf():
    path = list(sys.path)
    spec = importlib.util.spec_from_file_location('levisim_docs_conf', DOCS / 'conf.py')
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)
    sys.path[:] = path          # conf.py puts the checkout and docs/_ext first, which no other test should see
    return conf


class App:
    """Stands in for Sphinx: keeps what conf.py connects to its events, in the order in which Sphinx calls it"""

    def __init__(self, conf):
        self.connected = []
        conf.setup(self)

    def connect(self, event, handler, priority=500):
        self.connected.append((priority, event, handler))

    def handlers(self, event):
        return [handler for _, name, handler in sorted(self.connected, key=lambda one: one[0]) if name == event]


def icons(pagename, suffix):
    """{icon: address} at the top of a page, as the templates of furo make them from the context of the page"""
    conf = load_conf()
    theme = {'source_view_link': '', 'source_edit_link': '', 'top_of_page_buttons': '', **conf.html_theme_options}
    context = {f'theme_{name}': value for name, value in theme.items()}
    context['page_source_suffix'] = suffix
    for handler in App(conf).handlers('html-page-context'):
        handler(None, pagename, 'page.html', context, None)
    if not context['page_source_suffix']:
        return {}
    buttons = context['theme_top_of_page_buttons']
    written = f'{context["theme_source_directory"]}{pagename}{context["page_source_suffix"]}'
    return {button: context[f'theme_source_{button}_link']
            or f'{context["theme_source_repository"]}{kind}/{context["theme_source_branch"]}/{written}'
            for button, kind in (('view', 'blob'), ('edit', 'edit')) if buttons == '' or button in buttons}


@pytest.mark.parametrize(('pagename', 'suffix', 'source', 'shown'), [
    ('guide/paul_traps', '.md', 'docs/guide/paul_traps.md', {'view', 'edit'}),
    ('_autosummary/levisim.physics.trap', '.rst', 'levisim/physics/trap.py', {'view', 'edit'}),
    ('_autosummary/levisim.examples', '.rst', 'levisim/examples/__init__.py', {'view', 'edit'}),
    ('_notebooks/papers/cavity/2020_delic_ground_state_cooling_science', '.ipynb',
     'notebooks/papers/cavity/2020_delic_ground_state_cooling_science.ipynb', {'view'}),
    ('_notebooks/papers/cavity', '.md', None, set()),        # the lists of notebooks are written by conf.py
    ('_notebooks/tutorials', '.md', None, set()),
])
def test_the_icons_of_a_page_lead_to_the_file_that_it_is_made_from(pagename, suffix, source, shown):
    links = icons(pagename, suffix)
    for address in links.values():
        path = re.fullmatch(r'https://github\.com/julianiacoponi/levisim/(?:blob|edit)/main/(.+)', address)[1]
        assert (REPO_ROOT / path).is_file(), f'{path} is not in the repository'
        assert path == source
    assert set(links) == shown


# some that the pages of the API link to
TARGETS = {
    'python': [b'float py:class', b'dict py:class', b'pathlib.Path py:class'],
    'numpy': [b'numpy.ndarray py:class'],
}


@pytest.mark.parametrize('offline', [False, True])
def test_a_site_that_cannot_be_reached_has_a_stored_copy_of_its_link_targets(offline, monkeypatch):
    if offline:
        monkeypatch.setenv('LEVISIM_DOCS_OFFLINE', '1')
    else:
        monkeypatch.delenv('LEVISIM_DOCS_OFFLINE', raising=False)
    conf = load_conf()
    assert {'python', 'numpy'} <= set(conf.intersphinx_mapping), 'the links to these are lost'
    for name, (site, places) in conf.intersphinx_mapping.items():
        places = places if isinstance(places, tuple) else (places,)
        stored = [place for place in places if place is not None]       # None is the list on the site itself
        assert stored, f'nothing takes the place of {site} when it cannot be reached'
        assert (None in places) is not offline
        *header, targets = (DOCS / stored[0]).read_bytes().split(b'\n', 4)
        assert header[0] == b'# Sphinx inventory version 2' and b'zlib' in header[3]
        lines = zlib.decompress(targets).splitlines()
        for target in TARGETS[name]:
            assert any(line.startswith(target) for line in lines), target
    assert conf.intersphinx_timeout <= 60, 'a site that never answers holds up the build for ever'
