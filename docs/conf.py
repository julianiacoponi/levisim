"""
Sphinx configuration for the levisim documentation

Build from the repo root with:
    pip install -r docs/requirements.txt
    sphinx-build -b html -d docs/_build/doctrees docs docs/_build/html
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

# make the in-tree package importable for autodoc, whether or not it is pip-installed
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
# local extensions (docs/_ext): levisim_plotly builds the interactive Plotly figures, and favicons
# gives every page of the built site its favicon links
sys.path.insert(0, str(Path(__file__).resolve().parent / '_ext'))

# ----------------------------------------------------------------------------------------------
# project
# ----------------------------------------------------------------------------------------------
project = 'levisim'
author = 'Julian Iacoponi'
copyright = '2025-2026, Julian Iacoponi'
# the package's own version (pyproject.toml, through the installed metadata or the in-tree fallback,
# which tests/test_packaging.py keeps in step), so the site never disagrees with the release
import levisim  # noqa: E402  (the in-tree package: REPO_ROOT is on sys.path above)

version = release = levisim.__version__

# ----------------------------------------------------------------------------------------------
# extensions
# ----------------------------------------------------------------------------------------------
extensions = [
    # MyST-NB parses both the MyST Markdown pages and the gallery notebooks; it includes and
    # configures myst_parser itself, so myst_parser must not also be listed here
    'myst_nb',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.intersphinx',
    'sphinx_copybutton',
    'sphinxcontrib.mermaid',
    'levisim_plotly',
    'favicons',
]

# myst_nb parses .md and .ipynb ('myst-nb'). '.rst' must come first: autosummary writes its stub
# pages with the first suffix it takes to be reStructuredText, and it cannot tell that the
# 'myst-nb' parser is not (with '.md' first the API stubs came out as unparseable .md files)
source_suffix = {'.rst': 'restructuredtext', '.md': 'myst-nb', '.ipynb': 'myst-nb'}
root_doc = 'index'
templates_path = ['_templates']
html_static_path = ['_static']
html_css_files = ['plotly_furo.css']
html_js_files = ['plotly_furo_theme.js']
exclude_patterns = [
    '_build',
    '_generated',
    '_plot_data',
    '_inventories',
    'requirements.txt',
    'check_sphinx_warnings.py',
    'check_rendered_maths.py',
    'check_favicons.py',
    'assemble_site.py',
    'version_picker.js',
    # the logo and favicon generator and its notes (the files it draws are in _static/brand/)
    'brand',
    # standalone HTML/JS/media geometric-algebra showcase copied by _copy_ga_pages
    'ga',
    # orphan partial tables, if any
    'guide/tables',
    'Thumbs.db',
    '.DS_Store',
]

# MyST: $...$ / $$...$$ maths, \begin{align} environments, ::: fences, definition lists
myst_enable_extensions = ['dollarmath', 'amsmath', 'colon_fence', 'deflist']
# GitHub-style #heading-slug anchors, so the in-page tables of contents written for GitHub work
myst_heading_anchors = 4
# ```mermaid fences (which GitHub renders) become sphinxcontrib-mermaid directives, so the README's
# flowchart of the calculation methods renders on the site too. ```math fences (GitHub's display
# maths) become math directives: unlike a $$ block, which MyST only recognises after a blank line,
# a fence may follow a line of text directly, as it may on GitHub
myst_fence_as_directive = ['mermaid', 'math']

# autodoc / autosummary: one page per public module, generated at build time into _autosummary/
autosummary_generate = True
autosummary_imported_members = False
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
# optional dependencies used by a few helpers/backends only; mocked so autodoc can import every module
autodoc_mock_imports = ['cv2', 'elasticsearch', 'plyer', 'numba', 'miepython']
napoleon_google_docstring = True
napoleon_numpy_docstring = True

# Cross-references to targets Sphinx cannot resolve are NOT errors. Most of the API's docstrings
# are free-form physics notes rather than numpydoc, with no type annotations to resolve.
nitpicky = False

# ----------------------------------------------------------------------------------------------
# notebook gallery (MyST-NB; notebooks are rendered as committed and never executed)
# ----------------------------------------------------------------------------------------------
nb_execution_mode = 'off'
# progress bars and warnings that a notebook wrote to stderr are not part of the gallery
nb_output_stderr = 'remove'
nb_merge_streams = True

# The demo, showcase and paper-reproduction notebooks live in notebooks/, outside this source
# directory, so every build copies them into docs/_notebooks/ (git-ignored) and writes one index
# page per folder there; notebooks.md links those pages. A folder with no notebooks yet gets a
# page saying so, so the build stays warning-free while the gallery fills up.
GALLERY_FOLDERS = {
    'tutorials': (
        'Tutorials',
        'Short, task-focused walk-throughs of the levisim API (`notebooks/tutorials/`).',
    ),
    'showcase': (
        'Showcase',
        'A tour of what levisim can do (`notebooks/showcase/`).',
    ),
    'papers': (
        'Paper reproductions',
        'Published levitated-optomechanics experiments recomputed from their stated physical '
        'parameters (`notebooks/papers/`, organised by topic folder alongside `paper_tools.py` '
        'and digitised figure data in `data/`).',
    ),
}
PAPER_TOPIC_TITLES = {
    'cavity': ('Cavity optomechanics', 'Coherent-scattering cooling, dark modes, optical squeezing, and stationary entanglement (`notebooks/papers/cavity/`).'),
    'rotation': ('Rotation & libration', 'Torsional vibrations, GHz rotation, torque sensing, and 6-DOF libration control (`notebooks/papers/rotation/`).'),
    'binding': ('Optical binding', 'Reciprocal and non-reciprocal light-induced dipole-dipole interactions (`notebooks/papers/binding/`).'),
    'paul': ('Paul & hybrid traps', 'Linear and endcap Paul traps, ultrahigh-Q oscillators, and sympathetic cooling (`notebooks/papers/paul/`).'),
    'magnetic': ('Magnetic & Meissner levitation', 'Diamagnetic magneto-gravitational and superconducting Meissner traps (`notebooks/papers/magnetic/`).'),
    'gravity': ('Quantum gravity', 'Gravity-mediated Gaussian entanglement and decoherence bounds (`notebooks/papers/gravity/`).'),
}
GALLERY_DIR = Path(__file__).resolve().parent / '_notebooks'


def build_notebook_gallery(gallery_dir=GALLERY_DIR, notebooks_dir=REPO_ROOT / 'notebooks'):
    """Copies notebooks/{tutorials,showcase,papers}/**/*.ipynb into `gallery_dir`, mirroring topic folders"""
    shutil.rmtree(gallery_dir, ignore_errors=True)
    gallery_dir.mkdir(parents=True)
    for folder, (title, purpose) in GALLERY_FOLDERS.items():
        source = notebooks_dir / folder
        notebooks = sorted(
            path for path in source.rglob('*.ipynb') if '.ipynb_checkpoints' not in path.parts
        ) if source.is_dir() else []
        if folder == 'papers':
            # Mirror the topic subfolders of notebooks/papers/ (cavity/, rotation/, binding/, paul/, magnetic/, gravity/)
            by_topic = {}
            for notebook in notebooks:
                relative = notebook.relative_to(source)
                target = gallery_dir / folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                notebook_json = close_notebook_heading_gaps(notebook.read_text(encoding='utf-8'))
                target.write_text(rewrite_notebook_docs_links(notebook_json, notebook, target), encoding='utf-8')
                topic = relative.parts[0] if len(relative.parts) > 1 else ''
                by_topic.setdefault(topic, []).append(relative.with_suffix('').as_posix())
            topic_order = [t for t in PAPER_TOPIC_TITLES if t in by_topic] + [
                t for t in sorted(by_topic) if t and t not in PAPER_TOPIC_TITLES
            ]
            topic_pages = []
            for topic in topic_order:
                t_title, t_desc = PAPER_TOPIC_TITLES.get(
                    topic, (topic.capitalize(), f'Notebooks in `notebooks/papers/{topic}/`.')
                )
                topic_entries = by_topic[topic]
                t_body = '```{toctree}\n:maxdepth: 1\n\n' + '\n'.join(topic_entries) + '\n```\n'
                topic_page = gallery_dir / folder / f'{topic}.md'
                topic_page.parent.mkdir(parents=True, exist_ok=True)
                topic_page.write_text(f'# {t_title}\n\n{t_desc}\n\n{t_body}', encoding='utf-8')
                topic_pages.append(f'{folder}/{topic}')
            body = '```{toctree}\n:maxdepth: 2\n\n' + '\n'.join(topic_pages) + '\n```\n' if topic_pages else f'No notebooks in `notebooks/{folder}/` yet.\n'
            (gallery_dir / f'{folder}.md').write_text(f'# {title}\n\n{purpose}\n\n{body}', encoding='utf-8')
            continue

        entries = []
        for notebook in notebooks:
            relative = notebook.relative_to(source)
            target = gallery_dir / folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            notebook_json = close_notebook_heading_gaps(notebook.read_text(encoding='utf-8'))
            target.write_text(rewrite_notebook_docs_links(notebook_json, notebook, target), encoding='utf-8')
            entries.append(f'{folder}/{relative.with_suffix("").as_posix()}')
        if entries:
            body = '```{toctree}\n:maxdepth: 1\n\n' + '\n'.join(entries) + '\n```\n'
        else:
            body = f'No notebooks in `notebooks/{folder}/` yet.\n'
        (gallery_dir / f'{folder}.md').write_text(f'# {title}\n\n{purpose}\n\n{body}', encoding='utf-8')


def close_notebook_heading_gaps(notebook_json):
    """
    Applies `close_heading_level_gaps` across all the markdown cells of a notebook, in order

    Jupyter renders a skipped heading level (a title cell '# ...' followed by '### ...') happily;
    MyST warns about it, which would fail the -W build. The notebook in notebooks/ is untouched.
    """
    nb = json.loads(notebook_json)
    cells = [cell for cell in nb.get('cells', []) if cell.get('cell_type') == 'markdown']
    if not cells:
        return notebook_json
    separator = '\x00levisim-cell-break\x00'
    sources = [''.join(cell['source']) if isinstance(cell['source'], list) else cell['source'] for cell in cells]
    fixed = close_heading_level_gaps(('\n' + separator + '\n').join(sources)).split('\n' + separator + '\n')
    for cell, source in zip(cells, fixed):
        cell['source'] = source
    return json.dumps(nb, ensure_ascii=False, indent=1)


# a Markdown link or image target: ](target) or ](target#anchor), relative paths only
_RELATIVE_LINK = re.compile(r'\]\((?![a-zA-Z][a-zA-Z0-9+.-]*:|#|/)([^)\s#]+)(#[^)\s]*)?\)')


# Retired doc paths mapped to their 1.0 locations so committed notebooks never break gallery builds
_RETIRED_DOC_TARGETS = {
    'two_tone_entanglement/README.md': 'guide/two_tone_entanglement.md',
    'two_tone_entanglement/polarisation_and_two_particles.md': 'guide/two_tone_entanglement.md',
    'guide/stability.md': 'concepts/stability.md',
    'utilities/logging.md': 'utilities.md',
    'utilities/plotting_and_style.md': 'utilities.md',
    'utilities/index.md': 'utilities.md',
    'showcase/index.md': 'showcase.md',
    'showcase/geometric_algebra.md': 'showcase.md',
}


def rewrite_notebook_docs_links(notebook_json, notebook, target, docs_dir=REPO_ROOT / 'docs'):
    """
    Re-points relative links from a notebook's markdown cells into docs/ so they work in its gallery copy

    A notebook in notebooks/tutorials/ links a documentation page as ../../docs/guide/page.md, which is
    right on GitHub; its copy in docs/_notebooks/tutorials/ needs ../../guide/page.md, or MyST cannot
    resolve the cross-reference (a warning, which fails the -W build). Links to anything outside
    docs/ (e.g. to a neighbouring gallery notebook) are left alone. The notebook in notebooks/ is
    untouched.
    """
    def rewrite(match):
        path, anchor = match.group(1), match.group(2) or ''
        resolved = (notebook.parent / path).resolve()
        if docs_dir not in resolved.parents:
            return match.group(0)
        rel_in_docs = resolved.relative_to(docs_dir).as_posix()
        if rel_in_docs in _RETIRED_DOC_TARGETS:
            resolved = docs_dir / _RETIRED_DOC_TARGETS[rel_in_docs]
        return '](' + Path(os.path.relpath(resolved, target.parent)).as_posix() + anchor + ')'

    nb = json.loads(notebook_json)
    changed = False
    for cell in nb.get('cells', []):
        if cell.get('cell_type') != 'markdown':
            continue
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        new_source = _RELATIVE_LINK.sub(rewrite, source)
        if new_source != source:
            cell['source'] = new_source
            changed = True
    return json.dumps(nb, ensure_ascii=False, indent=1) if changed else notebook_json


# The API pages link to the documentation of Python and NumPy, whose sites list their link targets in an inventory
# (None). When a site cannot be reached, the build takes the copy in docs/_inventories/ instead, which
# docs/contributing.md says how to refresh. Set LEVISIM_DOCS_OFFLINE=1 to use only the copies
_PUBLISHED = () if os.environ.get('LEVISIM_DOCS_OFFLINE') else (None,)
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', (*_PUBLISHED, '_inventories/python.inv')),
    'numpy': ('https://numpy.org/doc/stable/', (*_PUBLISHED, '_inventories/numpy.inv')),
}
intersphinx_timeout = 20  # [s]

# ----------------------------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------------------------
html_theme = 'furo'
html_title = 'levisim'
# The logo and the favicon are drawn by docs/brand/make_brand_assets.py into docs/_static/brand/.
# The sidebar shows the variant with a heavier ket, which holds at the 200 px it is given there; the logo
# is the name, so the text title beside it is hidden. The theme writes the link to the SVG favicon;
# docs/_ext/favicons.py adds the .ico and apple-touch links, and covers the pages Sphinx does not write.
html_favicon = '_static/brand/favicon.svg'
html_theme_options = {
    'source_repository': 'https://github.com/julianiacoponi/levisim/',
    'source_branch': 'main',
    'source_directory': 'docs/',
    'light_logo': 'brand/levisim_logo_sidebar_light.svg',
    'dark_logo': 'brand/levisim_logo_sidebar_dark.svg',
    'sidebar_hide_name': True,
}
copybutton_prompt_text = r'>>> |\.\.\. |\$ '
copybutton_prompt_is_regexp = True

# ----------------------------------------------------------------------------------------------
# GitHub-flavoured maths -> MyST maths
# ----------------------------------------------------------------------------------------------
# The README and the two-tone study pages are written for GitHub, whose maths syntax is
# $`x`$ inline and ```math fenced blocks. MyST's dollarmath wants $x$ inline. Rather than keep
# two copies, the inline maths is converted in memory as Sphinx reads it (the files on disk are
# untouched, so they still render on GitHub). The ```math fences need no conversion: they are
# read as math directives (myst_fence_as_directive above).
_GITHUB_INLINE_MATH = re.compile(r'\$`(.+?)`\$')
_HEADING = re.compile(r'^(#{1,6})([ \t].*)$')

# pages written for GitHub, rendered as they are on disk apart from these in-memory conversions
GITHUB_PAGES = ()


def github_math_to_myst(text):
    """Converts GitHub inline maths ($`x`$) to MyST dollarmath ($x$)"""
    return _GITHUB_INLINE_MATH.sub(lambda m: '$' + m.group(1).strip() + '$', text)


def close_heading_level_gaps(text):
    """
    Renumbers Markdown headings so no level is skipped (e.g. H1 -> H3 becomes H1 -> H2)

    GitHub renders a skipped level happily; docutils cannot nest a section two levels down.
    Headings inside ``` fences are left alone.
    """
    lines, stack, in_fence = [], [], False
    for line in text.split('\n'):
        if line.lstrip().startswith('```'):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            level = len(match.group(1))
            while stack and stack[-1] >= level:
                stack.pop()
            stack.append(level)
            line = '#' * len(stack) + match.group(2)
        lines.append(line)
    return '\n'.join(lines)


def _convert_source(app, docname, source):
    source[0] = github_math_to_myst(source[0])
    if docname.startswith(GITHUB_PAGES):
        source[0] = close_heading_level_gaps(source[0])


def _convert_include(app, relative_path, parent_docname, content):
    content[0] = github_math_to_myst(content[0])


# ----------------------------------------------------------------------------------------------
# instances of third-party classes re-exported by levisim
# ----------------------------------------------------------------------------------------------
def _point_reexported_instances_to_their_docs(app, what, name, obj, options, lines):
    """
    Replaces the docstring of a module-level instance of a third-party class with a pointer to it

    autodoc shows such an instance (e.g. levisim.core.logger.logger, which is loguru's logger) with
    its class's docstring, written for that package's own documentation and full of substitutions
    that are undefined here. The levisim module's own docstring says what levisim does with it.
    """
    if what != 'data':
        return
    cls = type(obj)
    if cls.__module__.split('.')[0] in ('levisim', 'builtins', 'numpy'):
        return
    package = cls.__module__.split('.')[0]
    lines[:] = [f'An instance of ``{cls.__qualname__}`` from ``{package}``; see that package\'s documentation.']


def _build_notebook_gallery_hook(app):
    """Builds docs/_notebooks/ on Sphinx builder-inited rather than at conf.py import time"""
    build_notebook_gallery()


def _point_icons_to_the_source(app, pagename, templatename, context, doctree):
    """
    Points the two icons at the top of a generated page to the file that the page is made from

    Furo takes every page for a file under docs/, but a page of the API comes from a module of levisim, and that of a
    notebook from notebooks/. A notebook has the eye ("View this page") without the pencil ("Edit this page"), because
    GitHub would open its JSON. The lists of notebooks have neither, because this file writes them.
    """
    folder, _, name = pagename.partition('/')
    if folder not in ('_autosummary', '_notebooks'):
        return
    module = name.replace('.', '/')
    paths = [f'notebooks/{name}.ipynb'] if folder == '_notebooks' else [f'{module}.py', f'{module}/__init__.py']
    source = next((path for path in paths if (REPO_ROOT / path).is_file()), None)
    repository, branch = html_theme_options['source_repository'], html_theme_options['source_branch']
    context['theme_source_view_link'] = f'{repository}blob/{branch}/{source}'
    context['theme_source_edit_link'] = f'{repository}edit/{branch}/{source}'
    buttons = ['view'] if folder == '_notebooks' else ['view', 'edit']
    context['theme_top_of_page_buttons'] = buttons if source else []


def _copy_web_labs(app, exception):
    """Copies levisim/web/static into <outdir>/labs/ so GitHub Pages serves the Three.js labs"""
    if exception is not None or app.builder.format != 'html':
        return
    src = REPO_ROOT / 'levisim' / 'web' / 'static'
    if not src.is_dir():
        return
    dst = Path(app.outdir) / 'labs'
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


def _copy_ga_pages(app, exception):
    """Copies docs/ga (the geometric-algebra scenes: page, scripts, data, films) into <outdir>/ga/"""
    if exception is not None or app.builder.format != 'html':
        return
    src = Path(__file__).resolve().parent / 'ga'
    if not src.is_dir():
        return
    dst = Path(app.outdir) / 'ga'
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


def _keep_first_lines_whole(app, what, name, obj, options, lines):
    """
    napoleon takes the words before a colon in the first line of a property's docstring for its type, and shows them after the
    rest of the description. With a line break after the colon it leaves them where they are
    """
    if what in ('property', 'attribute') and lines and (colon := re.search(r'(?<!:):(?=\s)', lines[0])):
        lines[:1] = [lines[0][:colon.end()], lines[0][colon.end():].strip()]


def setup(app):
    app.connect('builder-inited', _build_notebook_gallery_hook)
    app.connect('source-read', _convert_source)
    app.connect('include-read', _convert_include)
    app.connect('autodoc-process-docstring', _point_reexported_instances_to_their_docs)
    app.connect('autodoc-process-docstring', _keep_first_lines_whole, priority=400)         # before napoleon (500)
    app.connect('html-page-context', _point_icons_to_the_source)
    app.connect('build-finished', _copy_web_labs)
    app.connect('build-finished', _copy_ga_pages)
