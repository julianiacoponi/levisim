"""
Fails if a page of the built site has no favicon, or links to an icon file that is not there

Usage (from the repo root, after the site is built):
    sphinx-build -b html docs docs/_build/html
    python docs/check_favicons.py docs/_build/html

The site is served under https://julianiacoponi.github.io/levisim/, where a browser's default request for
/favicon.ico finds nothing, so every page needs a ``<link rel="icon">`` whose ``href`` resolves from that
page: the Sphinx pages, the web labs copied into labs/, and any standalone page a build step writes. This
walks every ``.html`` file of the build and reports

- a page whose ``<head>`` has no ``<link rel="icon">``;
- an icon link (``icon``, ``shortcut icon`` or ``apple-touch-icon``) whose target file is missing, or whose
  ``href`` starts with ``/`` (which points at the root of the host, not at the project).

Files without a ``<head>`` are fragments that pages include, and are skipped. To fix a web lab page, add the
three links that the other lab pages have (docs/brand/README.md); any other page is given its links by
docs/_ext/favicons.py when the build finishes, so a failure there means that extension did not run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / '_ext'))

from favicons import site_problems  # noqa: E402


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    site = Path(argv[1])
    if not site.is_dir():
        print(f'{site} is not a directory: build the site first')
        return 2
    pages, problems = site_problems(site)
    if not pages:
        print(f'No HTML pages under {site}: build the site first')
        return 2
    for problem in problems:
        print(problem)
    if problems:
        print(f'\n{len(problems)} favicon problem(s) on {pages} pages. See the top of docs/check_favicons.py.')
        return 1
    print(f'All {pages} pages have a favicon link, and every icon file is in the site.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
