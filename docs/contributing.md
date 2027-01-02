# Contributing

## Code style & logging

`levisim` follows readable, mild PEP 8 without automatic reformatting or strict line-length caps so
aligned matrices and grouped constants stay legible:

- **Unicode physics identifiers** are first-class (`Ω`, `Γ`, `κ`, `Δ`, `ω_range`): capital `Ω` for
  mechanical frequencies, lowercase `ω` for spectral frequency. Write conjugate susceptibilities as
  `χ*(-ω)`.
- **Self-describing physics objects:** expose an `info_str` property and an `.info` property that
  prints it.
- **Docstrings:** every public module, class, and function carries a one-line summary, equations
  and `[units]` notes (e.g. `[2π·Hz]`), formatted as valid reStructuredText for
  `sphinx.ext.napoleon`.
- **Logging:** log via `from levisim.core.logger import logger` (lazy formatting, no `print()` for
  diagnostics, keep `DEBUG`/`INFO` out of hot loops, log `ERROR` before raising). Conditions the
  user should act on are `warnings.warn(message, LevisimWarning, stacklevel=user_stacklevel())` (both
  from `levisim.core.warnings`; the second points the warning at the user's line), not
  `logger.warning`. See [Utilities: Logging](utilities.md#logging) for level definitions.

## Pre-commit and `ruff`

```sh
pip install pre-commit && pre-commit install
ruff check --select F821,F811,F541,F632,E711,E712,E714,E722 levisim tests
```

`ruff` enforces only bug-catching rules (`F821`, `F811`, `F541`, `F632`, `E711`, `E712`, `E714`,
`E722`) and deliberately leaves out `F401`/`F403`/`F405`/`F841` and whitespace rules. Pre-commit
also runs `nbstripout`, trailing-whitespace checks, and YAML checks.

## Commits, brand assets & releases

- **Commits:** lowercase imperative subjects (`fix ...`, `add ...`) explaining what changed, why,
  and how it was verified. Commits and pull requests carry no credit to an AI model. Keep
  `DISCLAIMER.md` ([Provenance](provenance.md)) up to date instead, which says what each model did.
- **Brand assets:** never hand-edit SVGs/favicons under `docs/_static/brand/` or
  `levisim/web/static/`; regenerate via `python docs/brand/make_brand_assets.py` (check with
  `--check`; see `docs/brand/README.md`).
- **Release checklist:**
  1. On the day of the release, set `version` in `pyproject.toml`, `levisim/__init__.py` and
     `CITATION.cff` (its top level and `preferred-citation`, both with `date-released`), and put a
     `## [X.Y.Z] - YYYY-MM-DD` heading below `## [Unreleased]` in `CHANGELOG.md`. `docs/conf.py` reads
     the package's version. Reinstall, because the test reads the installed version, and check:

     ```sh
     pip install -e ".[dev]"
     python -m pytest tests/test_packaging.py
     ```
  2. Merge to `main`. To rehearse, run the workflow by hand (*Actions → release → Run workflow*): it
     uploads to TestPyPI, and leaves alone what TestPyPI already has of this version. The site does not
     change.
  3. Publish a GitHub Release with the new tag `vX.Y.Z` on `main`. Tick *Set as a pre-release* for a
     version such as `1.1.0rc1`, which gets no docs on the site. `.github/workflows/release.yml` builds
     and validates (`twine check --strict`) the sdist and wheel, installs each into a clean environment
     and runs the fast test suite against it. It also builds and checks the docs, and tries them in the
     site. Then it waits for an approval and uploads to PyPI via Trusted Publishing.

     Publish the next release only when the run of `docs.yml` for this one is green (step 4), because two at
     once wait for each other's docs, and neither is uploaded. If that has happened, delete the later one (its
     tag can stay), use *Re-run failed jobs* for the other, and publish the later one again after it.
  4. After the upload, the workflow attaches the docs to the release (`docs-X.Y.Z.tar.gz`) and starts
     `docs.yml`, which publishes the site with the new version as the latest. Check that this run is green
     too (*Actions → docs*), because the run of the release does not show it: if it failed, repair `main`,
     or start `docs.yml` again. Before the upload `docs.yml` stops on `main`, because the release has no
     stored docs yet, and the site stays as it is.
  5. If the upload fails, use *Re-run failed jobs* in the same run. PyPI never takes a version twice: a
     release that is broken is yanked and replaced by the next patch version. If the code has to change
     before anything is uploaded, cancel the run if it still waits for the approval: given later, that would
     still upload the old code. Delete the GitHub Release and also its tag, on GitHub and in your clone
     (`git push origin --delete vX.Y.Z`, `git tag -d vX.Y.Z`), and publish again.

## Building these docs

```sh
pip install -r docs/requirements.txt
rm -rf docs/_build docs/_autosummary     # recommended for a clean rebuild
sphinx-build -b html -d docs/_build/doctrees docs docs/_build/html -w docs/_build/warnings.log
python docs/check_sphinx_warnings.py docs/_build/warnings.log
python docs/check_rendered_maths.py docs/_build/html
python docs/check_favicons.py docs/_build/html
```

- Always pass `-d docs/_build/doctrees` so `.doctrees/` pickles are kept out of `docs/_build/html/`.
- Links to Python and NumPy need the lists of link targets that their sites publish. A build that
  cannot reach a site uses the copy in `docs/_inventories/`, so its links stay and it still passes.
  `LEVISIM_DOCS_OFFLINE=1` uses only the copies. Refresh them when a page needs a link target that is
  newer than they are:

  ```sh
  curl -fsSL -o docs/_inventories/python.inv https://docs.python.org/3/objects.inv
  curl -fsSL -o docs/_inventories/numpy.inv https://numpy.org/doc/stable/objects.inv
  ```
- `LEVISIM_DOCS_SKIP_INTERACTIVE=1` is for fast local builds: it does not regenerate the Plotly
  showcase figures.
- `.github/actions/build-docs` runs these steps on every pull request, on `main` and before a release.
- Common MyST/rST pitfalls caught by the checks: leave a blank line before `$$` display blocks,
  write `\lvert x \rvert` instead of `|` inside table math cells, and wrap inline `*` or trailing
  `_` in double backticks inside docstrings.

## The docs of every version

`https://julianiacoponi.github.io/levisim/` has the docs of the latest release at its root, those of each
older one in a folder with its number (`1.0/` for the last 1.0.x), and those of `main` in `dev/`. A switch
in the sidebar leads from a page to the same page of another version. A page that is new on `main` is only
in `dev/` until the next release, and a link to it in the README leads nowhere until then.

The docs of a release are built once, and stored on its page on GitHub as `docs-X.Y.Z.tar.gz`.
`docs/assemble_site.py` puts the docs of all versions into one site, and says at its top what it changes in
their pages. `docs.yml` does this on every push to `main` and publishes the site. If a release has no stored
docs, if a link from one page to another is broken, or if the site has more than 950 MB (GitHub allows
1 GB), it stops with a message, and the site stays as it is.

To see the site with your changes in `dev/`, build the docs as above. Then, with
[`gh`](https://cli.github.com), the GitHub command line, logged in:

```sh
git fetch --tags
rm -rf docs/_build/site
python docs/assemble_site.py docs/_build/site --stored dev=docs/_build/html
python -m http.server --directory docs/_build/site
```

`--stored` downloads the docs of the releases. Without `gh`, give a folder for each release instead, such
as `1.0.0=FOLDER`.

### Correct the docs of a release

The next patch release brings its own docs. One of 1.0 is made on a branch of its own, because `main` has more
than the correction. Start it from `docs-1.0.0` if the docs of 1.0.0 were corrected (below), else from the tag
`v1.0.0`. The workflows there do not store docs, so first bring what a release needs from `main`:

```sh
git checkout main -- .github/actions .github/workflows/release.yml docs/assemble_site.py docs/version_picker.js
```

Then follow the release checklist, but put the new tag on this branch, and bring only the correction and its
entry in the changelog to `main`.

To correct the docs without a release, build them again from the tag, here for 1.0.0:

```sh
git fetch --tags
git worktree add -b docs-1.0.0 ../levisim-1.0.0 v1.0.0
cd ../levisim-1.0.0
```

Correct the pages there, and on `main` too if they have the same mistake. Commit the correction and push the
branch (`git push -u origin docs-1.0.0`). The next correction has to start from this branch and not from the
tag: for that one, replace the second line above with
`git worktree add -B docs-1.0.0 ../levisim-1.0.0 origin/docs-1.0.0`.

Run the commands of [Building these docs](#building-these-docs) in the new folder, and in a new virtual
environment outside it and without `levisim`, because `docs/conf.py` takes the version from the installed
package. The tag `v1.0.0` has no copies of the lists of link targets: build it with a connection and without
`LEVISIM_DOCS_OFFLINE`, which leaves the links to Python and NumPy out there. Then look at the result in the
site:

```sh
cd -
rm -rf docs/_build/site
python docs/assemble_site.py docs/_build/site --stored 1.0.0=../levisim-1.0.0/docs/_build/html
python -m http.server --directory docs/_build/site
```

Then replace the stored docs, and publish the site with them:

```sh
tar -czf docs/_build/docs-1.0.0.tar.gz -C ../levisim-1.0.0/docs/_build/html .
gh release upload v1.0.0 docs/_build/docs-1.0.0.tar.gz --clobber
gh workflow run docs.yml --ref main
git worktree remove ../levisim-1.0.0
```
