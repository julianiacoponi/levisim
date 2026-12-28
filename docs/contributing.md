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
  and how it was verified. Note LLM-assisted changes in the commit/PR description and
  `DISCLAIMER.md` ([Provenance](provenance.md)).
- **Brand assets:** never hand-edit SVGs/favicons under `docs/_static/brand/` or
  `levisim/web/static/`; regenerate via `python docs/brand/make_brand_assets.py` (check with
  `--check`; see `docs/brand/README.md`).
- **Release checklist:**
  1. On the day of the release, set `version` in `pyproject.toml`, `levisim/web/pyproject.toml` (the
     labs behind `levisim[labs]`: its `version` and its `levisim==` pin), `levisim/__init__.py` and
     `CITATION.cff` (its top level and `preferred-citation`, both with `date-released`), and put a
     `## [X.Y.Z] - YYYY-MM-DD` heading below `## [Unreleased]` in `CHANGELOG.md`. `docs/conf.py` reads
     the package's version. Reinstall, because the test reads the installed version, and check:

     ```sh
     pip install -e ".[dev]"
     python -m pytest tests/test_packaging.py
     ```
  2. Merge to `main`. To rehearse, run the workflow by hand (*Actions → release → Run workflow*): it
     uploads to TestPyPI, and leaves alone what TestPyPI already has of this version.
  3. Publish a GitHub Release with the new tag `vX.Y.Z` on `main`. `.github/workflows/release.yml`
     builds and validates (`twine check --strict`) the sdist and wheel, installs each into a clean
     environment and runs the fast test suite against it. Then it uploads to PyPI via Trusted
     Publishing, first `levisim` and then `levisim-labs`, and waits for an approval before each. Give
     the second right after the first: until `levisim-labs` is there, `pip install "levisim[labs]"`
     falls back to an older levisim.
  4. The first upload of a package needs a publisher on PyPI (the comment at the top of `release.yml`
     has the values). If an upload fails, correct the cause and use *Re-run failed jobs* in the same
     run. PyPI never takes a version twice: a release that is broken is yanked (both packages) and
     replaced by the next patch version. If the code has to change before anything is uploaded, delete
     the GitHub Release and also its tag (`git push origin --delete vX.Y.Z`), and publish again.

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
- Set `LEVISIM_DOCS_OFFLINE=1` to skip intersphinx fetches, and `LEVISIM_DOCS_SKIP_INTERACTIVE=1`
  for fast local builds without regenerating Plotly showcase figures.
- All three check scripts run in `.github/workflows/docs.yml` on every PR and deploy `docs/_build/html`
  (including the 6 web labs under `labs/`) to <https://julianiacoponi.github.io/levisim/> on push
  to `main`.
- Common MyST/rST pitfalls caught by the checks: leave a blank line before `$$` display blocks,
  write `\lvert x \rvert` instead of `|` inside table math cells, and wrap inline `*` or trailing
  `_` in double backticks inside docstrings.
