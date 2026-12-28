# The levisim logo and favicon

The logo is the word `levisim` inside a ket, with a terminal cursor: `|levisim█⟩`. The `v` is a
focusing optical tweezer (a red cone) with a silica sphere at its waist, and the dots of the two
`i`s are spheres too. The favicon is that `v` on its own.

Everything is drawn by [`make_brand_assets.py`](make_brand_assets.py) in this folder. Do not edit
the files by hand: change the script and run it again.

## The files

The canonical set is in [`docs/_static/brand/`](../_static/brand/):

| File | Used by |
|---|---|
| `levisim_logo_light.svg`, `levisim_logo_dark.svg` | the header of `README.md` (GitHub picks one by colour scheme), the landing page of the documentation, the portal page of the web labs |
| `levisim_logo_light.png` (1200 px wide) | `PYPI_README.md`: PyPI renders neither SVG nor relative paths, so the page loads this file from `raw.githubusercontent.com` |
| `levisim_logo_sidebar_light.svg`, `levisim_logo_sidebar_dark.svg` | the sidebar of the documentation (`light_logo` and `dark_logo` in `docs/conf.py`). Same word, cropped without margins, with a heavier ket (0.050 em instead of 0.034 em), because the sidebar shows it only about 200 px wide |
| `favicon.svg` | the favicon of every page of the site (`html_favicon`) |
| `favicon.ico` (16, 32 and 48 px) | fallback for browsers without SVG favicons; the 16 px image is drawn separately, with a wider cone and a larger sphere |
| `apple-touch-icon.png` (180 px, opaque) | the icon iOS uses for a bookmark on the home screen |

`levisim-web` serves the web labs from inside the installed package, which cannot read `docs/`. So
`levisim/web/static/` holds byte-identical copies of five of these files, written by the same run
of the script: `favicon.svg`, `favicon.ico` and `apple-touch-icon.png` at its top level (which is
also what makes `/favicon.ico` work on the local server), and the two full logos in `brand/`. They
ship in the wheel through the `levisim.web` package-data globs in `pyproject.toml`.

[`logo_geometry.json`](logo_geometry.json) records where everything in the logo is: the box of each
glyph, the polylines and stroke width of the ket, the cursor, the centres and radii of the spheres,
and the colours, in em units and in the pixels of a 1280 × 720 frame. The animated idents end on the
logo and are registered to these numbers. The logo SVGs use that pixel frame as their coordinate
system, so the numbers apply to them directly.

## Regenerating

```sh
pip install cairosvg pillow                       # only needed to regenerate
python docs/brand/make_brand_assets.py            # rewrites every file above, and the copies
python docs/brand/make_brand_assets.py --check    # exits 1 if a tracked file is out of date
python docs/brand/make_brand_assets.py --kit DIR  # every size, the alternatives, a design sheet, a zip
```

The SVGs need only matplotlib, which is already a dependency of `levisim`: the letters are the
outlines of the DejaVu Sans Mono Bold that matplotlib bundles. `cairosvg` (which needs the cairo
library) and `pillow` turn the SVGs into the PNG and ICO files; neither is a dependency of
`levisim`, of its tests or of the documentation build. The output is deterministic.

`--check` and `tests/test_brand.py` compare each tracked SVG with what the script draws (same markup,
coordinates to within 0.02) and each copy in `levisim/web/static/` with its canonical file, byte for
byte. They do not redraw the PNG and ICO files, whose bytes depend on the version of cairo.

The SVGs contain outlines and gradients only: no text, no font, no filter, no embedded image. In
the PNGs the faint beam below the `v` is composited in floating point by the script rather than by
cairosvg, because an 8-bit rasteriser rounds each of its seven layers and tints the faint end.

## Linking the favicon

The site is served under `https://julianiacoponi.github.io/levisim/`, so a browser's default request
for `/favicon.ico` at the root of the host finds nothing, and every page needs its own links:

- **Sphinx pages** get them from `html_favicon` and from `docs/_ext/favicons.py`.
- **Web lab pages** carry them in their `<head>`, relative to the page, so that they work both from
  `levisim-web` and under `labs/` on the site. A page in a lab's own folder needs:

  ```html
  <link rel="icon" href="../favicon.ico" sizes="16x16 32x32 48x48" />
  <link rel="icon" href="../favicon.svg" type="image/svg+xml" />
  <link rel="apple-touch-icon" href="../apple-touch-icon.png" />
  ```

  `tests/test_brand.py` fails if a page under `levisim/web/static/` has no such links, or if a file
  there is not covered by the package-data globs.
- **Any other standalone page** that a build step writes into the site is given the links by
  `docs/_ext/favicons.py` when the build finishes.

`docs/check_favicons.py` walks the built site and fails if a page has no icon link or if a link
points at a file that is not there; the docs workflow runs it after every build.

## Font and licence

The letters are DejaVu Sans Mono Bold, converted to outlines, so no font file is distributed or
needed. DejaVu is free to use, embed and modify under the
[DejaVu fonts licence](https://dejavu-fonts.github.io/License.html) (Bitstream Vera and Arev);
matplotlib ships the font and the licence text (`LICENSE_DEJAVU`). The logo and the favicon
themselves are part of `levisim` and are covered by its licence.

Colours: ink `#2a2d32` (`#eceef1` on dark grounds), laser red `#e8452c`, ket grey `#8a9098`
(`#7d838b` on dark), anodised aluminium `#3b3f45` / `#55595f`, dark ground `#1d2024`.


## The web labs and the geometric-algebra page

- `make_lab_logos.py` draws `|levilabs⟩` and the labs' favicon, and writes the landing page's logo into
  `levisim/web/static/index.html`: `|levisim⟩`, whose cursor flashes three times and rests for three
  beats, and which under the pointer deletes `sim` and types `labs`. The times are at the top of that
  part of the script.
- `make_levibots_logo.py` draws `|levibots⟩`.
- `make_ga_logo.py` draws `|g∧a⟩` for the geometric-algebra page: g and a in Newsreader italic
  (`fonts/`, SIL Open Font Licence), the wedge levisim's own v turned round, in orange; the light
  and dark favicons (the page links each for the browser's own mode); and the ident in which
  `|levisim⟩` becomes `|g∧a⟩` (animated SVGs, and GIFs via `record_ga_ident.js`).

## Lab robot stickers

`make_lab_stickers.mjs` draws each lab robot's round sticker (the same `drawBotBadge` the labs put
on the back of their monitors) to `docs/_static/brand/stickers/<lab>.png`, for the labs table of
the README:

```sh
npm install --no-save @napi-rs/canvas && node docs/brand/make_lab_stickers.mjs
```
