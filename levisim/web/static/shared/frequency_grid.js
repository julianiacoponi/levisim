/**
 * Frequency grids for analytic spectra of the levisim web labs.
 *
 * A uniform grid misses a resonance that is narrower than its spacing: the line is then drawn at
 * whatever height the nearest grid point happens to have, and looks cut off. `resonanceGrid` adds
 * points packed around each resonance, out to ±256 line widths and on to the uniform spacing, so that
 * every line is drawn to its full height, and with its own area, whatever the pressure. The Python
 * server builds the same grid (`levisim.web.server._resonance_grid`), which the cross-checks in
 * tests/test_web_*.py rely on.
 */

export const REFINE_OFFSETS = [0, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];

/** REFINE_OFFSETS, continued as 384, 512, 768, 1024, … until k·width reaches the uniform `spacing` */
function refineOffsets(width, spacing) {
  const offsets = [...REFINE_OFFSETS];
  for (let k = 256; k * width < spacing; k *= 2) offsets.push(1.5 * k, 2 * k);
  return offsets;
}

/**
 * Uniform grid of `numPoints` (at least 64) on [fMin, fMax], plus the points f0 ± k·width for every
 * [f0, width] in `resonances` and k in `refineOffsets` that fall strictly inside the window; sorted.
 * Frequencies and widths share one unit.
 */
export function resonanceGrid(fMin, fMax, numPoints, resonances) {
  const N = Math.max(64, Math.round(numPoints));
  const grid = [];
  for (let i = 0; i < N; i++) grid.push(fMin + ((fMax - fMin) * i) / (N - 1));
  for (const [f0, width] of resonances) {
    if (!(f0 > 0) || !(width > 0)) continue;
    for (const k of refineOffsets(width, (fMax - fMin) / (N - 1))) {
      for (const sign of (k === 0 ? [1] : [-1, 1])) {
        const f = f0 + sign * k * width;
        if (f > fMin && f < fMax) grid.push(f);
      }
    }
  }
  grid.sort((p, q) => p - q);
  return grid;
}
