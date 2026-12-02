/**
 * Axis ranges and ticks for the levisim web-lab monitor plots.
 *
 * Every panel is ranged from its own data, so that no curve leaves the frame: the limits a lab
 * passes (yMin, yMax, xMin, xMax) are only a minimum window, which the data always widen.
 * Pure functions with no DOM or Three.js dependency (tested under Node in tests/test_web_general.py).
 */

/** Most plots one screen (one tab) can show. */
export const MAX_PANELS_PER_SCREEN = 4;

const LOG_FLOOR = 1e-300;

function isNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

/** Smallest and largest finite entries of an array (optionally only the positive ones). */
export function finiteExtent(values, { positiveOnly = false } = {}) {
  let lo = Infinity;
  let hi = -Infinity;
  if (!values) return null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!isNum(v)) continue;
    if (positiveOnly && !(v > 0)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return lo <= hi ? [lo, hi] : null;
}

/**
 * Extent of scattered points that ignores the lowest `lowFraction` of them: a periodogram has
 * occasional near-zero bins that would otherwise stretch a logarithmic axis by many decades.
 * The largest point is always kept.
 */
export function robustExtent(values, { positiveOnly = false, lowFraction = 0.01 } = {}) {
  const kept = [];
  if (!values) return null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!isNum(v)) continue;
    if (positiveOnly && !(v > 0)) continue;
    kept.push(v);
  }
  if (!kept.length) return null;
  kept.sort((a, b) => a - b);
  const iLow = Math.min(kept.length - 1, Math.floor(lowFraction * kept.length));
  return [kept[iLow], kept[kept.length - 1]];
}

function niceStep(rawStep) {
  if (!(rawStep > 0) || !Number.isFinite(rawStep)) return 1;
  const exponent = Math.floor(Math.log10(rawStep));
  const fraction = rawStep / Math.pow(10, exponent);
  let nice;
  if (fraction <= 1.0000001) nice = 1;
  else if (fraction <= 2.0000001) nice = 2;
  else if (fraction <= 2.5000001) nice = 2.5;
  else if (fraction <= 5.0000001) nice = 5;
  else nice = 10;
  return nice * Math.pow(10, exponent);
}

/**
 * Ticks at round values (1, 2, 2.5, 5 × 10^n) inside [min, max].
 * With `expand` the limits are moved outward to the nearest tick, so the frame ends on a tick.
 */
export function linearTicks(min, max, { target = 5, expand = false } = {}) {
  let lo = min;
  let hi = max;
  if (!isNum(lo) || !isNum(hi)) { lo = 0; hi = 1; }
  if (hi < lo) [lo, hi] = [hi, lo];
  if (hi === lo) {
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.5 : 1;
    lo -= pad;
    hi += pad;
  }
  const step = niceStep((hi - lo) / Math.max(1, target));
  const eps = step * 1e-9;
  if (expand) {
    lo = Math.floor((lo + eps) / step) * step;
    hi = Math.ceil((hi - eps) / step) * step;
  }
  const ticks = [];
  const first = Math.ceil((lo - eps) / step);
  const last = Math.floor((hi + eps) / step);
  for (let k = first; k <= last; k++) {
    const v = k * step;
    ticks.push(Math.abs(v) < eps ? 0 : v);
  }
  return { min: lo, max: hi, step, ticks };
}

/**
 * Whole-decade limits and ticks for a logarithmic axis. `lo` and `hi` are log10 values;
 * the returned limits and ticks are log10 values too.
 */
export function logTicks(lo, hi, { maxTicks = 6 } = {}) {
  let a = Math.floor(lo + 1e-9);
  let b = Math.ceil(hi - 1e-9);
  if (b <= a) b = a + 1;
  const step = Math.max(1, Math.ceil((b - a) / Math.max(1, maxTicks)));
  const ticks = [];
  for (let k = Math.ceil(a / step) * step; k <= b; k += step) ticks.push(k);
  return { min: a, max: b, step, ticks };
}

/** Tick label with just enough decimals to tell neighbouring ticks apart. */
export function formatTick(value, step) {
  if (!isNum(value)) return '';
  if (value === 0) return '0';
  const mag = Math.abs(value);
  const ref = Math.max(mag, Math.abs(step || 0));
  if (ref >= 1e5 || ref < 1e-3) {
    const exponent = Math.floor(Math.log10(mag));
    const stepDigits = step > 0 ? Math.max(0, exponent - Math.floor(Math.log10(step) + 1e-9)) : 1;
    return value.toExponential(Math.min(3, stepDigits));
  }
  let decimals = 2;
  if (step > 0) {
    decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
    // a step such as 0.25 or 2.5 needs one more decimal than its leading digit
    const scaled = step * Math.pow(10, decimals);
    if (decimals < 6 && Math.abs(scaled - Math.round(scaled)) > 1e-6) decimals += 1;
  }
  return value.toFixed(decimals);
}

function widen(range, extent) {
  if (!extent) return;
  if (extent[0] < range[0]) range[0] = extent[0];
  if (extent[1] > range[1]) range[1] = extent[1];
}

/**
 * The plotted window and ticks of one monitor panel.
 *
 * x: the extent of the panel's own grid `xs` and of every series' `xs` (so points that sit off the
 *    common grid, such as an operating point on a stability diagram, stay inside the frame).
 * y: the extent of every visible series, joined with the limits the lab passed. Lines are taken in
 *    full; scattered `dots` use `robustExtent`. On a logarithmic axis only positive values count.
 *
 * Returns { xMin, xMax, xTicks, xStep, yMin, yMax, yTicks, yStep, logY } with yMin, yMax and yTicks
 * in log10 units when logY is true.
 */
export function resolvePanelAxes(panel) {
  const logY = Boolean(panel.logY);
  const series = (panel.series || []).filter(s => s && !s.hidden && s.ys && s.ys.length);

  // ---- x
  const xRange = [Infinity, -Infinity];
  widen(xRange, finiteExtent(panel.xs));
  for (const s of series) if (s.xs) widen(xRange, finiteExtent(s.xs));
  if (isNum(panel.xMin)) widen(xRange, [panel.xMin, panel.xMin]);
  if (isNum(panel.xMax)) widen(xRange, [panel.xMax, panel.xMax]);
  if (!(xRange[0] <= xRange[1])) { xRange[0] = 0; xRange[1] = 1; }
  if (xRange[0] === xRange[1]) {
    const pad = Math.abs(xRange[0]) > 0 ? Math.abs(xRange[0]) * 0.05 : 1;
    xRange[0] -= pad;
    xRange[1] += pad;
  }
  // markers that sit at or beyond an end of the common grid get a margin there, so that a dot is
  // never drawn half outside the frame
  const gridExtent = finiteExtent(panel.xs);
  const span0 = xRange[1] - xRange[0];
  let padLo = false;
  let padHi = false;
  for (const s of series) {
    if (!s.dots) continue;
    const ext = finiteExtent(s.xs || panel.xs);
    if (!ext) continue;
    if (!gridExtent || ext[0] <= gridExtent[0] + 0.02 * span0) padLo = true;
    if (!gridExtent || ext[1] >= gridExtent[1] - 0.02 * span0) padHi = true;
  }
  if (padLo) xRange[0] -= 0.04 * span0;
  if (padHi) xRange[1] += 0.04 * span0;
  const xt = linearTicks(xRange[0], xRange[1], { target: 6 });

  // ---- y
  const yRange = [Infinity, -Infinity];
  for (const s of series) {
    const opts = { positiveOnly: logY };
    const ext = s.dots ? robustExtent(s.ys, opts) : finiteExtent(s.ys, opts);
    if (!ext) continue;
    widen(yRange, logY ? [Math.log10(Math.max(ext[0], LOG_FLOOR)), Math.log10(Math.max(ext[1], LOG_FLOOR))] : ext);
  }
  if (isNum(panel.floorValue) && (!logY || panel.floorValue > 0)) {
    const f = logY ? Math.log10(panel.floorValue) : panel.floorValue;
    widen(yRange, [f, f]);
  }
  const hadData = yRange[0] <= yRange[1];
  if (isNum(panel.yMin)) widen(yRange, [panel.yMin, panel.yMin]);
  if (isNum(panel.yMax)) widen(yRange, [panel.yMax, panel.yMax]);
  if (!(yRange[0] <= yRange[1])) { yRange[0] = logY ? -1 : 0; yRange[1] = logY ? 1 : 1; }

  let yt;
  if (logY) {
    // a tenth of a decade of headroom, then whole decades
    yt = logTicks(yRange[0] - (hadData ? 0.1 : 0), yRange[1] + (hadData ? 0.1 : 0));
    // a peak that ends within a few per cent of the frame reads as touching it: add a decade
    if (hadData && yt.max - yRange[1] < 0.04 * (yt.max - yt.min)) {
      yt = logTicks(yt.min, yt.max + 1);
    }
  } else {
    const span = yRange[1] - yRange[0];
    const pad = span > 0 ? 0.06 * span : (Math.abs(yRange[0]) > 0 ? 0.1 * Math.abs(yRange[0]) : 1);
    let lo = yRange[0] - pad;
    let hi = yRange[1] + pad;
    // a non-negative quantity keeps its axis at zero rather than dipping below it
    if (yRange[0] >= 0 && lo < 0) lo = 0;
    if (yRange[1] <= 0 && hi > 0) hi = 0;
    if (panel.symmetricY) {
      const m = Math.max(Math.abs(lo), Math.abs(hi));
      lo = -m;
      hi = m;
    }
    yt = linearTicks(lo, hi, { target: 4 });
  }

  return {
    xMin: xt.min, xMax: xt.max, xTicks: xt.ticks, xStep: xt.step,
    yMin: yt.min, yMax: yt.max, yTicks: yt.ticks, yStep: yt.step,
    logY,
  };
}

/**
 * Fraction of a panel's plotted samples that fall outside the resolved window (0 when nothing is
 * cut off). Used by the tests and by the browser console helper `__LEVISIM_PLOT_AUDIT__`.
 */
export function clippedFraction(panel, axes = resolvePanelAxes(panel)) {
  let total = 0;
  let outside = 0;
  const tolX = 1e-9 * Math.max(1e-300, axes.xMax - axes.xMin);
  const tolY = 1e-9 * Math.max(1e-300, axes.yMax - axes.yMin);
  for (const s of panel.series || []) {
    if (!s || s.hidden || !s.ys) continue;
    const xs = s.xs || panel.xs || [];
    // the robust range of scattered points leaves out their lowest 1 % by design
    if (s.dots) continue;
    for (let i = 0; i < s.ys.length; i++) {
      const x = xs[i];
      let y = s.ys[i];
      if (!isNum(x) || !isNum(y)) continue;
      if (axes.logY) {
        if (!(y > 0)) continue;
        y = Math.log10(y);
      }
      total++;
      if (x < axes.xMin - tolX || x > axes.xMax + tolX || y < axes.yMin - tolY || y > axes.yMax + tolY) outside++;
    }
  }
  return total ? outside / total : 0;
}
