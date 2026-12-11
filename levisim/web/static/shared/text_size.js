// The text size of the labs: a factor on every font size of the page (the stylesheets write each one
// as calc(<px> * var(--ui-text))). The 3D view, the monitor and the widths of the panels do not
// change with it. The toolbar's "Aa" menu (lab_common.js) chooses it; the choice is remembered.
// The standard size is the old "Extra large" (1.35), with two smaller and two larger sizes; the
// choice is stored under a new key, so that everyone starts from the new standard.

// [key, name, factor]
export const TEXT_SIZES = [
  ['smaller', 'Smaller', 1.08],
  ['small', 'Small', 1.2],
  ['standard', 'Standard', 1.35],
  ['large', 'Large', 1.5],
  ['larger', 'Larger', 1.68],
];
export const DEFAULT_TEXT_SIZE = 'standard';
export const TEXT_SIZE_KEY = 'levisim_web_text_size_v2';

/** The visitor's text size (its key), or the default. */
export function storedTextSize() {
  let key = null;
  try { key = localStorage.getItem(TEXT_SIZE_KEY); } catch (_) { /* ignore */ }
  return TEXT_SIZES.some(([k]) => k === key) ? key : DEFAULT_TEXT_SIZE;
}

/** Sets the text size of the page (and remembers it when `store`). Returns its factor. */
export function applyTextSize(key, store = false) {
  const entry = TEXT_SIZES.find(([k]) => k === key) || TEXT_SIZES.find(([k]) => k === DEFAULT_TEXT_SIZE);
  if (typeof document !== 'undefined' && document.documentElement) {
    document.documentElement.style.setProperty('--ui-text', String(entry[2]));
    document.documentElement.dataset.textSize = entry[0];
  }
  if (store) { try { localStorage.setItem(TEXT_SIZE_KEY, entry[0]); } catch (_) { /* ignore */ } }
  // the toolbar may wrap differently: the panels below it and the 3D view follow on a resize
  if (typeof window !== 'undefined' && window.dispatchEvent) window.dispatchEvent(new Event('resize'));
  return entry[2];
}
