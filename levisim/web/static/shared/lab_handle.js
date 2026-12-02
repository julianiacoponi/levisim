// The one handle through which optional layers (the UX options under ../ux/) reach a lab: its
// parameters, its physics function, its plot workspace and its 3D scene.

/**
 * Publishes a lab's handle as window.__LEVISIM_LAB__ and, when the page address carries
 * ?ux=<name>[,<name>...], loads those UX options on top of the lab.
 *
 * @param {object} handle { key, state, workspace, sceneApp, recomputeAndRender,
 *                          syncSlidersFromState, compute }
 */
export function publishLab(handle) {
  window.__LEVISIM_LAB__ = handle;
  const wanted = new URLSearchParams(window.location.search).get('ux');
  if (wanted) {
    const names = wanted.split(',').map(s => s.trim()).filter(Boolean);
    handle.uxReady = import('../ux/loader.js')
      .then(m => m.attachUX(handle, names))
      .catch(err => console.error('levisim: could not load the UX options', err));
  }
  return handle;
}
