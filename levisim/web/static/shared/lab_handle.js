// The one handle through which the lab's tool panels (the UX options under ../ux/) reach a lab: its
// parameters, its physics function, its plot workspace and its 3D scene.

/**
 * Publishes a lab's handle as window.__LEVISIM_LAB__ and loads the tool panels on the left of the
 * lab. Every panel is part of every lab; ?ux=<name>[,<name>...] in the page address chooses which
 * are shown at first (?ux=none shows none), and without it the visitor's last choice is restored.
 *
 * @param {object} handle { key, state, workspace, sceneApp, recomputeAndRender,
 *                          syncSlidersFromState, compute }
 */
export function publishLab(handle) {
  window.__LEVISIM_LAB__ = handle;
  const wanted = new URLSearchParams(window.location.search).get('ux');
  const names = wanted === null ? null : wanted.split(',').map(s => s.trim()).filter(Boolean);
  handle.botPreview = !!document.body?.hasAttribute?.('data-bots');
  handle.uxReady = import('../ux/loader.js')
    .then(m => m.attachUX(handle, names))
    .catch(err => console.error('levisim: could not load the tool panels', err));
  if (handle.botPreview) {
    import('./bot_preview.js').then(m => m.preview(handle)).catch(err => {
      console.error('Unable to start robot preview', err);
      document.getElementById('bot-poster')?.remove();
      handle.botPreview = false;
      handle.ux?.robot?.frame();
      handle.sceneApp._animate();
    });
  }
  return handle;
}
