// Only the opt-in robot preview has a poster and an alternate render loop.
// The deferred script runs before app.js, while Three.js is loading.
if (new URLSearchParams(location.search).has('bots') && !document.body.hasAttribute('data-bots')) {
  document.body.dataset.bots = '';
  let light = false;
  try { light = localStorage.getItem('levisim_web_theme') === 'light'; } catch {}
  document.body.classList.toggle('theme-light', light);
  const poster = document.createElement('div');
  poster.id = 'bot-poster';
  const img = new Image();
  img.alt = '';
  img.fetchPriority = 'high';
  img.src = light ? './overview-light.jpg' : './overview-dark.jpg';
  poster.append(img);
  document.body.append(poster);
  for (const src of ['../shared/bot_preview.js','../ux/loader.js','../ux/robot.js']) {
    const link = document.createElement('link');
    link.rel = 'modulepreload';
    link.href = src;
    document.head.append(link);
  }
}
