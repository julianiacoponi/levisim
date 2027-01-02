/* The switch between the versions of the levisim docs: a button for the latest release and one for 1.0, a list of every
   version, and a note at the top of each page that is not from the latest release.

   assemble_site.py writes this script into every page, also into pages that were built before it existed. It stands in
   the sidebar, above the list of pages, so that the switch is there when the page first shows. The note is in the page
   already, and shows without JavaScript too. The web labs and the geometric algebra page load the script instead, and
   get their note from it. Its tag says all that it needs: which version and page this is, which versions there are (the
   docs in development, then the releases from new to old), and which of them have this page. */
(() => {
  // furo hides its button for light and dark with this class until the page is read to its end. The button then takes
  // room from the note beside it, which could need one more line and move the page
  document.documentElement.classList.remove('no-js');
  const script = document.querySelector('script[data-with-page]'), { version, page } = script.dataset;
  const versions = script.dataset.versions.split(' '), withPage = script.dataset.withPage.split(' ');
  const latest = versions.find(name => name !== 'dev'), first = versions[versions.length - 1];
  const root = new URL(script.dataset.root, location.href);
  // the script stands in the sidebar, where the switch goes. The web labs and the geometric algebra page have a layout
  // of their own and load it as a file: they get the note only
  const inSidebar = !script.hasAttribute('src');

  // a reader whose page the chosen version lacks comes to its front page with ?missing=<title of the page>. The note is
  // for this visit: the title leaves the address, which the reader may copy or take to another version
  const here = new URL(location.href), missing = here.searchParams.get('missing');
  if (missing) { here.searchParams.delete('missing'); history.replaceState(null, '', here.href); }

  /** The address of this page in another version, at the same place and with the same search, or else its front page */
  function addressIn(name) {
    const home = new URL(name === latest ? './' : `${name}/`, root);
    if (withPage.includes(name)) return new URL(page, home).href + location.search + location.hash;
    // the note shows no maths, so a title with \(x\) goes there with a plain x
    home.searchParams.set('missing', document.title.replace(/ - levisim$/, '').replace(/\\[()]/g, ''));
    return home.href;
  }

  function open(name) {
    if (name !== version) location.href = addressIn(name);
  }

  function make(tag, text, attributes = {}) {
    const element = document.createElement(tag);
    element.textContent = text;
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    return element;
  }

  document.head.append(make('style', `
    .lvv { margin: .4rem var(--sidebar-item-spacing-horizontal, 1rem) .8rem;
      font-size: var(--sidebar-item-font-size, .85rem) }
    .lvv-toggle { display: grid; grid-template-columns: 1fr 1fr; margin-bottom: .45rem; overflow: hidden;
      border: 1px solid var(--color-background-border); border-radius: .5rem }
    .lvv button { all: unset; box-sizing: border-box; padding: .36rem .3rem; text-align: center; cursor: pointer;
      color: var(--color-foreground-secondary) }
    .lvv button:hover { background: var(--color-background-hover) }
    .lvv button[aria-pressed=true] { font-weight: 600; background: var(--color-brand-primary);
      color: var(--color-background-primary) }
    .lvv button:focus-visible, .lvv select:focus-visible { outline: 2px solid var(--color-brand-primary);
      outline-offset: -2px }
    .lvv button[aria-pressed=true]:focus-visible { outline-color: var(--color-background-primary);
      outline-offset: -4px }
    .lvv label { display: flex; align-items: center; gap: .5rem; color: var(--color-foreground-secondary) }
    .lvv select { flex: 1; padding: .3rem .4rem; font: inherit; border: 1px solid var(--color-background-border);
      border-radius: .4rem; background: var(--color-background-primary); color: var(--color-foreground-primary) }
    /* in a low window, such as a phone on its side, the whole menu scrolls: the list of pages has no room there */
    @media (max-height: 28rem) {
      .sidebar-sticky { overflow-y: auto }
      .sidebar-scroll { flex: none; overflow: visible }
    }
    .lvv-note { display: flow-root; margin: .8rem 0 1.2rem; padding: .6rem .9rem; font-size: .9rem; line-height: 1.5;
      overflow-wrap: anywhere; border-left: 4px solid var(--color-brand-primary); border-radius: .25rem;
      background: var(--color-background-secondary) }
    .lvv-floating { position: fixed; z-index: 19; top: 66px; left: 50%; transform: translateX(-50%);
      box-sizing: border-box; width: max-content; max-width: calc(100vw - 16px); margin: 0; padding: 3px 40px 3px 14px;
      font: 13px/1.4 system-ui, sans-serif; border: 1px solid #5673a8; border-radius: 8px;
      background: #1b2740; color: #f2f5fb }
    /* a menu of the geometric algebra page covers it, but not a panel of a lab */
    .topbar ~ .lvv-floating { z-index: 30 }
    .lvv-floating a { color: #a9ccff }
    .lvv-floating button { all: unset; position: absolute; top: 0; right: 0; bottom: 0; width: 34px; text-align: center;
      font-size: 18px; cursor: pointer }
    .lvv-floating button:focus-visible { outline: 2px solid #a9ccff; outline-offset: -4px }
    @media (max-width: 1240px) { .lvv-floating { top: auto; bottom: 8px; padding-block: 7px } }`));

  if (inSidebar) {
    const box = make('div', '', { class: 'lvv' });
    if (latest !== first) {
      const buttons = make('div', '', { class: 'lvv-toggle', role: 'group', 'aria-label': 'Version of the docs' });
      for (const [name, text] of [[latest, `Latest (${latest})`], [first, first]]) {
        const button = make('button', text, { type: 'button', 'aria-pressed': name === version });
        button.addEventListener('click', () => open(name));
        buttons.append(button);
      }
      box.append(buttons);
    }
    const list = make('select', ''), line = make('label', 'Version');
    for (const name of versions) {
      const text = name === 'dev' ? 'in development' : name === latest ? `${name} (latest)` : name;
      list.append(make('option', text, { value: name }));
    }
    list.value = version;
    const choose = () => open(list.value);
    // the list goes back to this version as the page is left, because the back button shows the page as it was then
    addEventListener('pagehide', () => { list.value = version; });
    // each key changes a list that is closed, and whoever types 1.0 passes 1.1: after a key, Enter opens the version
    let byKey = false;
    for (const type of ['keydown', 'keypress']) {
      list.addEventListener(type, event => {
        byKey = true;
        setTimeout(() => { byKey = false; }, 50);
        if (event.key === 'Enter' && list.value !== version) { event.preventDefault(); choose(); }
      });
    }
    list.addEventListener('change', () => { if (!byKey) choose(); });
    list.addEventListener('blur', () => { list.value = version; });
    line.append(list);
    box.append(line);
    script.after(box);
  }

  /** Shows a line at the top of the page, or over a page that has a layout of its own, where it can be closed */
  function note(...parts) {
    // MathJax leaves it alone, because the title of a missing page comes from the address, and TeX can hold a script
    const box = make('p', '', { class: inSidebar ? 'lvv-note mathjax_ignore' : 'lvv-note lvv-floating' });
    box.append(...parts);
    if (inSidebar) {
      document.querySelector('.lvv-note, article').before(box);
      return;
    }
    const close = make('button', '×', { type: 'button', 'aria-label': 'Close this note' });
    close.addEventListener('click', () => box.remove());
    box.append(close);
    document.body.append(box);
  }

  /** The notes, as soon as the article is there and before it shows. That of a lab waits for the end of the page */
  function addNotes() {
    if (document.readyState === 'loading' && !(inSidebar && document.querySelector('article'))) {
      requestAnimationFrame(addNotes);
      return;
    }
    const thisVersion = version === 'dev' ? 'in development' : version;
    if (version !== latest) {
      const isInLatest = withPage.includes(latest), written = document.querySelector('.lvv-note a');
      const link = written || make('a', isInLatest ? `Go to ${latest}` : `the docs of ${latest}`);
      // to the same place, with the same search, also when the reader has gone to another heading
      const keepPlace = () => { link.href = addressIn(latest); };
      keepPlace();
      addEventListener('hashchange', keepPlace);
      if (!written) {
        note(`This page belongs to levisim ${thisVersion}. `, isInLatest ? '' : 'This page is not in ', link,
          ', the latest release.');
      }
    }
    if (missing) note(`"${missing}" is not in the docs of levisim ${thisVersion}. This is their front page.`);
  }
  addNotes();
})();
