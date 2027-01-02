// A small document in which node runs a lab page's own scripts: the elements of its index.html with their ids,
// classes, attributes and form values, events that bubble, innerHTML, and the selectors that the pages use (tag, #id,
// .class, [attribute], [attribute="value"], descendants, lists). Nothing is laid out or drawn. A range input keeps its
// value inside min and max and on its steps, as a browser's does. Used by web_page_harness.py.

const VOID_TAGS = new Set(['br', 'hr', 'img', 'input', 'link', 'meta', 'source']);
const TOKEN = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([\w-]+)\s*>|<([\w-]+)((?:\s+[^\s=>/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+))?)*)\s*(\/?)>/gi;
const ATTRIBUTE = /([^\s=>/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
const camel = (name) => name.replace(/-(\w)/g, (_, c) => c.toUpperCase());
const kebab = (name) => name.replace(/[A-Z]/g, c => `-${c.toLowerCase()}`);
const noop = () => {};

/** One compound selector, such as input[type="range"] or .preset-btn[data-preset="a"], as a test of an element */
function compound(text) {
  const parts = text.match(/^[\w-]+|[#.][\w-]+|\[[^\]]+\]/g) || [];
  return (el) => parts.every(part => {
    if (part[0] === '#') return el.id === part.slice(1);
    if (part[0] === '.') return el.classList.contains(part.slice(1));
    if (part[0] === '[') {
      const [, name, value] = /^\[([\w-]+)(?:="?([^"\]]*)"?)?\]$/.exec(part);
      return value === undefined ? el.hasAttribute(name) : el.getAttribute(name) === value;
    }
    return el.tagName === part.toUpperCase();
  });
}

const selectors = new Map();   // each selector is parsed once

/** A selector (a list of descendant selectors) as a test of an element */
function selectorTest(selector) {
  if (!selectors.has(selector)) {
    const list = selector.split(',').map(one => one.trim().split(/\s+/).map(compound));
    selectors.set(selector, (el) => list.some(steps => {
      if (!steps[steps.length - 1](el)) return false;
      let above = el.parentElement;
      for (let i = steps.length - 2; i >= 0; i--) {
        while (above && !steps[i](above)) above = above.parentElement;
        if (!above) return false;
        above = above.parentElement;
      }
      return true;
    }));
  }
  return selectors.get(selector);
}

class PageText {
  constructor(text) { this.nodeType = 3; this.textContent = String(text); }
}

class PageElement {
  constructor(tag) {
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.parentElement = null;
    this.childNodes = [];
    this.attributes = {};
    this.listeners = {};
    this.style = { setProperty(name, value) { this[name] = value; }, removeProperty(name) { delete this[name]; }, getPropertyValue(name) { return this[name] || ''; } };
    this.dataset = new Proxy({}, {
      get: (_, key) => (typeof key === 'string' ? this.attributes[`data-${kebab(key)}`] : undefined),
      set: (_, key, value) => { this.attributes[`data-${kebab(key)}`] = String(value); return true; },
      deleteProperty: (_, key) => { delete this.attributes[`data-${kebab(key)}`]; return true; },
      has: (_, key) => `data-${kebab(key)}` in this.attributes,
    });
    const names = () => (this.attributes.class || '').split(/\s+/).filter(Boolean);
    const write = (list) => { this.attributes.class = list.join(' '); };
    this.classList = {
      contains: (name) => names().includes(name),
      add: (...more) => write([...new Set([...names(), ...more])]),
      remove: (...less) => write(names().filter(name => !less.includes(name))),
      toggle: (name, on = !names().includes(name)) => { if (on) this.classList.add(name); else this.classList.remove(name); return on; },
    };
    Object.assign(this, { clientWidth: 1440, clientHeight: 900, offsetWidth: 300, offsetHeight: 150, scrollTop: 0 });
    if (tag === 'canvas') Object.assign(this, { width: 300, height: 150 });
  }

  // ---- attributes
  getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
  hasAttribute(name) { return name in this.attributes; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  get id() { return this.attributes.id || ''; }
  set id(value) { this.attributes.id = String(value); }
  get className() { return this.attributes.class || ''; }
  set className(value) { this.attributes.class = String(value); }

  // ---- form controls
  get value() {
    if (this.tagName === 'SELECT') {
      const options = this.querySelectorAll('option');
      return this.chosen ?? (options.find(o => o.hasAttribute('selected')) || options[0] || { value: '' }).value;
    }
    return this.typed ?? this.attributes.value ?? '';
  }
  set value(value) {
    if (this.tagName === 'SELECT') { this.chosen = String(value); return; }
    this.typed = this.type === 'range' ? this.onScale(Number(value)) : String(value);
  }
  /** The value a range input takes when it is given `value`: inside its range, on its steps */
  onScale(value) {
    const min = Number(this.min || 0), max = Number(this.max || 100), step = Number(this.step || 1);
    const steps = Math.min(Math.round((value - min) / step), Math.floor((max - min) / step + 1e-9));
    return String(Number((min + Math.max(0, steps) * step).toPrecision(12)));
  }
  get selectedIndex() { return this.options.findIndex(option => option.value === this.value); }
  get selectedOptions() { return this.options.filter(option => option.value === this.value); }
  get checked() { return this.ticked ?? this.hasAttribute('checked'); }
  set checked(value) { this.ticked = Boolean(value); }

  // ---- the tree
  get children() { return this.childNodes.filter(node => node instanceof PageElement); }
  get firstChild() { return this.childNodes[0] || null; }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get parentNode() { return this.parentElement; }
  get nextElementSibling() { const all = this.parentElement ? this.parentElement.children : []; return all[all.indexOf(this) + 1] || null; }
  get isConnected() { return this.closest('html') !== null; }
  get options() { return this.querySelectorAll('option'); }
  insertBefore(given, before) {
    const node = typeof given === 'object' ? given : new PageText(given);
    if (node instanceof PageElement) { node.remove(); node.parentElement = this; }
    const at = before ? this.childNodes.indexOf(before) : this.childNodes.length;
    this.childNodes.splice(at < 0 ? this.childNodes.length : at, 0, node);
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  append(...nodes) { nodes.forEach(node => this.insertBefore(node, null)); }
  prepend(...nodes) { const first = this.firstChild; nodes.forEach(node => this.insertBefore(node, first)); }
  before(...nodes) { nodes.forEach(node => this.parentElement.insertBefore(node, this)); }
  after(...nodes) { const next = this.parentElement.childNodes[this.parentElement.childNodes.indexOf(this) + 1]; nodes.forEach(node => this.parentElement.insertBefore(node, next)); }
  replaceWith(...nodes) { this.after(...nodes); this.remove(); }
  replaceChildren(...nodes) { this.textContent = ''; this.append(...nodes); }
  insertAdjacentElement(where, node) { ({ beforebegin: () => this.before(node), afterbegin: () => this.prepend(node), beforeend: () => this.append(node), afterend: () => this.after(node) })[where](); return node; }
  removeChild(node) { node.remove(); return node; }
  remove() {
    if (this.parentElement) this.parentElement.childNodes.splice(this.parentElement.childNodes.indexOf(this), 1);
    this.parentElement = null;
  }
  contains(node) { for (let at = node; at; at = at.parentElement) if (at === this) return true; return false; }
  get textContent() { return this.childNodes.map(node => node.textContent).join(''); }
  set textContent(text) { this.children.forEach(child => { child.parentElement = null; }); this.childNodes = text === '' ? [] : [new PageText(text)]; }
  get innerText() { return this.textContent; }
  set innerText(text) { this.textContent = text; }
  get innerHTML() { return this.markup ?? this.textContent; }
  set innerHTML(html) { this.textContent = ''; parseInto(this, String(html)); }

  // ---- selectors
  matches(selector) { return selectorTest(selector)(this); }
  closest(selector) { for (let at = this; at; at = at.parentElement) if (at.matches(selector)) return at; return null; }
  querySelectorAll(selector) {
    const test = selectorTest(selector), found = [];
    const walk = (el) => {
      for (const child of el.childNodes) {
        if (!(child instanceof PageElement)) continue;
        if (test(child)) found.push(child);
        walk(child);
      }
    };
    walk(this);
    return found;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }

  // ---- events
  addEventListener(type, listener) { (this.listeners[type] ||= []).push(listener); }
  removeEventListener(type, listener) { this.listeners[type] = (this.listeners[type] || []).filter(one => one !== listener); }
  dispatchEvent(event) {
    Object.defineProperty(event, 'target', { value: this, configurable: true });
    let stopped = false;
    Object.defineProperty(event, 'stopPropagation', { value: () => { stopped = true; }, configurable: true });
    this.running = [];         // what the listeners return: a promise, where a handler is async
    for (let at = this; at && !stopped; at = event.bubbles ? at.parentElement : null) {
      for (const listener of [...(at.listeners[event.type] || [])]) this.running.push((listener.handleEvent || listener).call(at, event));
    }
    return true;
  }
  click() { if (!this.disabled) this.dispatchEvent(new Event('click', { bubbles: true })); }

  getBoundingClientRect() { return { left: 0, top: 0, width: 1440, height: 900, right: 1440, bottom: 900, x: 0, y: 0 }; }
}
// attributes that the scripts read and write as properties
for (const name of ['type', 'min', 'max', 'step', 'title', 'href', 'placeholder']) {
  Object.defineProperty(PageElement.prototype, name, { get() { return this.attributes[name] ?? ''; }, set(value) { this.attributes[name] = String(value); } });
}
for (const name of ['disabled', 'hidden']) {
  Object.defineProperty(PageElement.prototype, name, { get() { return name in this.attributes; }, set(value) { if (value) this.attributes[name] = ''; else delete this.attributes[name]; } });
}
for (const name of ['focus', 'blur', 'select', 'setPointerCapture', 'releasePointerCapture', 'scrollIntoView', 'scrollTo']) PageElement.prototype[name] = noop;

/** Adds the elements and texts of `html` to `root` */
function parseInto(root, html) {
  let at = root, from = 0;
  root.markup = html;
  const text = (upTo) => { const piece = html.slice(from, upTo); if (piece.trim()) at.childNodes.push(new PageText(piece)); };
  TOKEN.lastIndex = 0;
  for (let m = TOKEN.exec(html); m; m = TOKEN.exec(html)) {
    const [whole, closing, opening, attributes, selfClosing] = m;
    text(m.index);
    from = m.index + whole.length;
    if (closing) {
      for (let up = at; up !== root; up = up.parentElement) if (up.tagName === closing.toUpperCase()) { at = up.parentElement; break; }
    } else if (opening) {
      const el = new PageElement(opening.toLowerCase());
      for (const [, name, a, b, c] of attributes.matchAll(ATTRIBUTE)) el.attributes[name] = a ?? b ?? c ?? '';
      el.parentElement = at;
      at.childNodes.push(el);
      if (/^(script|style)$/i.test(opening)) {
        const end = html.indexOf(`</${opening}`, from);
        TOKEN.lastIndex = end;
        el.childNodes.push(new PageText(html.slice(from, end)));
        from = end;
        at = el;
      } else if (!selfClosing && !VOID_TAGS.has(opening.toLowerCase())) {
        at = el;
      }
    }
  }
  text(html.length);
}

/**
 * Puts the page `html` into globalThis.document, with what else a page script finds in a browser. Animation frames and
 * intervals run only when the test asks for them: page.frames(n) and page.ticks(n). `canvas` gives a canvas its
 * getContext().
 */
export function installPage(html, { canvas }) {
  const root = new PageElement('html');
  parseInto(root, html.replace(/^[\s\S]*?<html[^>]*>/i, '').replace(/<\/html>\s*$/i, ''));
  const create = (tag) => {
    const el = new PageElement(tag.toLowerCase());
    return tag.toLowerCase() === 'canvas' ? canvas(el) : el;
  };
  root.querySelectorAll('canvas').forEach(canvas);
  const document = {
    documentElement: root, head: root.querySelector('head'), get body() { return root.querySelector('body'); }, activeElement: null, fullscreenElement: null, hidden: false,
    createElement: create, createElementNS: (_, tag) => create(tag), createTextNode: (text) => new PageText(text),
    createDocumentFragment: () => new PageElement('fragment'),
    createTreeWalker: () => ({ nextNode: () => null }),      // used to set _{...} as subscripts: left as text here
    getElementById: (id) => root.querySelectorAll('[id]').find(el => el.id === id) || null,
    querySelector: (selector) => root.querySelector(selector), querySelectorAll: (selector) => root.querySelectorAll(selector),
    addEventListener: (...args) => root.addEventListener(...args), removeEventListener: (...args) => root.removeEventListener(...args),
    dispatchEvent: (event) => root.dispatchEvent(event),
  };
  const stored = new Map(), listening = {};
  let queue = [], timers = new Map(), clock = 0, next = 1;
  Object.assign(globalThis, {
    document,
    localStorage: { getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => { stored.set(key, String(value)); }, removeItem: (key) => { stored.delete(key); } },
    matchMedia: () => ({ matches: false, addEventListener: noop, addListener: noop }),
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    ResizeObserver: class { observe() {} unobserve() {} disconnect() {} },
    MutationObserver: class { observe() {} disconnect() {} },
    HTMLElement: PageElement,
    fetch: async () => { throw new Error('the page has no server'); },
    requestAnimationFrame: (f) => { queue.push({ id: next, f }); return next++; },
    cancelAnimationFrame: (id) => { queue = queue.filter(one => one.id !== id); },
    setInterval: (f) => { timers.set(next, f); return next++; },
    clearInterval: (id) => { timers.delete(id); },
    addEventListener: (type, listener) => { (listening[type] ||= []).push(listener); },
    removeEventListener: (type, listener) => { listening[type] = (listening[type] || []).filter(one => one !== listener); },
    dispatchEvent: (event) => { (listening[event.type] || []).forEach(listener => listener(event)); return true; },
  });

  const byId = (id) => {
    const el = document.getElementById(id);
    if (!el) throw new Error(`the page has no #${id}`);
    return el;
  };
  const fire = (el, type) => { el.dispatchEvent(new Event(type, { bubbles: true })); return Promise.all(el.running); };
  return {
    byId,
    text: (id) => byId(id).textContent,
    /** Moves a slider, ticks a box or chooses an option, as a visitor does */
    set(id, value) {
      const el = byId(id);
      if (el.type === 'checkbox') el.checked = value; else el.value = value;
      fire(el, 'input');
      fire(el, 'change');
    },
    /** Clicks a button and waits for what it started */
    click: (id) => fire(byId(id), 'click'),
    preset(key) {
      const button = document.querySelector(`.preset-btn[data-preset="${key}"]`);
      if (!button) throw new Error(`the page has no preset ${key}`);
      return fire(button, 'click');
    },
    /** Runs `n` animation frames, 1/60 s apart (all that are asked for, one round at a time) */
    frames(n = 1) { for (let i = 0; i < n; i++) { clock += 1000 / 60; const now = queue; queue = []; now.forEach(({ f }) => f(clock)); } },
    /** Runs every interval `n` times */
    ticks(n = 1) { for (let i = 0; i < n; i++) [...timers.values()].forEach(f => f()); },
  };
}
