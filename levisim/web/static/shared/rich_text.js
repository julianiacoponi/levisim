// Subscripts in the labs' text: "E_N", "θ_hom", "G_+" or "T_{eff,x}" are shown with a real
// subscript (N, hom, +, eff,x set smaller and lower), on a canvas (enableRichText) and in the page
// (richHTML / setRich). Words joined by underscores, such as num_traps, are left as they are.

// a subscript: _{...}, a single + or minus sign, or a run of letters and digits
const SUB = /([^\s_])_(\{[^}]*\}|[+\u2212\-]|[A-Za-z0-9]+)/g;

/** Splits `text` into [{ text, sub }] parts; one plain part when there is no subscript. */
export function splitSubscripts(text) {
  const s = String(text);
  const parts = [];
  let last = 0;
  SUB.lastIndex = 0;
  let m;
  while ((m = SUB.exec(s)) !== null) {
    const start = m.index + m[1].length;     // index of the underscore
    let sub = m[2];
    // snake_case words (num_traps, levisim_web) are not subscripts
    const before = s.slice(0, start).match(/[A-Za-z]+$/);
    if (before && before[0].length >= 3 && /^[a-z]{3,}$/.test(sub)) continue;
    if (sub.startsWith('{')) sub = sub.slice(1, -1);
    if (start > last) parts.push({ text: s.slice(last, start), sub: false });
    parts.push({ text: sub, sub: true });
    last = m.index + m[0].length;
    SUB.lastIndex = last;
  }
  if (last < s.length || !parts.length) parts.push({ text: s.slice(last), sub: false });
  return parts;
}

export function hasSubscript(text) {
  return splitSubscripts(text).some(p => p.sub);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/** HTML of `text` with its subscripts in <sub>. */
export function richHTML(text) {
  return splitSubscripts(text).map(p => (p.sub ? `<sub>${escapeHtml(p.text)}</sub>` : escapeHtml(p.text))).join('');
}

/** Sets an element's text, with real subscripts (plain textContent when there are none). */
export function setRich(el, text) {
  if (!el) return;
  if (hasSubscript(text)) el.innerHTML = richHTML(text);
  else if (el.textContent !== String(text)) el.textContent = String(text);
}

/** The font string with its size scaled by `k` (for a subscript). */
function scaledFont(font, k) {
  return font.replace(/(\d*\.?\d+)px/, (_, n) => `${(parseFloat(n) * k).toFixed(2)}px`);
}

function fontSize(font) {
  const m = /(\d*\.?\d+)px/.exec(font);
  return m ? parseFloat(m[1]) : 12;
}

/**
 * Makes `ctx.fillText`, `ctx.strokeText` and `ctx.measureText` draw and measure subscripts, so
 * that every label drawn through this context gets them. Returns the context.
 */
export function enableRichText(ctx) {
  if (!ctx || ctx.__richText) return ctx;
  const fill = ctx.fillText.bind(ctx);
  const stroke = ctx.strokeText ? ctx.strokeText.bind(ctx) : null;
  const measure = ctx.measureText.bind(ctx);
  const K = 0.72;
  const widthOf = (parts) => {
    const font = ctx.font;
    let w = 0;
    for (const p of parts) {
      if (p.sub) { ctx.font = scaledFont(font, K); w += measure(p.text).width; ctx.font = font; } else w += measure(p.text).width;
    }
    return w;
  };
  const draw = (paint, text, x, y, maxWidth) => {
    const parts = splitSubscripts(text);
    if (parts.length === 1 && !parts[0].sub) return maxWidth === undefined ? paint(text, x, y) : paint(text, x, y, maxWidth);
    const font = ctx.font;
    const align = ctx.textAlign;
    const total = widthOf(parts);
    const squeeze = maxWidth !== undefined && total > maxWidth && maxWidth > 0 ? maxWidth / total : 1;
    const w = total * squeeze;
    let start = x;
    if (align === 'center') start = x - w / 2;
    else if (align === 'right' || (align === 'end' && ctx.direction !== 'rtl')) start = x - w;
    ctx.save();
    ctx.textAlign = 'left';
    ctx.translate(start, y);
    if (squeeze !== 1) ctx.scale(squeeze, 1);
    let cx = 0;
    const drop = fontSize(font) * 0.24;
    for (const p of parts) {
      if (p.sub) {
        ctx.font = scaledFont(font, K);
        paint(p.text, cx, drop);
        cx += measure(p.text).width;
        ctx.font = font;
      } else {
        paint(p.text, cx, 0);
        cx += measure(p.text).width;
      }
    }
    ctx.restore();
    return undefined;
  };
  ctx.fillText = (text, x, y, maxWidth) => draw(fill, text, x, y, maxWidth);
  if (stroke) ctx.strokeText = (text, x, y, maxWidth) => draw(stroke, text, x, y, maxWidth);
  ctx.measureText = (text) => {
    const parts = splitSubscripts(text);
    if (parts.length === 1 && !parts[0].sub) return measure(text);
    const base = measure(parts.map(p => p.text).join(''));
    const width = widthOf(parts);
    return new Proxy(base, { get: (t, k) => (k === 'width' ? width : t[k]) });
  };
  ctx.__richText = true;
  return ctx;
}

// Unicode subscripts, for text that cannot hold markup (the options of a <select>)
const UNI = { 0: '₀', 1: '₁', 2: '₂', 3: '₃', 4: '₄', 5: '₅', 6: '₆', 7: '₇', 8: '₈', 9: '₉', '+': '₊', '−': '₋', '-': '₋',
  a: 'ₐ', e: 'ₑ', h: 'ₕ', i: 'ᵢ', j: 'ⱼ', k: 'ₖ', l: 'ₗ', m: 'ₘ', n: 'ₙ', o: 'ₒ', p: 'ₚ', r: 'ᵣ', s: 'ₛ', t: 'ₜ', u: 'ᵤ', v: 'ᵥ', x: 'ₓ' };

/** `text` with Unicode subscripts where every character has one; other subscripts are left as typed. */
export function unicodeSubscripts(text) {
  return splitSubscripts(text).map(p => {
    if (!p.sub) return p.text;
    const chars = [...p.text];
    return chars.every(c => UNI[c]) ? chars.map(c => UNI[c]).join('') : `_${p.text}`;
  }).join('');
}

const SKIP = new Set(['SCRIPT', 'STYLE', 'TEXTAREA', 'INPUT', 'CODE', 'PRE', 'SUB', 'SUP']);

function convertTextNode(node) {
  const parent = node.parentNode;
  if (!parent || SKIP.has(parent.nodeName) || !node.nodeValue || node.nodeValue.indexOf('_') < 0) return;
  if (parent.nodeName === 'OPTION' || parent.nodeName === 'SELECT') {
    const u = unicodeSubscripts(node.nodeValue);
    if (u !== node.nodeValue) node.nodeValue = u;
    return;
  }
  const parts = splitSubscripts(node.nodeValue);
  if (!parts.some(p => p.sub)) return;
  const frag = document.createDocumentFragment();
  for (const p of parts) {
    if (p.sub) { const s = document.createElement('sub'); s.textContent = p.text; frag.appendChild(s); } else frag.appendChild(document.createTextNode(p.text));
  }
  parent.replaceChild(frag, node);
}

function convertTree(root) {
  if (root.nodeType === 3) { convertTextNode(root); return; }
  if (root.nodeType !== 1 || SKIP.has(root.nodeName)) return;
  const walker = document.createTreeWalker(root, 4 /* NodeFilter.SHOW_TEXT */);
  const nodes = [];
  while (walker.nextNode()) if (walker.currentNode.nodeValue.indexOf('_') >= 0) nodes.push(walker.currentNode);
  nodes.forEach(convertTextNode);
}

/**
 * Shows every "x_y" in the page's text with a real subscript, now and whenever the labs change
 * their text later (readouts, status, tooltips, the tool panels). Inputs and code are left alone.
 */
export function installSubscripts(root = document.body) {
  if (!root || root.__subscripts) return;
  root.__subscripts = true;
  convertTree(root);
  if (typeof MutationObserver === 'undefined') return;
  new MutationObserver((records) => {
    for (const r of records) {
      if (r.type === 'characterData') convertTextNode(r.target);
      else r.addedNodes.forEach(n => convertTree(n));
    }
  }).observe(root, { subtree: true, childList: true, characterData: true });
}
