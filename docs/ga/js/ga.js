// Shared helpers for the levisim geometric-algebra pages: decoding the fields exported by
// levisim.ga (numga), colour maps, canvas set-up and one animation loop for every scene.
(function () {
  'use strict';
  var GA = window.GA = { scenes: {}, order: [] };

  // --- data ---------------------------------------------------------------------------------------
  GA.decode = function (packed) {
    var bin = atob(packed.b), n = bin.length >> 1, out = new Float32Array(n), k = packed.s / 32767;
    for (var i = 0; i < n; i++) {
      var v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
      out[i] = (v > 32767 ? v - 65536 : v) * k;
    }
    return out;
  };

  GA.decode8 = function (packed) {
    var bin = atob(packed.b8), out = new Float32Array(bin.length), k = (packed.hi - packed.lo) / 255;
    for (var i = 0; i < bin.length; i++) out[i] = packed.lo + bin.charCodeAt(i) * k;
    return out;
  };

  // bilinear resampling of a [ny, nx] grid onto [H, W]; row 0 of the source is the bottom of the picture
  GA.upsample = function (src, nx, ny, W, H) {
    var out = new Float32Array(W * H);
    for (var j = 0; j < H; j++) {
      var v = (1 - j / (H - 1)) * (ny - 1), j0 = Math.min(ny - 2, Math.floor(v)), fv = v - j0;
      for (var i = 0; i < W; i++) {
        var u = i / (W - 1) * (nx - 1), i0 = Math.min(nx - 2, Math.floor(u)), fu = u - i0, a = j0 * nx + i0;
        out[j * W + i] = (src[a] * (1 - fu) + src[a + 1] * fu) * (1 - fv) + (src[a + nx] * (1 - fu) + src[a + nx + 1] * fu) * fv;
      }
    }
    return out;
  };

  // --- colour -------------------------------------------------------------------------------------
  // two themes: night (an optical table in the dark) and day (ink on paper). Warm is electric or
  // positive, cool is magnetic or negative, in both.
  var THEMES = {
    dark: {
      ground: [11, 15, 34], electric: [255, 178, 72], magnetic: [64, 208, 232], ink: [236, 238, 247], dim: [138, 146, 178],
      warm: [[84, 44, 40], [196, 104, 38], [255, 178, 72], [255, 240, 214]], cool: [[18, 54, 92], [26, 122, 168], [64, 208, 232], [222, 250, 255]],
      sequence: [[40, 32, 96], [118, 52, 132], [214, 92, 96], [255, 178, 72], [255, 244, 222]]
    },
    light: {
      ground: [247, 244, 237], electric: [192, 94, 0], magnetic: [0, 118, 146], ink: [24, 30, 62], dim: [96, 102, 132],
      warm: [[247, 216, 166], [232, 150, 52], [182, 86, 0], [92, 38, 0]], cool: [[178, 224, 236], [62, 170, 200], [0, 106, 136], [0, 46, 72]],
      sequence: [[226, 212, 238], [180, 124, 198], [198, 72, 112], [124, 32, 62], [44, 12, 42]]
    }
  };
  // a second palette for each theme: rose and green in place of amber and cyan, with its own ramps
  var SECOND = {
    dark: { electric: [255, 122, 184], magnetic: [126, 224, 129],
      warm: [[78, 30, 62], [182, 58, 122], [255, 122, 184], [255, 230, 242]], cool: [[20, 66, 42], [44, 146, 78], [126, 224, 129], [232, 255, 234]],
      sequence: [[26, 44, 96], [30, 112, 146], [58, 176, 134], [196, 224, 112], [255, 251, 214]] },
    light: { electric: [176, 18, 107], magnetic: [24, 122, 58],
      warm: [[246, 208, 228], [222, 112, 170], [168, 16, 100], [80, 0, 44]], cool: [[198, 232, 204], [94, 180, 114], [20, 116, 54], [0, 56, 22]],
      sequence: [[212, 232, 226], [122, 192, 180], [52, 132, 142], [42, 72, 122], [30, 20, 62]] }
  };
  GA.colours = {}; GA.theme = null; GA.palette = 'a'; GA.themeVersion = 0;
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  function ramp(stops, t) {
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    var i = Math.min(stops.length - 2, Math.floor(t));
    return mix(stops[i], stops[i + 1], t - i);
  }
  function lut(fn) {
    var table = new Uint32Array(512), little = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
    for (var i = 0; i < 512; i++) {
      var c = fn(i / 511), r = c[0] | 0, g = c[1] | 0, b = c[2] | 0;
      table[i] = little ? (255 << 24) | (b << 16) | (g << 8) | r : (r << 24) | (g << 16) | (b << 8) | 255;
    }
    return table;
  }
  GA.setTheme = function (name, palette) {
    GA.theme = THEMES[name] ? name : 'dark'; if (palette) GA.palette = palette === 'b' ? 'b' : 'a'; GA.themeVersion += 1;
    var T = {}, base = THEMES[GA.theme], other = GA.palette === 'b' ? SECOND[GA.theme] : {};
    Object.keys(base).forEach(function (key) { T[key] = other[key] || base[key]; });
    ['ground', 'electric', 'magnetic', 'ink', 'dim'].forEach(function (key) { GA.colours[key] = T[key]; });
    var warm = [T.ground].concat(T.warm), cool = [T.ground].concat(T.cool);
    // index 0..511: -1..+1, magnetic (cool) below zero and electric (warm) above
    GA.diverging = lut(function (t) { var s = 2 * t - 1; return s >= 0 ? ramp(warm, s) : ramp(cool, -s); });
    GA.sequential = lut(function (t) { return ramp([T.ground].concat(T.sequence), t); });
    flows.forEach(function (flow) { flow.clear(); });
    GA.order.forEach(function (n) { GA.scenes[n].dirty = true; if (GA.scenes[n].onTheme) GA.scenes[n].onTheme(); });
  };
  var flows = [];
  GA.css = function (c, a) { return 'rgba(' + (c[0] | 0) + ',' + (c[1] | 0) + ',' + (c[2] | 0) + ',' + (a === undefined ? 1 : a) + ')'; };

  // seeded random numbers, so that filmed frames are reproducible
  GA.random = function (seed) {
    var a = seed >>> 0;
    var uniform = function () {
      a = (a + 0x6D2B79F5) >>> 0; var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    uniform.normal = function () { return Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform()); };
    return uniform;
  };

  GA.order = GA.order || [];
  GA.setTheme(window.GA_FILM ? 'dark' : (document.documentElement.getAttribute('data-theme') || 'dark'), window.GA_FILM ? 'a' : document.documentElement.getAttribute('data-palette'));

  // --- canvas -------------------------------------------------------------------------------------
  // a field buffer [H, W] painted through a colour table and stretched over a rectangle of the canvas
  GA.Raster = function (W, H) {
    this.W = W; this.H = H;
    this.canvas = document.createElement('canvas'); this.canvas.width = W; this.canvas.height = H;
    this.ctx = this.canvas.getContext('2d');
    this.image = this.ctx.createImageData(W, H);
    this.pixels = new Uint32Array(this.image.data.buffer);
  };
  GA.Raster.prototype.paint = function (ctx, x, y, w, h) {
    this.ctx.putImageData(this.image, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.canvas, x, y, w, h);
  };

  GA.fit = function (canvas) {
    var filming = !!window.GA_FILM, ratio = filming ? (window.GA_FILM_SCALE || 2) : Math.min(2, window.devicePixelRatio || 1);
    var box = canvas.getBoundingClientRect(), w = Math.max(1, Math.round(box.width * ratio)), h = Math.max(1, Math.round(box.height * ratio));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    // a main picture squeezed beside its working-point map keeps its layout: lettering and strokes shrink with it
    var shrink = canvas.parentNode && canvas.parentNode.classList && canvas.parentNode.classList.contains('open') ? Math.min(1, box.width / 300) : 1; canvas._shrink = shrink;
    return { ctx: canvas.getContext('2d'), w: w, h: h, px: ratio * shrink };
  };

  // a soft dark band behind captions at the top of a canvas
  GA.scrim = function (ctx, w, height) {
    var g = ctx.createLinearGradient(0, 0, 0, height);
    g.addColorStop(0, GA.css(GA.colours.ground, 0.78)); g.addColorStop(0.65, GA.css(GA.colours.ground, 0.5)); g.addColorStop(1, GA.css(GA.colours.ground, 0));
    ctx.fillStyle = g; ctx.fillRect(0, 0, w, height);
  };

  GA.label = function (ctx, text, x, y, px, options) {
    options = options || {};
    ctx.font = (options.weight || 400) + ' ' + Math.round((options.size || 11.5) * px) + 'px "IBM Plex Sans", system-ui, sans-serif';
    ctx.textAlign = options.align || 'left'; ctx.textBaseline = options.baseline || 'alphabetic';
    ctx.fillStyle = options.colour || GA.css(GA.colours.ink, 0.86);
    // captions in the top band leave room for the play / pause symbol in the corner
    var room = (options.align || 'left') === 'left' && y < 60 * px ? ctx.canvas.width - x - 50 * px : undefined;
    if (room) ctx.fillText(text, x, y, room); else ctx.fillText(text, x, y);
  };

  // --- scenes and the loop ------------------------------------------------------------------------
  // a scene: { canvas, state, draw(t, dt) } with t in seconds; drawn only while on screen and playing
  GA.register = function (name, scene) {
    // with the system's reduced-motion setting the scenes start paused; Play still starts them
    scene.name = name; scene.visible = true; scene.playing = true; scene.clock = 0;
    GA.scenes[name] = scene; GA.order.push(name);
    // a scene keeps playing whether or not it is on screen; only the scene that is shown is drawn
    if ('ResizeObserver' in window) { var sizes = new ResizeObserver(function () { scene.dirty = true; }); [scene.canvas].concat(scene.also || []).forEach(function (target) { sizes.observe(target); }); }
    // the play / pause symbol in the top right corner of the canvas is a button
    scene.canvas.addEventListener('pointerdown', function (ev) {
      var box = scene.canvas.getBoundingClientRect(), k = scene.canvas._shrink || 1, dx = (ev.clientX - (box.right - ICON.inset * k)) / k, dy = (ev.clientY - (box.top + ICON.inset * k)) / k;
      if (dx * dx + dy * dy > ICON.reach * ICON.reach) return;
      ev.stopImmediatePropagation(); ev.preventDefault(); GA.toggle(scene);
    }, true);
  };
  var ICON = { inset: 26, radius: 15, reach: 26 };
  // put a scene back as it was when the page opened: its sliders and choices, its clock, and whatever it was simulating
  // (the Reset button of the page's dock calls this for the scene on show)
  GA.reset = function (scene) {
    var section = scene.canvas.closest ? scene.canvas.closest('section') : null, done = {};
    if (section) {
      Array.prototype.forEach.call(section.querySelectorAll('.sweep[aria-pressed="true"]'), function (b) { b.click(); });
      Array.prototype.forEach.call(section.querySelectorAll('.segmented'), function (root) { var first = root.querySelector('button[data-default]'); if (first && first.getAttribute('aria-pressed') !== 'true') first.click(); });
      Array.prototype.forEach.call(section.querySelectorAll('input[type=range][data-bind]'), function (input) { var name = input.dataset.bind; if (!done[name]) { done[name] = true; GA.setValue(name, input.defaultValue); } });
    }
    [scene.canvas].concat(scene.also || []).forEach(function (cv) { if (cv) cv._trails = {}; });
    if (scene.reset) scene.reset();
    scene.clock = 0; scene.dirty = true; GA.toggle(scene, true);
  };
  GA.toggle = function (scene, playing) {
    scene.playing = playing === undefined ? !scene.playing : playing; scene.dirty = true;
    if (scene.onPlayChange) scene.onPlayChange();
  };
  function drawPlayIcon(scene) {
    var c = scene.canvas, ctx = c.getContext('2d'), px = c.width / Math.max(1, c.getBoundingClientRect().width);
    var x = c.width - ICON.inset * px, y = ICON.inset * px, r = ICON.radius * px;
    ctx.save();
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ground, 0.72); ctx.fill();
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 1.4 * px; ctx.stroke();
    ctx.fillStyle = GA.css(GA.colours.ink, 0.96);
    if (scene.playing) { ctx.fillRect(x - 5.2 * px, y - 6 * px, 3.6 * px, 12 * px); ctx.fillRect(x + 1.6 * px, y - 6 * px, 3.6 * px, 12 * px); }
    else { ctx.beginPath(); ctx.moveTo(x - 4.2 * px, y - 7 * px); ctx.lineTo(x + 7 * px, y); ctx.lineTo(x - 4.2 * px, y + 7 * px); ctx.closePath(); ctx.fill(); }
    ctx.restore();
  }
  GA.redraw = function (name) { var s = GA.scenes[name]; if (s) s.dirty = true; };

  var last = null, sweeps = [];
  function tick(now) {
    var dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000); last = now;
    sweeps.forEach(function (sweep) { sweep.step(dt); });
    GA.order.forEach(function (name) {
      var s = GA.scenes[name];
      if (s.always) s.always();
      if (!s.canvas.offsetParent) return;      // its scene is not the one shown
      var moving = s.playing;
      if (moving) s.clock += dt;
      if (moving || s.dirty) { s.dirty = false; s.draw(s.clock, moving ? dt : 0); drawPlayIcon(s); }
    });
    requestAnimationFrame(tick);
  }
  GA.start = function () {
    // remember which choice of each group was on when the page opened, for GA.reset
    Array.prototype.forEach.call(document.querySelectorAll('.segmented button[aria-pressed="true"]'), function (b) { b.setAttribute('data-default', ''); });
    Array.prototype.forEach.call(document.querySelectorAll('input[type=range][data-bind]'), function (input) { input.defaultValue = input.value; });
    GA.order.forEach(function (name) { GA.scenes[name].dirty = true; });
    if (!window.GA_FILM) requestAnimationFrame(tick);
  };

  // filming: step one scene's own scripted tour to time t (seconds) at a fixed frame interval
  GA.film = function (name, t, dt) {
    var s = GA.scenes[name];
    if (s.tour) s.tour(t);
    s.clock = t; s.draw(t, dt);
  };

  // --- flow tracers: particles that follow a vector field sampled on a [H, W] buffer ------------------
  // field: { W, H, Sx, Sy (up is positive), scale } ; the trail fades on its own canvas
  GA.Flow = function (count, seed) { this.count = count; this.rng = GA.random(seed); this.points = null; this.trail = null; flows.push(this); };
  GA.Flow.prototype.clear = function () { if (this.tctx) this.tctx.clearRect(0, 0, this.trail.width, this.trail.height); this.points = null; };
  GA.Flow.prototype.draw = function (ctx, w, h, px, dt, field, options) {
    options = options || {};
    var W = field.W, H = field.H, rng = this.rng, i, spawn = options.spawn || function () { return [rng() * (W - 1), rng() * (H - 1)]; };
    if (!this.trail || this.trail.width !== w || this.trail.height !== h) {
      this.trail = document.createElement('canvas'); this.trail.width = w; this.trail.height = h; this.tctx = this.trail.getContext('2d'); this.points = null;
    }
    if (!this.points) { this.points = []; for (i = 0; i < this.count; i++) { var s0 = spawn(); this.points.push({ x: s0[0], y: s0[1], age: rng() * 240 }); } }
    var t = this.tctx, sx = w / (W - 1), sy = h / (H - 1), steps = dt > 0 ? Math.max(1, Math.round(dt * 60)) : 0, speed = (options.speed || 0.55) * W / 190;
    function at(a, x, y) {
      var i0 = Math.max(0, Math.min(W - 2, Math.floor(x))), j0 = Math.max(0, Math.min(H - 2, Math.floor(y))), fx = x - i0, fy = y - j0, k = j0 * W + i0;
      return (a[k] * (1 - fx) + a[k + 1] * fx) * (1 - fy) + (a[k + W] * (1 - fx) + a[k + W + 1] * fx) * fy;
    }
    for (var s = 0; s < steps; s++) {
      t.globalCompositeOperation = 'destination-out'; t.fillStyle = 'rgba(0,0,0,' + (options.fade || 0.045) + ')'; t.fillRect(0, 0, w, h);
      t.globalCompositeOperation = 'source-over'; t.lineWidth = 1.1 * px; t.lineCap = 'round';
      for (i = 0; i < this.points.length; i++) {
        var p = this.points[i], vx = at(field.Sx, p.x, p.y), vy = at(field.Sy, p.x, p.y), mag = Math.sqrt(vx * vx + vy * vy), rel = mag / field.scale;
        var step = speed * Math.pow(rel + 1e-9, 0.3), nx = p.x + vx / (mag + 1e-20) * step, ny = p.y - vy / (mag + 1e-20) * step;
        t.strokeStyle = GA.css(GA.colours.ink, 0.1 + 0.75 * Math.pow(Math.min(1, rel * 2), 0.4));
        t.beginPath(); t.moveTo(p.x * sx, p.y * sy); t.lineTo(nx * sx, ny * sy); t.stroke();
        p.x = nx; p.y = ny; p.age += 1;
        if (p.age > 260 || nx < 0 || nx > W - 1 || ny < 0 || ny > H - 1 || rel < 1e-5) { var q = spawn(); p.x = q[0]; p.y = q[1]; p.age = 0; }
      }
    }
    ctx.save(); ctx.globalAlpha = options.alpha === undefined ? 1 : options.alpha; ctx.drawImage(this.trail, 0, 0); ctx.restore();
  };

  // Gauss-Legendre nodes and weights on [-1, 1]
  GA.gaussLegendre = function (n) {
    var x = new Float64Array(n), w = new Float64Array(n);
    for (var i = 0; i < n; i++) {
      var z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), pp = 1;
      for (var it = 0; it < 60; it++) {
        var p1 = 1, p2 = 0;
        for (var j = 0; j < n; j++) { var p3 = p2; p2 = p1; p1 = ((2 * j + 1) * z * p2 - j * p3) / (j + 1); }
        pp = n * (z * p1 - p2) / (z * z - 1);
        var dz = p1 / pp; z -= dz; if (Math.abs(dz) < 1e-15) break;
      }
      x[i] = z; w[i] = 2 / ((1 - z * z) * pp * pp);
    }
    return { x: x, w: w };
  };
  // Bessel functions J_n(x) of integer order by their power series (accurate to 1e-11 for x < 12)
  GA.besselJ = function (n, x) {
    var half = x / 2, term = 1, k;
    for (k = 1; k <= n; k++) term *= half / k;
    var sum = term, h2 = half * half;
    for (k = 1; k < 60; k++) { term *= -h2 / (k * (k + n)); sum += term; if (Math.abs(term) < 1e-17 * Math.abs(sum) + 1e-300) break; }
    return sum;
  };

  // a small line chart with a scanning line; legends and titles stay in the page's HTML
  GA.chart = function (canvas, spec) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px;
    var left = 46 * px, right = w - 14 * px, top = 12 * px, bottom = h - 28 * px;
    function xOf(v) { return left + (v - spec.x[0]) / (spec.x[1] - spec.x[0]) * (right - left); }
    function yOf(v) { return bottom - (v - spec.y[0]) / (spec.y[1] - spec.y[0]) * (bottom - top); }
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1 * px;
    spec.yTicks.forEach(function (tick) {
      ctx.strokeStyle = GA.css(GA.colours.ink, tick[0] === 0 ? 0.3 : 0.1);
      ctx.beginPath(); ctx.moveTo(left, yOf(tick[0])); ctx.lineTo(right, yOf(tick[0])); ctx.stroke();
      GA.label(ctx, tick[1], left - 7 * px, yOf(tick[0]) + 4 * px, px, { align: 'right', size: 10.5, colour: GA.css(GA.colours.dim) });
    });
    spec.xTicks.forEach(function (tick) {
      var X = xOf(tick[0]), align = X - left < 20 * px ? 'left' : right - X < 20 * px ? 'right' : 'center';
      GA.label(ctx, tick[1], X, h - 9 * px, px, { align: align, size: 10.5, colour: GA.css(GA.colours.dim) });
    });
    spec.series.forEach(function (series) {
      var started = false; ctx.beginPath();
      if (window.GA_AUDIT) series.y.forEach(function (v, q) { if (v !== null && series.x[q] >= spec.x[0] && series.x[q] <= spec.x[1] && (v < spec.y[0] || v > spec.y[1])) { var k = canvas.id; window.GA_AUDIT[k] = Math.max(window.GA_AUDIT[k] || 0, v > spec.y[1] ? (v - spec.y[1]) / (spec.y[1] - spec.y[0]) : (spec.y[0] - v) / (spec.y[1] - spec.y[0])); } });
      for (var q = 0; q < series.x.length; q++) {
        var v = series.y[q];
        if (v === null || v < spec.y[0] || v > spec.y[1]) { started = false; continue; }
        if (started) ctx.lineTo(xOf(series.x[q]), yOf(v)); else { ctx.moveTo(xOf(series.x[q]), yOf(v)); started = true; }
      }
      ctx.strokeStyle = GA.css(series.colour); ctx.lineWidth = 1.9 * px; ctx.lineJoin = 'round'; ctx.stroke();
      (series.dots || []).forEach(function (dot) { ctx.beginPath(); ctx.arc(xOf(dot[0]), yOf(dot[1]), 3.4 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(series.colour); ctx.fill(); });
    });
    if (spec.yLabel) GA.label(ctx, spec.yLabel, left + 6 * px, top + 9 * px, px, { size: 10.5, colour: GA.css(GA.colours.dim) });
    if (spec.mark !== undefined) {
      var m = xOf(Math.max(spec.x[0], Math.min(spec.x[1], spec.mark)));
      ctx.beginPath(); ctx.moveTo(m, top - 4 * px); ctx.lineTo(m, bottom); ctx.strokeStyle = GA.css(GA.colours.ink, 0.95); ctx.lineWidth = 1.3 * px; ctx.stroke();
      (spec.markDots || []).forEach(function (dot) { ctx.beginPath(); ctx.arc(m, yOf(dot[0]), 3.6 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(dot[1]); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.ground); ctx.lineWidth = 1.2 * px; ctx.stroke(); });
    }
  };


  // preset buttons: each carries its values in data-* attributes and a citation in data-note
  GA.presets = function (rootId, noteId, apply) {
    var root = document.getElementById(rootId), note = document.getElementById(noteId);
    if (!root) return function () {};
    var buttons = Array.prototype.slice.call(root.querySelectorAll('button'));
    buttons.forEach(function (b) {
      b.addEventListener('click', function () {
        buttons.forEach(function (o) { o.setAttribute('aria-pressed', o === b ? 'true' : 'false'); });
        if (note) note.textContent = b.dataset.note || '';
        apply(b.dataset);
      });
    });
    // call when a slider moves, so that no preset stays marked as chosen
    return function () { buttons.forEach(function (o) { o.setAttribute('aria-pressed', 'false'); }); if (note) note.textContent = ''; };
  };
  // every control bound to one parameter (the sliders are repeated beside the plots they move).
  // Each slider also gets a small play / pause button that sweeps the parameter back and forth.
  var PLAY_SVG = '<svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>';
  var PAUSE_SVG = '<svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z" fill="currentColor"/></svg>';
  GA.bind = function (name, onInput) {
    var inputs = Array.prototype.slice.call(document.querySelectorAll('[data-bind="' + name + '"]')), outs = Array.prototype.slice.call(document.querySelectorAll('[data-out="' + name + '"]'));
    var sweep = { playing: false, direction: 1, value: null, buttons: [] };
    function show() { sweep.buttons.forEach(function (b) { b.innerHTML = sweep.playing ? PAUSE_SVG : PLAY_SVG; b.setAttribute('aria-pressed', sweep.playing ? 'true' : 'false'); }); }
    sweep.step = function (dt) {
      if (!sweep.playing || !inputs.length) return;
      var el = inputs[0], lo = +el.min, hi = +el.max, step = +el.step || 1, count = Math.max(1, Math.round((hi - lo) / step));
      var period = count <= 40 ? Math.max(2.5, 0.7 * count) : 9;            // seconds for one pass
      if (sweep.value === null) sweep.value = +el.value;
      sweep.value += sweep.direction * (hi - lo) / period * dt;
      if (sweep.value >= hi) { sweep.value = hi; sweep.direction = -1; }
      if (sweep.value <= lo) { sweep.value = lo; sweep.direction = 1; }
      var snapped = Math.min(hi, Math.max(lo, lo + Math.round((sweep.value - lo) / step) * step));
      if (snapped !== +el.value) onInput(+snapped.toFixed(6));
    };
    sweeps.push(sweep);
    // a sweep keeps going when its sliders leave the screen or are folded away
    inputs.forEach(function (el) {
      el.addEventListener('input', function () { sweep.playing = false; sweep.value = null; show(); onInput(+el.value); });   // a hand on the slider stops the sweep
      var button = document.createElement('button');
      button.type = 'button'; button.className = 'sweep';
      var label = el.closest('.row') && el.closest('.row').querySelector('label');
      button.setAttribute('aria-label', 'Sweep ' + (label ? label.textContent : name));
      button.addEventListener('click', function () { sweep.playing = !sweep.playing; sweep.value = null; show(); });
      el.insertAdjacentElement('afterend', button); sweep.buttons.push(button);
    });
    show();
    return function (value, text) { inputs.forEach(function (el) { el.value = value; }); outs.forEach(function (el) { el.textContent = text; }); };
  };

  // small UI helpers
  GA.segmented = function (root, onChange) {
    var buttons = Array.prototype.slice.call(root.querySelectorAll('button'));
    function select(value) {
      buttons.forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.value === value ? 'true' : 'false'); });
    }
    buttons.forEach(function (b) { b.addEventListener('click', function () { select(b.dataset.value); onChange(b.dataset.value); }); });
    return select;
  };
  // ---- cooling: three ways of taking energy out of a trapped particle ------------------------------
  // A particle in a trap is, near its resting point, a set of oscillators. `GA.Mote` follows them in
  // thermal units (position 1 = the thermal spread, with gas damping Ω/Q and the matching kicks) and
  // applies one of three feedback laws, each with a gain G = the damping it adds in units of the gas
  // damping. `GA.cooled` is the mean energy that results, in units of kT; `GA.well` draws what the
  // law does to the well the particle sits in.
  GA.COOLING = {
    none: { name: 'No cooling', does: 'the gas alone sets the temperature' },
    parametric: { name: 'Parametric feedback', does: 'the well is stiffened while the particle climbs and loosened while it falls back' },
    cold: { name: 'Cold damping', does: 'a force against the measured velocity: the well tilts against the motion' },
    cavity: { name: 'Cavity cooling', does: 'the cavity’s light answers late, so the well lags behind the particle' }
  };
  GA.gain = function (s) { return s < 0 ? 0 : Math.pow(10, 2 * s) - 1; };          // slider 0..1 → G from 0 to 99
  // parametric feedback damps in proportion to the energy E, so the stationary law is exp(-E - GE²/2): this is its mean, to about 3 %
  GA.cooled = function (method, G) { return method === 'none' || !(G > 0) ? 1 : method === 'parametric' ? (Math.sqrt(1 + 2 * Math.PI * G) - 1) / (Math.PI * G) : 1 / (1 + G); };
  GA.cooledText = function (method, G) { var e = GA.cooled(method, G); return method === 'none' || !(G > 0) ? 'kT (the gas temperature)' : (e >= 0.1 ? (100 * e).toFixed(0) : (100 * e).toFixed(1)) + '% of kT'; };
  GA.gainText = function (method, G) { return method === 'none' ? 'off' : G < 0.005 ? '0' : (G < 10 ? G.toFixed(1) : G.toFixed(0)) + ' × gas damping'; };
  GA.Mote = function (rates, seed, quality) {
    this.rates = rates.slice(); this.Q = quality || 40; this.rng = GA.random(seed || 5);
    this.x = rates.map(function () { return 0; }); this.v = rates.map(function () { return 0; });
    this.mod = rates.map(function () { return 0; }); this.push = rates.map(function () { return 0; });
    for (var i = 0; i < rates.length; i++) { this.x[i] = this.rng.normal(); this.v[i] = rates[i] * this.rng.normal(); }
  };
  GA.Mote.prototype.step = function (dt, method, G) {
    if (!(dt > 0)) return;
    var top = Math.max.apply(null, this.rates), n = Math.max(1, Math.ceil(dt * top / 0.12)), h = dt / n;
    for (var m = 0; m < n; m++) for (var i = 0; i < this.rates.length; i++) {
      var w = this.rates[i], g0 = w / this.Q, x = this.x[i], v = this.v[i], extra = 0, mod = 0;
      if (method === 'cold' || method === 'cavity') extra = -G * g0 * v;
      else if (method === 'parametric') { mod = Math.max(-0.5, Math.min(0.5, 2 * G * g0 * x * v / (w * w))); extra = -w * w * mod * x; }
      v += (-w * w * x - g0 * v + extra) * h + Math.sqrt(2 * g0 * w * w * h) * this.rng.normal(); x += v * h;
      this.x[i] = x; this.v[i] = v; this.mod[i] = mod; this.push[i] = extra / (w * w);
    }
  };
  // A faint trail behind a moving particle: call it each frame, just before the particle is drawn, with the particle's place
  // on the canvas. The trail is kept on the canvas under `key`; it starts afresh after a jump or a change of size.
  GA.trail = function (ctx, key, x, y, px, o) {
    o = o || {};
    var cv = ctx.canvas, store = cv._trails || (cv._trails = {}), t = store[key] || (store[key] = { p: [], w: 0 }), max = o.max || 64, p = t.p, n = p.length, k;
    if (t.w !== cv.width || (n && Math.abs(p[n - 2] - x) + Math.abs(p[n - 1] - y) > (o.jump || 0.3) * cv.width)) { p.length = 0; n = 0; t.w = cv.width; }
    if (!n || Math.abs(p[n - 2] - x) + Math.abs(p[n - 1] - y) > 0.3 * px) { p.push(x, y); if (p.length > 2 * max) p.splice(0, 2); }
    ctx.save(); ctx.lineCap = 'round'; ctx.lineWidth = (o.width || 1.5) * px;
    for (k = 2; k < p.length; k += 2) { ctx.strokeStyle = GA.css(o.colour || GA.colours.ink, (o.alpha || 0.42) * k / p.length); ctx.beginPath(); ctx.moveTo(p[k - 2], p[k - 1]); ctx.lineTo(p[k], p[k + 1]); ctx.stroke(); }
    ctx.restore();
  };

  // the well along one direction, with the particle on it: o = { x, mod, push, method, G, title, colour }
  GA.well = function (ctx, box, px, o) {
    var R = 3.3, TOP = 0.5 * R * R, x0 = box.x, y0 = box.y, bw = box.w, bh = box.h, base = y0 + bh - 16 * px, height = bh - 44 * px, q, n = Math.max(120, Math.round(bw / px));   // one sample per pixel: no visible corners
    var X = function (x) { return x0 + bw / 2 + x / R * (bw / 2 - 6 * px); }, Y = function (u) { return base - u / TOP * height; };
    var mod = o.method === 'parametric' ? o.mod : 0, push = o.method === 'cold' || o.method === 'cavity' ? Math.max(-1.6, Math.min(1.6, o.push)) : 0;
    var U = o.method === 'cavity' ? function (x) { return 0.5 * (x - push) * (x - push); } : function (x) { return 0.5 * (1 + mod) * x * x - push * x; };
    ctx.fillStyle = GA.css(GA.colours.ground, 0.84); ctx.fillRect(x0, y0, bw, bh); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.strokeRect(x0, y0, bw, bh);
    ctx.save(); ctx.beginPath(); ctx.rect(x0 + 1 * px, y0 + 30 * px, bw - 2 * px, bh - 31 * px); ctx.clip();   // the curve may leave through the top of the plot; it is never flattened to fit
    ctx.beginPath(); for (q = 0; q <= n; q++) { var xs = (q / n * 2 - 1) * R; if (q) ctx.lineTo(X(xs), Y(0.5 * xs * xs)); else ctx.moveTo(X(xs), Y(0.5 * xs * xs)); }
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.35); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); for (q = 0; q <= n; q++) { var xl = (q / n * 2 - 1) * R; if (q) ctx.lineTo(X(xl), Y(U(xl))); else ctx.moveTo(X(xl), Y(U(xl))); }
    ctx.strokeStyle = GA.css(o.colour || GA.colours.electric); ctx.lineWidth = 1.8 * px; ctx.lineJoin = 'round'; ctx.stroke();
    var xb = Math.max(-R, Math.min(R, o.x));
    GA.trail(ctx, 'well' + Math.round(x0 / px) + '/' + Math.round(y0 / px), X(xb), Y(U(xb)) - 4.8 * px, px, { max: 40 });
    GA.bead(ctx, X(xb), Y(U(xb)) - 4.8 * px, 4.4 * px, px, o.bead);
    ctx.restore();
    GA.label(ctx, o.title, x0 + 6 * px, y0 + 13 * px, px, { size: 9.5, colour: GA.css(GA.colours.ink, 0.85) });
    GA.label(ctx, GA.COOLING[o.method].name + (o.method === 'none' ? '' : ': ' + GA.cooledText(o.method, o.G)), x0 + 6 * px, y0 + 25 * px, px, { size: 9.5, colour: GA.css(o.method === 'none' ? GA.colours.dim : GA.colours.electric) });
  };
  // ---- the gas: damping of a sphere at a pressure, from levisim (free-molecular: Γ = k P / (ρ r)) -----
  // the share of the free-molecular drag that is left when the mean free path λ is not long beside the sphere, from Kn = λ/radius
  // (the interpolation of Beresnev, Chernyak and Fomyagin 1990: 1 at large Kn, Stokes' drag at small Kn)
  GA.dragShare = function (P_mbar, radius) { var Kn = window.GA_FOCUS.gas.mean_free_path_m_mbar / (P_mbar * radius); return Kn / (0.619 + Kn) * (1 + 0.31 * Kn / (0.785 + 1.152 * Kn + Kn * Kn)); };
  GA.gasRate = function (P_mbar, rho, radius) { var g = window.GA_FOCUS && window.GA_FOCUS.gas; return g ? g.k_Hz_kg_per_m2_mbar * P_mbar / (rho * radius) * GA.dragShare(P_mbar, radius) : NaN; };   // Γ/2π in Hz
  GA.pressureText = function (P) { var e = Math.floor(Math.log(P) / Math.LN10 + 1e-9), m = P / Math.pow(10, e); return (e >= -2 && e <= 2 ? P.toPrecision(2) : m.toFixed(1) + '×10' + String(e).replace('-', '⁻').replace(/\d/g, function (d) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]; })) + ' mbar'; };
  GA.rateText = function (hz) { return hz >= 1e3 ? (hz / 1e3).toPrecision(3) + ' kHz' : hz >= 1 ? hz.toPrecision(3) + ' Hz' : hz >= 1e-3 ? (hz * 1e3).toPrecision(3) + ' mHz' : (hz * 1e6).toPrecision(3) + ' μHz'; };
  // a scene's pressure slider and the note under it: sphere = { rho, radius, what }, frequency() the motion's Ω/2π in Hz.
  // Returns { P, rate, Q, shown }: shown is the quality factor the animation uses, which is the real one kept between `least` and `most`
  GA.pressureControl = function (prefix, scene, sphere, frequency, least, most, onChange) {
    var gas = { logP: -6, P: 1e-6, rate: 0, Q: Infinity, shown: most }, note = document.getElementById(prefix + '-gas-note');
    var show = GA.bind(prefix + '-pressure', function (v) { gas.logP = v; gas.update(); });
    gas.update = function () {
      var s = typeof sphere === 'function' ? sphere() : sphere, f = frequency(), share;
      gas.P = Math.pow(10, gas.logP); share = GA.dragShare(gas.P, s.radius); gas.rate = GA.gasRate(gas.P, s.rho, s.radius); gas.Q = f / gas.rate; gas.shown = isFinite(gas.Q) ? Math.max(least, Math.min(most, gas.Q)) : most;
      show(gas.logP, GA.pressureText(gas.P));
      if (note) note.textContent = 'Gas damping of ' + s.what + ': Γ/2π = ' + GA.rateText(gas.rate) + (isFinite(gas.Q) ? ', so the motion at ' + GA.rateText(f) + ' has Q = ' + (gas.Q >= 1000 ? gas.Q.toExponential(1).replace('e+', '×10^') : gas.Q.toPrecision(2)) : '') + '. ' +
        (gas.Q > most ? 'The animation cannot show a ring-down that slow and draws Q = ' + most + '.' : gas.Q < 0.5 ? 'The motion is overdamped.' : '') + (share < 0.95 ? ' The molecules no longer fly far beside a sphere of this size, and collide with each other in front of it: its damping is ' + (100 * share).toFixed(0) + '% of the free-molecular value.' : '');
      scene.dirty = true; if (onChange) onChange(gas);
    };
    gas.update();
    return gas;
  };
  // a particle: a shaded sphere whose look says what it is made of (glass unless told otherwise)
  GA.BEADS = {
    glass: ['rgba(255, 255, 255, 0.98)', 'rgba(196, 208, 230, 0.95)', 'rgba(62, 76, 108, 0.96)'],
    graphite: ['rgba(176, 178, 186, 1)', 'rgba(66, 68, 76, 1)', 'rgba(14, 14, 18, 1)'],
    bismuth: ['rgba(255, 244, 250, 1)', 'rgba(206, 170, 204, 1)', 'rgba(84, 92, 150, 1)'],
    diamond: ['rgba(255, 255, 255, 1)', 'rgba(186, 236, 255, 0.92)', 'rgba(70, 150, 200, 0.95)'],
    aluminium: ['rgba(255, 255, 255, 1)', 'rgba(198, 202, 208, 1)', 'rgba(96, 102, 112, 1)'],
    gold: ['rgba(255, 250, 220, 1)', 'rgba(232, 190, 92, 1)', 'rgba(120, 84, 22, 1)'],
    osmium: ['rgba(240, 246, 255, 1)', 'rgba(150, 166, 190, 1)', 'rgba(40, 52, 74, 1)']
  };
  GA.bead = function (ctx, x, y, r, px, kind, ry) {
    var tones = GA.BEADS[kind] || GA.BEADS.glass, squash = (ry || r) / r;
    ctx.save(); ctx.translate(x, y); ctx.scale(1, squash);
    var g = ctx.createRadialGradient(-0.36 * r, -0.4 * r, 0.05 * r, 0, 0, r); g.addColorStop(0, tones[0]); g.addColorStop(0.42, tones[1]); g.addColorStop(1, tones[2]);
    ctx.beginPath(); ctx.arc(0, 0, r, 0, 2 * Math.PI); ctx.fillStyle = g; ctx.fill();
    ctx.restore();
    ctx.beginPath(); ctx.ellipse(x, y, r, r * squash, 0, 0, 2 * Math.PI); ctx.strokeStyle = GA.css(GA.colours.ground, 0.85); ctx.lineWidth = 1.2 * px; ctx.stroke();
    if (kind === 'diamond') { ctx.beginPath(); ctx.ellipse(x, y, r - 1.2 * px, (r - 1.2 * px) * squash, 0, 0, 2 * Math.PI); ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)'; ctx.lineWidth = 0.8 * px; ctx.stroke(); }
  };
  // a length scale: a bar of `length` pixels ending at (x, y), with its label above
  GA.scaleBar = function (ctx, x, y, length, px, text) {
    ctx.beginPath(); ctx.moveTo(x - length, y); ctx.lineTo(x, y); ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2 * px; ctx.lineCap = 'butt'; ctx.stroke();
    GA.label(ctx, text, x - length / 2, y - 6 * px, px, { align: 'center', size: 10.5 });
  };
  // the Cartesian axes of a view: two arrows in the page, and the third axis as a dot in a circle
  // (out of the page, towards you) or a cross in a circle (into the page). o = { right, up, third, sense: 'out' | 'in' }
  GA.axes = function (ctx, x, y, px, o) {
    var L = (o.length || 24) * px, r = 5.2 * px, ink = GA.css(GA.colours.ink, 0.92);
    ctx.save(); ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.strokeStyle = ink; ctx.fillStyle = ink; ctx.lineWidth = 1.5 * px;
    [[1, 0, o.right], [0, -1, o.up]].forEach(function (a) {
      var tx = x + a[0] * L, ty = y + a[1] * L;
      ctx.beginPath(); ctx.moveTo(x + a[0] * r, y + a[1] * r); ctx.lineTo(tx, ty); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(tx + a[0] * 5 * px, ty + a[1] * 5 * px); ctx.lineTo(tx - a[1] * 3.4 * px, ty + a[0] * 3.4 * px); ctx.lineTo(tx + a[1] * 3.4 * px, ty - a[0] * 3.4 * px); ctx.closePath(); ctx.fill();
      GA.label(ctx, a[2], tx + a[0] * 11 * px + (a[1] ? 7 * px : 0), ty + a[1] * 7 * px + 4 * px, px, { align: 'center', size: 10.5, colour: ink });
    });
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
    if (o.sense === 'out') { ctx.beginPath(); ctx.arc(x, y, 1.7 * px, 0, 2 * Math.PI); ctx.fill(); }
    else { var d = 0.62 * r; ctx.beginPath(); ctx.moveTo(x - d, y - d); ctx.lineTo(x + d, y + d); ctx.moveTo(x - d, y + d); ctx.lineTo(x + d, y - d); ctx.stroke(); }
    GA.label(ctx, o.third, x - 9 * px, y + 15 * px, px, { align: 'center', size: 10.5, colour: ink });
    ctx.restore();
  };
  // set a slider from code as if the reader had moved it (every slider bound to the same name follows)
  GA.setValue = function (name, value) {
    var input = document.querySelector('input[data-bind="' + name + '"]'); if (!input) return;
    input.value = value; input.dispatchEvent(new Event('input', { bubbles: true }));
  };
  GA.getValue = function (name) { var input = document.querySelector('input[data-bind="' + name + '"]'); return input ? +input.value : NaN; };
  // A working-point chooser: the plane of the two settings that decide whether a trap holds, coloured by the verdict at each
  // point, with the present setting marked. Tap or drag in it to move both settings at once.
  //   spec.x, spec.y = { bind (slider name) or get() and set(v), min, max, ticks: [[value, label]], label }
  //   spec.rows (instead of a continuous y): [{ label, value }] with spec.y.get / set taking those values
  //   spec.classify(x, y) -> index into spec.classes = [{ name, colour: 'electric' | 'magnetic' | 'dim' | 'ground', alpha }]
  //   spec.key() -> a string that changes when the map must be worked out again; spec.overlay(ctx, X, Y, px) draws on top
  // How the time of the picture relates to real time. A scene lists its clocks, [what, real seconds, seconds on screen],
  // and may add a sentence of its own; the page writes them under the picture.
  function seconds(v) {
    var steps = [[3.156e7, 'years'], [86400, 'days'], [3600, 'h'], [60, 'min'], [1, 's'], [1e-3, 'ms'], [1e-6, 'μs'], [1e-9, 'ns'], [1e-12, 'ps'], [1e-15, 'fs']];
    for (var k = 0; k < steps.length; k++) if (v >= steps[k][0] || k === steps.length - 1) return +(v / steps[k][0]).toPrecision(2) + ' ' + steps[k][1];
  }
  function times(v) { var e = Math.floor(Math.log(v) / Math.LN10 + 1e-9); return e < 4 ? String(+v.toPrecision(2)) : (v / Math.pow(10, e)).toFixed(1) + '×10' + String(e).replace(/\d/g, function (d) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]; }); }
  // the same in a few words: "light slowed 4.8×10¹⁴× · bead slowed 1.7×10⁵×"
  GA.clockBrief = function (scene) {
    var list = (scene.clocks ? scene.clocks() : []).filter(function (c) { return c && isFinite(c[1]) && c[1] > 0 && isFinite(c[2]) && c[2] > 0; }), groups = [];
    list.forEach(function (c) {
      var ratio = c[2] / c[1], word = ratio > 1.05 ? 'slowed ' + times(ratio) + '×' : ratio < 0.95 ? 'sped up ' + times(1 / ratio) + '×' : 'in real time';
      var same = groups.filter(function (g) { return g.word === word; })[0]; if (same) same.names.push(c[3] || c[0]); else groups.push({ word: word, names: [c[3] || c[0]] });
    });
    var parts = groups.map(function (g) { return g.names.join(' and ') + ' ' + g.word; }); if (scene.clockBrief) parts.push(scene.clockBrief);
    return parts.join('  ·  ');
  };
  GA.clockText = function (scene) {
    var list = scene.clocks ? scene.clocks() : [], parts = list.filter(function (c) { return c && isFinite(c[1]) && c[1] > 0 && isFinite(c[2]) && c[2] > 0; }).map(function (c) {
      var ratio = c[2] / c[1];
      return c[0] + ' (' + seconds(c[1]) + ') takes ' + seconds(c[2]) + ' here: ' + (ratio > 1.05 ? 'slowed ' + times(ratio) + ' times' : ratio < 0.95 ? 'sped up ' + times(1 / ratio) + ' times' : 'in real time') + '.';
    });
    if (scene.clockNote) parts.push(typeof scene.clockNote === 'function' ? scene.clockNote() : scene.clockNote);
    return parts.join(' ');
  };

  // Every slider of a scene as an axis for its map: those the scene describes itself (`known`, by the slider's name, with
  // a key, ticks and a label) and, for the rest, the slider's own range and name with no tick marks.
  GA.sliderAxes = function (sectionId, known) {
    var seen = {}, out = [];
    Array.prototype.forEach.call(document.querySelectorAll('#' + sectionId + ' input[type=range][data-bind]'), function (el) {
      var name = el.dataset.bind; if (seen[name]) return; seen[name] = true;
      var label = el.id ? document.querySelector('label[for="' + el.id + '"]') : null, a = (known && known[name]) || { key: name, label: (label ? label.textContent : name).replace(/\s*[:(].*$/, '').trim().toLowerCase(), ticks: [] };
      if (!a.bind && !a.get) a.bind = name; if (!a.slider) a.slider = name; if (a.min === undefined) a.min = +el.min; if (a.max === undefined) a.max = +el.max;
      out.push(a);
    });
    return out;
  };

  GA.workingPoint = function (canvas, scene, spec) {
    var cache = { key: null, image: null }, NX = spec.nx || 56, NY = spec.rows ? spec.rows.length : (spec.ny || 40), box = null, pair = [0, 1];
    // A map may offer more settings than its two axes show. `spec.axes` lists them (each with a key, range, label and
    // either ticks or a tick(v) text) and `spec.verdict(values)` classifies a point given some of them by key, the rest
    // being as the scene has them. A map given only x, y and classify(x, y) offers those two, which can change places.
    if (!spec.axes && typeof spec.y !== 'function' && !spec.rows) { var both = spec.classify; spec.x.key = 'x'; spec.y.key = 'y'; spec.axes = [spec.x, spec.y]; spec.verdict = function (o) { return both(o.x, o.y); }; }
    if (spec.axes) {
      var axes = spec.axes, baseKey = spec.key;
      Object.defineProperty(spec, 'x', { get: function () { return axes[pair[0]]; }, configurable: true }); spec.y = function () { return axes[pair[1]]; };
      spec.classify = function (x, y) { var o = {}; o[axes[pair[0]].key] = x; o[axes[pair[1]].key] = y; return spec.verdict(o, axes[pair[0]].key, axes[pair[1]].key); };
      // the picture depends on the two axes chosen, on the settings left off the axes, and on whatever else the scene names in its key
      spec.key = function () { return pair.join(',') + '/' + axes.filter(function (a, i) { return pair.indexOf(i) < 0; }).map(function (a) { return a.get ? a.get() : GA.getValue(a.bind); }).join(',') + '/' + baseKey(); };
    }
    function ticksOf(a) { if (a.ticks) return a.ticks; var out = []; for (var k = 0; k < 4; k++) { var v = a.min + k / 3 * (a.max - a.min); out.push([v, a.tick ? a.tick(v) : String(+v.toPrecision(2))]); } return out; }
    function yA() { return typeof spec.y === 'function' ? spec.y() : spec.y; }
    function axisGet(a) { return a.get ? a.get() : GA.getValue(a.bind); }
    function axisSet(a, v) { if (a.set) a.set(v); else GA.setValue(a.bind, v); }
    function yAt(j) { return spec.rows ? spec.rows[j].value : yA().max - (j + 0.5) / NY * (yA().max - yA().min); }
    function build() {
      var small = document.createElement('canvas'); small.width = NX; small.height = NY;
      var c2 = small.getContext('2d'), img = c2.createImageData(NX, NY), g = GA.colours.ground;
      for (var j = 0; j < NY; j++) for (var i = 0; i < NX; i++) {
        var cls = spec.classes[spec.classify(spec.x.min + (i + 0.5) / NX * (spec.x.max - spec.x.min), yAt(j))], col = GA.colours[cls.colour] || g, a = cls.alpha, k = 4 * (j * NX + i);
        img.data[k] = g[0] + (col[0] - g[0]) * a; img.data[k + 1] = g[1] + (col[1] - g[1]) * a; img.data[k + 2] = g[2] + (col[2] - g[2]) * a; img.data[k + 3] = 255;
      }
      c2.putImageData(img, 0, 0); return small;
    }
    function draw() {
      if (!canvas.offsetParent) return;                // folded away beside the picture: nothing to draw until it is opened
      var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, key = spec.key() + '/' + GA.themeVersion;
      if (cache.key !== key) { cache.key = key; cache.image = build(); }
      var left = (spec.rows ? 92 : 44) * px, right = w - 10 * px, top = 26 * px, bottom = h - 30 * px;
      box = { left: left / px, right: right / px, top: top / px, bottom: bottom / px };
      var X = function (x) { return left + (x - spec.x.min) / (spec.x.max - spec.x.min) * (right - left); };
      var Y = function (y) { if (spec.rows) { for (var r = 0; r < NY; r++) if (spec.rows[r].value === y) return top + (r + 0.5) / NY * (bottom - top); return top; } return bottom - (y - yA().min) / (yA().max - yA().min) * (bottom - top); };
      ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);
      ctx.imageSmoothingEnabled = !spec.rows; ctx.drawImage(cache.image, left, top, right - left, bottom - top);
      if (spec.overlay && pair[0] === 0 && pair[1] === 1) { ctx.save(); ctx.beginPath(); ctx.rect(left, top, right - left, bottom - top); ctx.clip(); spec.overlay(ctx, X, Y, px); ctx.restore(); }
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.4); ctx.lineWidth = 1 * px; ctx.strokeRect(left, top, right - left, bottom - top);
      ticksOf(spec.x).forEach(function (t) { GA.label(ctx, t[1], X(t[0]), bottom + 14 * px, px, { align: 'center', size: 10, colour: GA.css(GA.colours.dim) }); });
      if (spec.rows) spec.rows.forEach(function (r) { GA.label(ctx, r.label, left - 6 * px, Y(r.value) + 4 * px, px, { align: 'right', size: 10, colour: GA.css(GA.colours.ink, 0.85) }); });
      else ticksOf(yA()).forEach(function (t) { GA.label(ctx, t[1], left - 6 * px, Y(t[0]) + 4 * px, px, { align: 'right', size: 10, colour: GA.css(GA.colours.dim) }); });
      // a long name on a narrow map is set smaller, so that it stays inside the picture
      var room = (w - 8 * px) / px, fitted = function (text) { return Math.max(7, Math.min(10, 10 * room / (text.length * 5.4))); };
      GA.label(ctx, spec.x.label, right, bottom + 26 * px, px, { align: 'right', size: fitted(spec.x.label), colour: GA.css(GA.colours.ink, 0.8) });
      if (yA().label) GA.label(ctx, yA().label, left, top - 8 * px, px, { size: fitted(yA().label), colour: GA.css(GA.colours.ink, 0.8) });
      // the working point: a ring with cross-hairs
      var mx = X(Math.max(spec.x.min, Math.min(spec.x.max, axisGet(spec.x)))), my = Y(spec.rows ? axisGet(yA()) : Math.max(yA().min, Math.min(yA().max, axisGet(yA()))));
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.55); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 3 * px]);
      ctx.beginPath(); ctx.moveTo(mx, top); ctx.lineTo(mx, bottom); ctx.moveTo(left, my); ctx.lineTo(right, my); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(mx, my, 6.5 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.ink); ctx.lineWidth = 2.2 * px; ctx.stroke();
      ctx.beginPath(); ctx.arc(mx, my, 2.2 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ink); ctx.fill();
    }
    function point(ev) {
      if (!box) return;
      var r = canvas.getBoundingClientRect(), fx = (ev.clientX - r.left - box.left) / (box.right - box.left), fy = (ev.clientY - r.top - box.top) / (box.bottom - box.top);
      fx = Math.max(0, Math.min(1, fx)); fy = Math.max(0, Math.min(1, fy));
      axisSet(spec.x, spec.x.min + fx * (spec.x.max - spec.x.min));
      if (spec.rows) axisSet(yA(), spec.rows[Math.min(NY - 1, Math.floor(fy * NY))].value); else axisSet(yA(), yA().max - fy * (yA().max - yA().min));
      scene.mapDirty = true;
    }
    var held = false;
    canvas.style.touchAction = 'none'; canvas.style.cursor = 'crosshair';
    canvas.addEventListener('pointerdown', function (ev) { held = true; try { canvas.setPointerCapture(ev.pointerId); } catch (error) {} point(ev); ev.preventDefault(); });
    canvas.addEventListener('pointermove', function (ev) { if (held) point(ev); });
    ['pointerup', 'pointercancel'].forEach(function (name) { canvas.addEventListener(name, function () { held = false; }); });
    if ('ResizeObserver' in window) new ResizeObserver(function () { scene.mapDirty = true; }).observe(canvas);
    // for the page: the names of the settings on offer, the two on show, and a way to choose them
    // each setting is called what its slider is called, so that the map and the panel offer the same list
    function nameOf(a) {
      var input = a.bind ? document.querySelector('input[type=range][data-bind="' + (a.slider || a.bind) + '"]') : a.slider ? document.querySelector('input[type=range][data-bind="' + a.slider + '"]') : null;
      var label = input && input.id ? document.querySelector('label[for="' + input.id + '"]') : null, n = label ? label.textContent.trim() : (a.name || a.label);
      return n.charAt(0).toUpperCase() + n.slice(1);
    }
    draw.axes = spec.axes ? spec.axes.map(nameOf) : null;
    draw.binds = spec.axes ? spec.axes.map(function (a) { return a.slider || a.bind; }) : null;      // the slider behind each axis
    // what each colour of the map means: [{ name, colour }], for a legend beside it
    draw.legend = function () {
      var names = spec.legend ? spec.legend() : spec.classes.map(function (c) { return c.name; }), g = GA.colours.ground;
      return spec.classes.map(function (c, k) { var col = GA.colours[c.colour] || g; return { name: names[k], colour: 'rgb(' + [0, 1, 2].map(function (q) { return Math.round(g[q] + (col[q] - g[q]) * c.alpha); }).join(',') + ')' }; }).filter(function (e) { return e.name; });
    };
    // one axis's setting, for a slider beside the map: its range, its value now, and a way to set it
    draw.range = function (i) { var a = spec.axes[i]; return [a.min, a.max]; };
    draw.get = function (i) { return axisGet(spec.axes[i]); };
    draw.set = function (i, v) { axisSet(spec.axes[i], v); scene.mapDirty = true; };
    draw.pair = function () { return pair.slice(); };
    draw.pick = function (i, j) { if (!spec.axes || i === j || !spec.axes[i] || !spec.axes[j]) return; pair = [i, j]; cache.key = null; scene.mapDirty = true; draw(); };
    canvas._map = draw;
    return draw;
  };
  // a warning across the foot of a canvas (the same text goes to the page with GA.warn)
  GA.banner = function (ctx, w, y, px, text) {
    ctx.font = '600 ' + Math.round(11 * px) + 'px "IBM Plex Sans", system-ui, sans-serif'; var tw = Math.min(w - 16 * px, ctx.measureText(text).width + 22 * px);
    ctx.fillStyle = GA.css(GA.colours.magnetic, 0.92); ctx.fillRect((w - tw) / 2, y - 14 * px, tw, 21 * px);
    GA.label(ctx, text, w / 2, y, px, { align: 'center', size: 11, weight: 600, colour: GA.css(GA.colours.ground) });
  };
  GA.warn = function (id, text) { var el = document.getElementById(id); if (!el) return; if (el.textContent !== (text || '')) el.textContent = text || ''; el.hidden = !text; };
  // the two cooling controls of a scene: a row of methods and a gain slider; returns { method, G } kept up to date
  GA.coolingControls = function (prefix, scene, methods, onChange) {
    var cool = { method: methods[0], G: 0, s: 0.5 }, root = document.getElementById(prefix + '-cool');
    var show = GA.bind(prefix + '-gain', function (v) { cool.s = v; update(); });
    function update() { cool.G = cool.method === 'none' ? 0 : GA.gain(cool.s); show(cool.s, GA.gainText(cool.method, cool.G)); scene.dirty = true; if (onChange) onChange(cool); }
    cool.select = root ? GA.segmented(root, function (v) { cool.method = v; update(); }) : function () {};
    cool.set = function (method, s) { cool.method = method; if (s !== undefined) cool.s = s; cool.select(method); update(); };
    cool.select(cool.method); update();
    return cool;
  };

  GA.ease = function (t) { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
})();
