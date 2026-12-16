// Scene 7: diamagnetic levitation. Near the zero of a quadrupole magnet the field is a linear map of
// position, B = G(r), and a diamagnetic particle's energy is -(χV/2μ0)(B|B) + m g y
// (levisim.ga.diamagnetic). The frequencies and the sag below the field zero are closed forms,
// checked on load against levisim's MagneticTrap through the exported values.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.magnetic, canvas = document.getElementById('magnetic-canvas');
  if (!canvas || !D) return;
  var MU0 = 1.25663706127e-6, G0 = 9.80665, W = 101, H = 127, N = W * H, raster = new GA.Raster(W, H), flow = new GA.Flow(240, 9);
  var state = { logb: Math.log(380) / Math.LN10, material: 'graphite', logr: 0 };
  var field = { W: W, H: H, Sx: new Float32Array(N), Sy: new Float32Array(N), scale: 1 }, clock = 0;

  var PARA = { aluminium: { name: 'Aluminium', chi: 2.2e-5, rho: 2700 } }, B_MAGNET = 1.4;   // tesla: about the remanence of NdFeB magnets
  var mote = new GA.Mote([2 * Math.PI * 0.55, 2 * Math.PI * 1.1], 23), cool = { method: 'none', G: 0 }, gas = { shown: 40, logP: -6 }, fall = 0, side = document.getElementById('magnetic-side');
  function material(key) { return D.materials[key] || PARA[key]; }
  // stability: a paramagnet (χ > 0) is drawn to strong field and a static field has no maximum in free space (Earnshaw); a
  // diamagnet always has a resting point below the zero, but the field there, 2 b′ · sag, must be one that magnets can make
  function stability(b, key) {
    var m = material(key);
    if (m.chi >= 0) return 'χ > 0: ' + m.name.toLowerCase() + ' is paramagnetic and is pulled towards strong field. A static field has no maximum in free space, so there is no point of rest (Earnshaw’s theorem).';
    var n = numbers(b, key), field = 2 * b * n.sag * 1e-6;
    if (field > B_MAGNET) return 'At this gradient ' + m.name.toLowerCase() + ' would rest ' + length(n.sag) + ' below the zero, where the field is ' + field.toFixed(1) + ' T: more than permanent magnets give (about ' + B_MAGNET + ' T). Raise the gradient above ' + (b * field / B_MAGNET).toPrecision(2) + ' T/m.';
    return '';
  }
  function numbers(b, key) {
    var m = material(key);
    if (m.chi >= 0) return { fx: NaN, fy: NaN, sag: 100, unstable: true };
    var w = Math.sqrt(-m.chi / (MU0 * m.rho)) * b;      // ω_x; ω_y = 2 ω_x
    return { fx: w / (2 * Math.PI), fy: 2 * w / (2 * Math.PI), sag: G0 / (4 * w * w) * 1e6 };   // Hz, Hz, μm
  }
  (function () {
    var worst = 0;
    Object.keys(D.materials).forEach(function (key) { var n = numbers(380, key), m = D.materials[key]; worst = Math.max(worst, Math.abs(n.fy / m.f_y_Hz_at_380 - 1), Math.abs(n.sag / m.sag_um_at_380 - 1)); });
    canvas.dataset.check = worst < 1e-3 ? 'ok' : 'differs by ' + worst.toExponential(2);
  })();
  function nice(v) { var e = Math.pow(10, Math.floor(Math.log(v) / Math.LN10)), m = v / e; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * e; }
  function length(um) { return um >= 1000 ? (um / 1000).toFixed(um >= 10000 ? 0 : 1) + ' mm' : um >= 10 ? um.toFixed(0) + ' μm' : um.toFixed(1) + ' μm'; }

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, P = raster.pixels, b = Math.pow(10, state.logb), n = numbers(b, state.material), k;
    // the view follows the sag: the field zero sits a third of the way down, the resting point below it
    var halfW = 1.9 * n.sag, halfH = halfW * h / w, zeroY = 0.3 * h, toY = function (y) { return zeroY - y / (2 * halfH) * h; }, toX = function (x) { return w / 2 + x / (2 * halfW) * w; };
    // energy in units of m g · sag: U = (x² + 4 y²)/(8 sag) ... with the minimum at y = -sag
    for (var j = 0; j < H; j++) for (var i = 0; i < W; i++) {
      var x = (i / (W - 1) - 0.5) * 2 * halfW, y = (zeroY / h - j / (H - 1)) * 2 * halfH; k = j * W + i;
      var U = (x * x + 4 * y * y) / (8 * n.sag) + y + n.sag / 2;                 // zero at the resting point
      if (n.unstable) U = 1.1 * n.sag * Math.max(0, 1 - (x * x + 4 * y * y) / (4 * halfH * halfH));   // a paramagnet: the energy falls away from the zero in every direction but one, and gravity does the rest
      P[k] = GA.sequential[Math.min(511, (Math.pow(Math.min(1, U / (2.6 * n.sag)), 0.5) * 511) | 0)];
      field.Sx[k] = x; field.Sy[k] = -2 * y;                                     // B = b' (x, -2y)
    }
    field.scale = 2 * halfH;
    ctx.clearRect(0, 0, w, h); raster.paint(ctx, 0, 0, w, h);
    flow.draw(ctx, w, h, px, dt, field, { alpha: 0.55, speed: 0.45 });
    // the field zero, and the particle: let go at the zero, it rings down to the resting point
    // the particle: thermal motion about the resting point (drawn far larger than life), twice as fast vertically as sideways
    mote.Q = gas.shown; mote.step(dt, cool.method, cool.G);
    var xb = 0.2 * n.sag * mote.x[0], yb = -n.sag + 0.1 * n.sag * mote.x[1], trouble = stability(b, state.material);
    if (n.unstable) { fall = (fall + dt) % 2.4; xb = 0.12 * n.sag * Math.exp(1.5 * fall); yb = -0.2 * n.sag * Math.exp(2.1 * fall); }
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.8); ctx.lineWidth = 1.2 * px;
    ctx.beginPath(); ctx.moveTo(w / 2 - 7 * px, zeroY); ctx.lineTo(w / 2 + 7 * px, zeroY); ctx.moveTo(w / 2, zeroY - 7 * px); ctx.lineTo(w / 2, zeroY + 7 * px); ctx.stroke();
    GA.label(ctx, 'B = 0', w / 2 + 11 * px, zeroY - 6 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.85) });
    var restY = toY(-n.sag), dimX = w / 2 - 0.16 * w;
    if (!n.unstable) {
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.6); ctx.lineWidth = 1 * px;
    ctx.beginPath(); ctx.moveTo(dimX, zeroY); ctx.lineTo(dimX, restY); ctx.moveTo(dimX - 4 * px, zeroY); ctx.lineTo(dimX + 4 * px, zeroY); ctx.moveTo(dimX - 4 * px, restY); ctx.lineTo(dimX + 4 * px, restY); ctx.stroke();
    GA.label(ctx, 'sag ' + length(n.sag), dimX - 7 * px, (zeroY + restY) / 2 + 4 * px, px, { align: 'right', size: 10.5 });
    }
    // gravity
    var gx = w - 30 * px, gy = 0.42 * h;
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.85); ctx.lineWidth = 1.8 * px; ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(gx, gy + 34 * px); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(gx, gy + 42 * px); ctx.lineTo(gx - 5 * px, gy + 32 * px); ctx.lineTo(gx + 5 * px, gy + 32 * px); ctx.closePath(); ctx.fillStyle = GA.css(GA.colours.ink, 0.85); ctx.fill();
    GA.label(ctx, 'g', gx - 10 * px, gy + 22 * px, px, { align: 'right', size: 11.5 });
    // the sphere, in the look of its material; 1 μm in radius, it is drawn to scale where that is at least a few pixels and larger than life otherwise
    var true_px = Math.pow(10, state.logr) / (2 * halfW) * w, drawn = Math.max(5.5 * px, Math.min(0.2 * w, true_px));
    GA.trail(ctx, 'bead', toX(xb), toY(yb), px, { max: 90 });
    GA.bead(ctx, toX(xb), toY(yb), drawn, px, state.material === 'silica' ? 'glass' : state.material);
    GA.label(ctx, true_px >= 5.5 * px && true_px <= 0.2 * w ? 'sphere, ' + radiusText(state.logr) + ' radius, to scale' : 'sphere (' + radiusText(state.logr) + ' radius) drawn ×' + (drawn / true_px).toPrecision(2), drawn > 30 * px ? toX(xb) : toX(xb) + drawn + 6 * px, drawn > 30 * px ? toY(yb) + drawn + 14 * px : toY(yb) + 4 * px, px, { align: drawn > 30 * px ? 'center' : 'left', size: 9.5, colour: GA.css(GA.colours.ink, 0.85) });
    // scale bar, on a band of the ground colour so that it reads over the glow
    var band = ctx.createLinearGradient(0, h - 52 * px, 0, h); band.addColorStop(0, GA.css(GA.colours.ground, 0)); band.addColorStop(1, GA.css(GA.colours.ground, 0.8)); ctx.fillStyle = band; ctx.fillRect(0, h - 52 * px, w, 52 * px);
    var bar = nice(0.5 * halfW), bw = bar / (2 * halfW) * w;
    ctx.beginPath(); ctx.moveTo(14 * px, h - 20 * px); ctx.lineTo(14 * px + bw, h - 20 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2 * px; ctx.stroke();
    GA.label(ctx, length(bar), 14 * px + bw / 2, h - 26 * px, px, { align: 'center', size: 10.5 });
    GA.axes(ctx, w - 58 * px, h - 26 * px, px, { right: 'x', up: 'y', third: 'z', sense: 'out' });
    if (side) {     // beside the animation: the wells sideways and along the vertical
      var sc = GA.fit(side), sx = sc.ctx, sw = sc.w, sh = sc.h, mg = 10 * px, bw = (sw - 3 * mg) / 2;
      sx.clearRect(0, 0, sw, sh); sx.fillStyle = GA.css(GA.colours.ground); sx.fillRect(0, 0, sw, sh);
      if (!n.unstable) [['sideways (x), ' + n.fx.toPrecision(3) + ' Hz', 0], ['vertical (y), ' + n.fy.toPrecision(3) + ' Hz', 1]].forEach(function (d, k2) {
        GA.well(sx, { x: mg + k2 * (bw + mg), y: mg, w: bw, h: sh - 2 * mg }, px, { x: mote.x[d[1]], mod: 0, push: mote.push[d[1]], method: cool.method, G: cool.G, title: 'the well ' + d[0] });
      });
      else GA.label(sx, 'no well: a paramagnet has no point of rest', sw / 2, sh / 2 + 4 * px, px, { align: 'center', size: 11, colour: GA.css(GA.colours.ink, 0.75) });
    }
    if (trouble) GA.banner(ctx, w, h - 60 * px, px, n.unstable ? 'UNSTABLE: a paramagnet has no resting point' : 'NOT REALISABLE: needs more field than magnets give');
    GA.scrim(ctx, w, 80 * px);
    GA.label(ctx, n.unstable ? 'No point of rest' : 'Hanging below the field zero', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'glow: energy above the resting point · streaks: field lines of B', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, material(state.material).name + '  ·  b′ = ' + (b >= 1000 ? (b / 1000).toFixed(1) + ' kT/m' : b.toFixed(0) + ' T/m') + (n.unstable ? '  ·  χ > 0' : '  ·  ω/2π = ' + n.fx.toPrecision(3) + ', ' + n.fy.toPrecision(3) + ' Hz'), 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
  }

  // vertical frequency against gradient for the four materials, on logarithmic axes
  var chart = document.getElementById('magnetic-chart'), KEYS = ['graphite', 'bismuth', 'diamond', 'silica'];
  function drawChart() {
    if (!chart) return;
    var xs = [1.7, 4.3], palette = [GA.colours.electric, GA.colours.magnetic, GA.colours.ink, GA.colours.dim];
    GA.chart(chart, { x: xs, y: [-0.3, 3.7], yLabel: 'ω_y / 2π  (Hz)', yTicks: [[0, '1'], [1, '10'], [2, '100'], [3, '1000']], xTicks: [[2, "b′ = 100 T/m"], [3, '1000'], [4, '10⁴']], mark: state.logb,
      series: KEYS.map(function (key, index) { return { x: xs, y: xs.map(function (lb) { return Math.log(numbers(Math.pow(10, lb), key).fy) / Math.LN10; }), colour: palette[index] }; }),
      markDots: KEYS.indexOf(state.material) < 0 ? [] : [[Math.log(numbers(Math.pow(10, state.logb), state.material).fy) / Math.LN10, palette[KEYS.indexOf(state.material)]]] });
  }
  // the working-point chooser (material against gradient) and the field at the resting point against the gradient
  var mapCanvas = document.getElementById('magnetic-map'), critCanvas = document.getElementById('magnetic-criterion'), drawMap = null, ROWS = ['graphite', 'bismuth', 'diamond', 'silica', 'aluminium'];
  function restField(b, key) { var m = material(key); return m.chi >= 0 ? NaN : G0 * MU0 * m.rho / (2 * -m.chi * b); }   // tesla: 2 b′ × sag
  function drawCriterion() {
    if (!critCanvas) return;
    var xs = [], ys = [], lo = Math.log(B_MAGNET) / Math.LN10, hi = lo, unstable = material(state.material).chi >= 0;
    for (var lb = 1.7; lb <= 4.3001; lb += 0.05) { xs.push(lb); var v = Math.log(restField(Math.pow(10, lb), state.material)) / Math.LN10; ys.push(unstable ? null : v); if (!unstable) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    lo = Math.floor(lo - 0.2); hi = Math.ceil(hi + 0.2);
    var ticks = []; for (var d = lo; d <= hi; d++) ticks.push([d, d === 0 ? '1 T' : d === -3 ? '1 mT' : d === -6 ? '1 μT' : '10' + String(d).replace('-', '⁻').replace(/\d/g, function (c) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]; }) + ' T']);
    var now = unstable ? [] : [[Math.log(restField(Math.pow(10, state.logb), state.material)) / Math.LN10, GA.colours.electric]];
    GA.chart(critCanvas, { x: [1.7, 4.3], y: [lo, hi], yLabel: unstable ? 'no resting point: a paramagnet' : 'field at the resting point', yTicks: ticks, xTicks: [[2, "b′ = 100 T/m"], [3, '1000'], [4, '10⁴']], mark: state.logb,
      series: [{ x: [1.7, 4.3], y: [Math.log(B_MAGNET) / Math.LN10, Math.log(B_MAGNET) / Math.LN10], colour: GA.colours.dim }].concat(unstable ? [] : [{ x: xs, y: ys, colour: GA.colours.electric }]), markDots: now });
  }
  var scene = { canvas: canvas, state: state, draw: draw, chartDirty: true, always: function () { if (scene.chartDirty) { scene.chartDirty = false; drawChart(); if (drawMap) drawMap(); drawCriterion(); } }, onTheme: function () { scene.chartDirty = true; } };
  // the chooser: the gradient against the feedback gain or the gas pressure (a button picks which), for the chosen material.
  // The verdict: held and ringing (Q above ½), held but overdamped, or not held at all.
  function radiusText(lr) { var r = Math.pow(10, lr); return r >= 1 ? +r.toPrecision(2) + ' μm' : (1e3 * r).toFixed(0) + ' nm'; }
  function quality(lb, gainS, logP, logR) { var b = Math.pow(10, lb), m = material(state.material); return numbers(b, state.material).fx / (GA.gasRate(Math.pow(10, logP), m.rho, 1e-6 * Math.pow(10, logR === undefined ? state.logr : logR)) * (1 + GA.gain(gainS))); }
  var Y_AXES = {
    gain: { get: function () { return cool.method === 'none' ? 0 : cool.s; }, set: function (v) { cool.set('cold', v); }, min: 0, max: 1, label: 'feedback gain (cold damping)', ticks: [[0, 'off'], [0.5, '×9'], [1, '×99']] },
    pressure: { bind: 'magnetic-pressure', min: -9, max: 1, label: 'gas pressure (mbar)', ticks: [[-9, '10⁻⁹'], [-6, '10⁻⁶'], [-3, '10⁻³'], [0, '1']] }
  };
  if (mapCanvas) drawMap = GA.workingPoint(mapCanvas, { set mapDirty(v) { if (v) scene.chartDirty = true; } }, { nx: 84, ny: 56,
    key: function () { return state.material; },
    // the four sliders of the panel: the gradient decides whether the particle hangs, the others how well it rings
    axes: [
      { key: 'b', name: 'Field gradient', bind: 'magnetic-b', min: 1.7, max: 4.3, label: 'field gradient, b′', ticks: [[2, '100 T/m'], [3, '1000'], [4, '10⁴']] },
      { key: 'gain', slider: 'magnetic-gain', get: Y_AXES.gain.get, set: Y_AXES.gain.set, min: 0, max: 1, label: 'feedback gain (cold damping)', ticks: Y_AXES.gain.ticks },
      { key: 'pressure', name: 'Gas pressure', bind: 'magnetic-pressure', min: -9, max: 1, label: 'gas pressure (mbar)', ticks: Y_AXES.pressure.ticks },
      { key: 'radius', bind: 'magnetic-radius', min: -1, max: 2, label: 'radius of the sphere', ticks: [[-1, '100 nm'], [0, '1 μm'], [1, '10 μm'], [2, '100 μm']] }
    ],
    classes: [{ colour: 'electric', alpha: 0.6, name: 'hangs, and it rings' }, { colour: 'electric', alpha: 0.22, name: 'hangs, but overdamped' }, { colour: 'magnetic', alpha: 0.55, name: 'does not hang' }],
    verdict: function (o) {
      var lb = o.b !== undefined ? o.b : state.logb, s = o.gain !== undefined ? o.gain : (cool.method === 'none' ? -1e9 : cool.s), lp = o.pressure !== undefined ? o.pressure : gas.logP;
      if (material(state.material).chi >= 0 || stability(Math.pow(10, lb), state.material)) return 2;
      return quality(lb, s, lp, o.radius) >= 0.5 ? 0 : 1;
    } });
  var showR = GA.bind('magnetic-radius', function (v) { state.logr = v; sync(); });
  var showB = GA.bind('magnetic-b', function (v) { state.logb = v; clearPreset(); sync(); });
  var selectMaterial = GA.segmented(document.getElementById('magnetic-material'), function (v) { state.material = v; clearPreset(); sync(); });
  var clearPreset = GA.presets('magnetic-presets', 'magnetic-preset-note', function (d) { state.logb = Math.log(+d.b) / Math.LN10; state.material = d.material; selectMaterial(d.material); sync(); });
  function sync() {
    var b = Math.pow(10, state.logb), n = numbers(b, state.material), el = document.getElementById('magnetic-readout');
    showR(state.logr, radiusText(state.logr));
    showB(state.logb, b >= 1000 ? (b / 1000).toFixed(1) + ' kT/m' : b.toFixed(0) + ' T/m');
    if (el) el.innerHTML = n.unstable ? '<div><dt>Trap frequencies</dt><dd>none</dd></div><div><dt>Susceptibility</dt><dd>χ = +' + material(state.material).chi.toExponential(1) + '</dd></div>' :
      '<div><dt>Sideways, ωₓ/2π</dt><dd>' + n.fx.toPrecision(3) + ' Hz</dd></div><div><dt>Vertical, ω_y/2π</dt><dd>' + n.fy.toPrecision(3) + ' Hz</dd></div><div><dt>Sag below the zero</dt><dd>' + length(n.sag) + '</dd></div>' +
      '<div><dt>Field at the resting point</dt><dd>' + (2 * b * n.sag * 1e-6 >= 0.1 ? (2 * b * n.sag * 1e-6).toFixed(2) + ' T' : (2e3 * b * n.sag * 1e-6).toFixed(0) + ' mT') + '</dd></div><div><dt>Energy of the motion</dt><dd>' + GA.cooledText(cool.method, cool.G) + '</dd></div>';
    GA.warn('magnetic-warning', stability(b, state.material)); if (gas.update) gas.update();
    scene.chartDirty = true; scene.dirty = true;
  }
  if ('ResizeObserver' in window && chart) new ResizeObserver(function () { scene.chartDirty = true; }).observe(chart);
  scene.tour = function (t) {
    var logb = Math.log(380) / Math.LN10 + (t < 7 ? 0 : 1.3 * Math.sin(2 * Math.PI * (t - 7) / 14)), material = t >= 14 && t < 21 ? 'bismuth' : 'graphite';
    if (material !== state.material) { state.material = material; selectMaterial(material); }
    if (logb !== state.logb) { state.logb = logb; sync(); }
  };
  scene.duration = 21;
  if (side) scene.also = [side];
  gas = GA.pressureControl('magnetic', scene, function () { var m = material(state.material); return { rho: m.rho, radius: 1e-6 * Math.pow(10, state.logr), what: 'a ' + m.name.toLowerCase() + ' sphere of ' + radiusText(state.logr) + ' radius' }; }, function () { return numbers(Math.pow(10, state.logb), state.material).fx; }, 0.7, 40, function () { if (scene) scene.chartDirty = true; });
  cool = GA.coolingControls('magnetic', scene, ['none', 'cold'], function () { sync(); scene.chartDirty = true; });
  selectMaterial(state.material); sync();
  scene.clocks = function () { var n = numbers(Math.pow(10, state.logb), state.material); return n.unstable ? [] : [['One sideways oscillation', 1 / n.fx, 1 / 0.55, 'sideways'], ['One vertical oscillation', 1 / n.fy, 1 / 1.1, 'vertical']]; };
  GA.register('magnetic', scene);
})();
