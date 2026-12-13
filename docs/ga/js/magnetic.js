// Scene 7: diamagnetic levitation. Near the zero of a quadrupole magnet the field is a linear map of
// position, B = G(r), and a diamagnetic particle's energy is -(χV/2μ0)(B|B) + m g y
// (levisim.ga.diamagnetic). The frequencies and the sag below the field zero are closed forms,
// checked on load against levisim's MagneticTrap through the exported values.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.magnetic, canvas = document.getElementById('magnetic-canvas');
  if (!canvas || !D) return;
  var MU0 = 4e-7 * Math.PI, G0 = 9.80665, W = 101, H = 127, N = W * H, raster = new GA.Raster(W, H), flow = new GA.Flow(240, 9);
  var state = { logb: Math.log(380) / Math.LN10, material: 'graphite' };
  var field = { W: W, H: H, Sx: new Float32Array(N), Sy: new Float32Array(N), scale: 1 }, clock = 0;

  function numbers(b, key) {
    var m = D.materials[key], w = Math.sqrt(-m.chi / (MU0 * m.rho)) * b;      // ω_x; ω_y = 2 ω_x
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
      P[k] = GA.sequential[Math.min(511, (Math.pow(Math.min(1, U / (2.6 * n.sag)), 0.5) * 511) | 0)];
      field.Sx[k] = x; field.Sy[k] = -2 * y;                                     // B = b' (x, -2y)
    }
    field.scale = 2 * halfH;
    ctx.clearRect(0, 0, w, h); raster.paint(ctx, 0, 0, w, h);
    flow.draw(ctx, w, h, px, dt, field, { alpha: 0.55, speed: 0.45 });
    // the field zero, and the particle: let go at the zero, it rings down to the resting point
    clock += dt; if (clock > 7) clock = 0;
    var swing = Math.exp(-clock / 1.6), yb = -n.sag * (1 - swing * Math.cos(2 * Math.PI * clock / 0.9)), xb = 0.35 * n.sag * swing * Math.cos(2 * Math.PI * clock / 1.8);
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.8); ctx.lineWidth = 1.2 * px;
    ctx.beginPath(); ctx.moveTo(w / 2 - 7 * px, zeroY); ctx.lineTo(w / 2 + 7 * px, zeroY); ctx.moveTo(w / 2, zeroY - 7 * px); ctx.lineTo(w / 2, zeroY + 7 * px); ctx.stroke();
    GA.label(ctx, 'B = 0', w / 2 + 11 * px, zeroY - 6 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.85) });
    var restY = toY(-n.sag), dimX = w / 2 - 0.16 * w;
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.6); ctx.lineWidth = 1 * px;
    ctx.beginPath(); ctx.moveTo(dimX, zeroY); ctx.lineTo(dimX, restY); ctx.moveTo(dimX - 4 * px, zeroY); ctx.lineTo(dimX + 4 * px, zeroY); ctx.moveTo(dimX - 4 * px, restY); ctx.lineTo(dimX + 4 * px, restY); ctx.stroke();
    GA.label(ctx, 'sag ' + length(n.sag), dimX - 7 * px, (zeroY + restY) / 2 + 4 * px, px, { align: 'right', size: 10.5 });
    // gravity
    var gx = w - 30 * px, gy = 0.42 * h;
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.85); ctx.lineWidth = 1.8 * px; ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(gx, gy + 34 * px); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(gx, gy + 42 * px); ctx.lineTo(gx - 5 * px, gy + 32 * px); ctx.lineTo(gx + 5 * px, gy + 32 * px); ctx.closePath(); ctx.fillStyle = GA.css(GA.colours.ink, 0.85); ctx.fill();
    GA.label(ctx, 'g', gx - 10 * px, gy + 22 * px, px, { align: 'right', size: 11.5 });
    ctx.beginPath(); ctx.arc(toX(xb), toY(yb), 6 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ink); ctx.fill();
    ctx.strokeStyle = GA.css(GA.colours.ground, 0.9); ctx.lineWidth = 1.4 * px; ctx.stroke();
    // scale bar, on a band of the ground colour so that it reads over the glow
    var band = ctx.createLinearGradient(0, h - 52 * px, 0, h); band.addColorStop(0, GA.css(GA.colours.ground, 0)); band.addColorStop(1, GA.css(GA.colours.ground, 0.8)); ctx.fillStyle = band; ctx.fillRect(0, h - 52 * px, w, 52 * px);
    var bar = nice(0.5 * halfW), bw = bar / (2 * halfW) * w;
    ctx.beginPath(); ctx.moveTo(14 * px, h - 20 * px); ctx.lineTo(14 * px + bw, h - 20 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2 * px; ctx.stroke();
    GA.label(ctx, length(bar), 14 * px + bw / 2, h - 26 * px, px, { align: 'center', size: 10.5 });
    GA.scrim(ctx, w, 80 * px);
    GA.label(ctx, 'Hanging below the field zero', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'glow: energy above the resting point · streaks: field lines of B', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, D.materials[state.material].name + '  ·  b′ = ' + (b >= 1000 ? (b / 1000).toFixed(1) + ' kT/m' : b.toFixed(0) + ' T/m') + '  ·  ω/2π = ' + n.fx.toPrecision(3) + ', ' + n.fy.toPrecision(3) + ' Hz', 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
  }

  // vertical frequency against gradient for the four materials, on logarithmic axes
  var chart = document.getElementById('magnetic-chart'), KEYS = ['graphite', 'bismuth', 'diamond', 'silica'];
  function drawChart() {
    if (!chart) return;
    var xs = [1.7, 4.3], palette = [GA.colours.electric, GA.colours.magnetic, GA.colours.ink, GA.colours.dim];
    GA.chart(chart, { x: xs, y: [-0.3, 3.7], yLabel: 'ω_y / 2π  (Hz)', yTicks: [[0, '1'], [1, '10'], [2, '100'], [3, '1000']], xTicks: [[2, "b′ = 100 T/m"], [3, '1000'], [4, '10⁴']], mark: state.logb,
      series: KEYS.map(function (key, index) { return { x: xs, y: xs.map(function (lb) { return Math.log(numbers(Math.pow(10, lb), key).fy) / Math.LN10; }), colour: palette[index] }; }),
      markDots: [[Math.log(numbers(Math.pow(10, state.logb), state.material).fy) / Math.LN10, palette[KEYS.indexOf(state.material)]]] });
  }
  var scene = { canvas: canvas, state: state, draw: draw, chartDirty: true, always: function () { if (scene.chartDirty) { scene.chartDirty = false; drawChart(); } }, onTheme: function () { scene.chartDirty = true; } };
  var showB = GA.bind('magnetic-b', function (v) { state.logb = v; clearPreset(); sync(); });
  var selectMaterial = GA.segmented(document.getElementById('magnetic-material'), function (v) { state.material = v; clearPreset(); sync(); });
  var clearPreset = GA.presets('magnetic-presets', 'magnetic-preset-note', function (d) { state.logb = Math.log(+d.b) / Math.LN10; state.material = d.material; selectMaterial(d.material); sync(); });
  function sync() {
    var b = Math.pow(10, state.logb), n = numbers(b, state.material), el = document.getElementById('magnetic-readout');
    showB(state.logb, b >= 1000 ? (b / 1000).toFixed(1) + ' kT/m' : b.toFixed(0) + ' T/m');
    if (el) el.innerHTML = '<div><dt>Sideways, ωₓ/2π</dt><dd>' + n.fx.toPrecision(3) + ' Hz</dd></div><div><dt>Vertical, ω_y/2π</dt><dd>' + n.fy.toPrecision(3) + ' Hz</dd></div><div><dt>Sag below the zero</dt><dd>' + length(n.sag) + '</dd></div>';
    scene.chartDirty = true; scene.dirty = true;
  }
  if ('ResizeObserver' in window && chart) new ResizeObserver(function () { scene.chartDirty = true; }).observe(chart);
  scene.tour = function (t) {
    var logb = Math.log(380) / Math.LN10 + (t < 7 ? 0 : 1.3 * Math.sin(2 * Math.PI * (t - 7) / 14)), material = t >= 14 && t < 21 ? 'bismuth' : 'graphite';
    if (material !== state.material) { state.material = material; selectMaterial(material); }
    if (logb !== state.logb) { state.logb = logb; sync(); }
  };
  scene.duration = 21;
  selectMaterial(state.material); sync();
  GA.register('magnetic', scene);
})();
