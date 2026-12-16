// Scene 6: the Paul trap. In the radial plane of a linear trap the rf field is the position
// reflected in one axis, E ∝ -cos(Ωt) e_x r e_x (levisim.ga.paul_trap). The particle obeys the
// Mathieu equation; whether it stays is decided by the trace of the map over one rf period, which
// this page integrates itself and checks on load against levisim.ga (numga).
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.paul, canvas = document.getElementById('paul-canvas');
  if (!canvas || !D) return;
  var B = 97, N = B * B, raster = new GA.Raster(B, B), flow = new GA.Flow(260, 17), HALF = 1.0;
  var state = { q: D.conangla.q, a: 0 }, RF = 0.75;     // seconds of screen time per rf period
  var field = { W: B, H: B, Sx: new Float32Array(N), Sy: new Float32Array(N), scale: 1 }, X = new Float32Array(N), Y = new Float32Array(N);
  for (var j = 0; j < B; j++) for (var i = 0; i < B; i++) { X[j * B + i] = (i / (B - 1) * 2 - 1) * HALF; Y[j * B + i] = (1 - j / (B - 1) * 2) * HALF; }
  var rng = GA.random(5), p = { x: 0.26, vx: 0, y: 0.16, vy: 0 }, trail = [], tau = 0, lost = 0;

  // one rf period of x'' + (a - 2q cos 2τ) x = 0 by RK4: returns tr M
  function trace(a, q) {
    var n = 400, h = Math.PI / n, y = [1, 0, 0, 1];
    function d(t, s) { var k = -(a - 2 * q * Math.cos(2 * t)); return [s[1], k * s[0], s[3], k * s[2]]; }
    for (var m = 0; m < n; m++) {
      var t = m * h, k1 = d(t, y), k2 = d(t + h / 2, y.map(function (v, c) { return v + h / 2 * k1[c]; })), k3 = d(t + h / 2, y.map(function (v, c) { return v + h / 2 * k2[c]; })), k4 = d(t + h, y.map(function (v, c) { return v + h * k3[c]; }));
      y = y.map(function (v, c) { return v + h / 6 * (k1[c] + 2 * k2[c] + 2 * k3[c] + k4[c]); });
    }
    return y[0] + y[3];
  }
  function beta(a, q) { var tr = trace(a, q); return Math.abs(tr) < 2 ? Math.acos(tr / 2) / Math.PI : NaN; }
  (function () { var worst = 0; D.check.forEach(function (c) { worst = Math.max(worst, Math.abs(beta(c[0], c[1]) - c[2])); }); canvas.dataset.check = worst < 1e-6 ? 'ok' : 'differs by ' + worst.toExponential(2); })();

  var side = document.getElementById('paul-side');
  var GAS = 0.012, cool = { method: 'none', G: 0 }, gas = null;   // GAS: damping per unit of τ = Ω_rf t / 2, set by the pressure and kept within what the animation can show
  function advance(dtau) {
    var bq = beta(state.a, state.q); if (gas && !isNaN(bq)) GAS = bq / gas.shown;
    var gamma = GAS * (1 + (cool.method === 'none' ? 0 : cool.G)), n = Math.max(1, Math.ceil(dtau / 0.03)), h = dtau / n;   // cooling adds damping: a force against the velocity, from the electrodes or from a cavity
    for (var m = 0; m < n; m++) {
      var c = 2 * state.q * Math.cos(2 * tau), kick = 0.0016 * Math.sqrt(GAS / 0.012) * Math.sqrt(h);
      p.vx += (-(state.a - c) * p.x - gamma * p.vx) * h + kick * rng.normal(); p.vy += (-(-state.a + c) * p.y - gamma * p.vy) * h + kick * rng.normal();
      p.x += p.vx * h; p.y += p.vy * h; tau += h; p.slow = (p.slow || 0) + (p.vx - (p.slow || 0)) * Math.min(1, h / 3); p.slowY = (p.slowY || 0) + (p.vy - (p.slowY || 0)) * Math.min(1, h / 3);   // the velocity of the slow (secular) motion, the rf wobble averaged away
    }
    if (Math.abs(p.x) > 0.8 * HALF || Math.abs(p.y) > 0.8 * HALF) { p.x = 0.26; p.y = 0.16; p.vx = p.vy = 0; trail.length = 0; lost = 1.2; }
  }

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, P = raster.pixels, k;
    advance(dt * Math.PI / RF);
    var drive = Math.cos(2 * tau), bx = beta(state.a, state.q), by = beta(-state.a, -state.q), stable = !isNaN(bx) && !isNaN(by);
    for (k = 0; k < N; k++) {
      var v = (X[k] * X[k] - Y[k] * Y[k]) * drive;                       // the rf potential: a saddle that flips
      P[k] = GA.diverging[Math.max(0, Math.min(511, (255.5 + 235 * v) | 0))];
      field.Sx[k] = -X[k] * drive; field.Sy[k] = Y[k] * drive;            // E = -cos(Ωt) e_x r e_x
    }
    field.scale = Math.max(0.05, Math.abs(drive));
    ctx.clearRect(0, 0, w, h); raster.paint(ctx, 0, 0, w, h);
    flow.draw(ctx, w, h, px, dt, field, { alpha: 0.7, speed: 0.5 * Math.max(0.15, Math.abs(drive)) });
    var s = w / (2 * HALF), cx = w / 2, cy = h / 2;
    // the four rods, alternately positive and negative
    [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(function (rod, index) {
      var sign = (index < 2 ? 1 : -1) * drive;
      ctx.beginPath(); ctx.arc(cx + rod[0] * 0.9 * HALF * s, cy - rod[1] * 0.9 * HALF * s, 0.085 * HALF * s, 0, 2 * Math.PI);
      ctx.fillStyle = GA.css(sign >= 0 ? GA.colours.electric : GA.colours.magnetic, 0.25 + 0.7 * Math.abs(sign)); ctx.fill();
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 1.4 * px; ctx.stroke();
    });
    trail.push(p.x, p.y); if (trail.length > 900) trail.splice(0, 2);
    ctx.lineWidth = 1.5 * px; ctx.lineCap = 'round';
    for (k = 2; k < trail.length; k += 2) { ctx.strokeStyle = GA.css(GA.colours.ink, 0.8 * k / trail.length); ctx.beginPath(); ctx.moveTo(cx + trail[k - 2] * s, cy - trail[k - 1] * s); ctx.lineTo(cx + trail[k] * s, cy - trail[k + 1] * s); ctx.stroke(); }
    GA.bead(ctx, cx + p.x * s, cy - p.y * s, 5 * px, px);
    // the trap's size: the electrodes are r₀ = 1 mm from the axis (the trap of the 2020 Conangla preset); the particle (100 nm) and its motion are drawn far larger than life
    GA.scaleBar(ctx, w - 14 * px, h - 14 * px, 0.5 * 0.815 * HALF * s, px, '0.5 mm');
    GA.label(ctx, 'particle not to scale', w - 14 * px, h - 34 * px, px, { align: 'right', size: 9.5, colour: GA.css(GA.colours.ink, 0.8) });
    // the time-averaged well along x, tilted or shifted by the cooling force; the thermal spread of the secular motion is the unit
    GA.axes(ctx, 26 * px, h - 26 * px, px, { right: 'x', up: 'y', third: 'z', sense: 'out' });
    if (side) {     // beside the animation: the time-averaged wells along x and y
      var sc = GA.fit(side), sx = sc.ctx, sw = sc.w, sh = sc.h, m = 10 * px, bw = (sw - 3 * m) / 2;
      sx.clearRect(0, 0, sw, sh); sx.fillStyle = GA.css(GA.colours.ground); sx.fillRect(0, 0, sw, sh);
      if (stable) [[bx, p.x, p.slow, 'x'], [by, p.y, p.slowY, 'y']].forEach(function (d, k) {
        var spread = 0.0016 / Math.sqrt(2 * 0.012) / Math.max(0.05, d[0]), force = cool.method === 'none' ? 0 : -cool.G * GAS * (d[2] || 0) / (d[0] * d[0]);
        GA.well(sx, { x: m + k * (bw + m), y: m, w: bw, h: sh - 2 * m }, px, { x: d[1] / spread, mod: 0, push: force / spread, method: cool.method, G: cool.G, title: 'time-averaged well along ' + d[3] });
      });
      else GA.label(sx, 'no time-averaged well: the motion is unstable', sw / 2, sh / 2 + 4 * px, px, { align: 'center', size: 11, colour: GA.css(GA.colours.ink, 0.75) });
    }
    if (!stable) GA.banner(ctx, w, h - 16 * px, px, 'UNSTABLE: ' + (isNaN(bx) && isNaN(by) ? 'x and y' : isNaN(bx) ? 'x' : 'y') + ' outside the stable region');
    GA.warn('paul-warning', stable ? '' : 'At q = ' + state.q.toFixed(3) + ', a = ' + state.a.toFixed(3) + ' the motion along ' + (isNaN(bx) && isNaN(by) ? 'x and y' : isNaN(bx) ? 'x' : 'y') + ' grows without bound (|tr M| > 2 over one rf period): the working point is outside the region bounded by the curves in the diagram below. No cooling rescues it; lower q or bring a back towards zero.');
    GA.scrim(ctx, w, 80 * px);
    lost = Math.max(0, lost - dt);
    GA.label(ctx, lost > 0 ? 'Lost: the particle is put back' : stable ? 'A saddle that flips before the particle can fall' : 'Unstable: the particle is thrown out', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'colour: rf potential · streaks: the field eₓ r eₓ, reversing each half period', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'q = ' + state.q.toFixed(3) + '  ·  a = ' + state.a.toFixed(3) + (stable ? '  ·  secular / rf frequency: ' + (bx / 2).toFixed(3) + ' (x), ' + (by / 2).toFixed(3) + ' (y)' : '  ·  |tr M| > 2'), 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
  }

  // the stability diagram is the working-point chooser; below it, how fast the motion grows against q
  var chart = document.getElementById('paul-chart'), critCanvas = document.getElementById('paul-criterion'), drawMap = null;
  function fastTrace(a, q) {      // tr M by RK4 with plain numbers, for the map (the scene itself uses the finer `trace`)
    var n = 140, h = Math.PI / n, x1 = 1, v1 = 0, x2 = 0, v2 = 1;
    for (var m = 0; m < n; m++) {
      var t = m * h, k0 = -(a - 2 * q * Math.cos(2 * t)), km = -(a - 2 * q * Math.cos(2 * t + h)), k1 = -(a - 2 * q * Math.cos(2 * (t + h)));
      [0, 1].forEach(function (which) {
        var x = which ? x2 : x1, v = which ? v2 : v1;
        var a1 = v, b1 = k0 * x, a2 = v + h / 2 * b1, b2 = km * (x + h / 2 * a1), a3 = v + h / 2 * b2, b3 = km * (x + h / 2 * a2), a4 = v + h * b3, b4 = k1 * (x + h * a3);
        x += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); v += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4);
        if (which) { x2 = x; v2 = v; } else { x1 = x; v1 = v; }
      });
    }
    return x1 + v2;
  }
  function growth(a, q) { var tr = Math.abs(fastTrace(a, q)); return tr <= 2 ? 0 : Math.log(tr / 2 + Math.sqrt(tr * tr / 4 - 1)) / Math.PI; }   // Re of the Floquet exponent, per unit of τ = Ω_rf t / 2
  function drawChart() {
    if (drawMap) drawMap();
    if (!critCanvas) return;
    var qs = [], gx = [], gy = [], top = 0.05;
    for (var q = 0.05; q <= 1.2001; q += 0.005) { qs.push(q); gx.push(growth(state.a, q)); gy.push(growth(-state.a, -q)); top = Math.max(top, gx[gx.length - 1], gy[gy.length - 1]); }
    top = Math.ceil(top * 11) / 10;
    var ticks = [[0, '0']]; for (var v = 0.1; v <= top + 1e-9; v += top > 0.45 ? 0.2 : 0.1) ticks.push([v, v.toFixed(1)]);
    GA.chart(critCanvas, { x: [0.05, 1.2], y: [-0.06 * top, top], yLabel: 'growth rate, Re μ', yTicks: ticks, xTicks: [[0.05, 'q = 0.05'], [0.5, '0.5'], [0.908, '0.908'], [1.2, '1.2']], mark: state.q,
      series: [{ x: qs, y: gx, colour: GA.colours.electric }, { x: qs, y: gy, colour: GA.colours.magnetic }],
      markDots: [[growth(state.a, state.q), GA.colours.electric], [growth(-state.a, -state.q), GA.colours.magnetic]] });
  }
  var traces = {}, traceCount = 0;
  if (chart) drawMap = GA.workingPoint(chart, { set mapDirty(v) { if (v && scene) scene.chartDirty = true; } }, { nx: 82, ny: 56, key: function () { return 'paul'; },
    // the four sliders of the panel: the two fields decide whether the motion is bounded, the gas and the feedback whether it rings
    axes: [
      { key: 'q', bind: 'paul-q', min: 0.05, max: 1.2, label: 'rf strength, q', ticks: [[0.05, '0.05'], [0.5, '0.5'], [0.908, '0.908'], [1.2, '1.2']] },
      { key: 'a', bind: 'paul-a', min: -0.3, max: 0.3, label: 'static field, a', ticks: [[-0.3, '−0.3'], [0, '0'], [0.3, '0.3']] },
      { key: 'gain', slider: 'paul-gain', get: function () { return cool.method === 'none' ? 0 : cool.s; }, set: function (v) { cool.set(cool.method === 'none' ? 'cold' : cool.method, v); }, min: 0, max: 1, label: 'feedback gain', ticks: [[0, 'off'], [0.5, '×9'], [1, '×99']] },
      { key: 'gas', bind: 'paul-pressure', min: -9, max: 1, label: 'gas pressure (mbar)', ticks: [[-9, '10⁻⁹'], [-6, '10⁻⁶'], [-3, '10⁻³'], [0, '1']] }
    ],
    classes: [{ colour: 'electric', alpha: 0.6, name: 'stable, and it rings' }, { colour: 'electric', alpha: 0.22, name: 'stable, but overdamped' }, { colour: 'dim', alpha: 0.45, name: 'bounded along one axis only' }, { colour: 'magnetic', alpha: 0.55, name: 'unstable along both' }],
    verdict: function (o) {
      var q = o.q !== undefined ? o.q : state.q, a = o.a !== undefined ? o.a : state.a, id = q.toFixed(4) + ',' + a.toFixed(4), pairOf = traces[id] || (traces[id] = [fastTrace(a, q), fastTrace(-a, -q)]), tx = pairOf[0], sx = Math.abs(tx) <= 2, sy = Math.abs(pairOf[1]) <= 2;
      if (++traceCount > 40000) { traces = {}; traceCount = 0; }
      if (!(sx && sy)) return sx || sy ? 2 : 3;
      var secular = 0.5 * Math.acos(tx / 2) / Math.PI * 1e3 * D.conangla.f_rf_kHz, s = o.gain !== undefined ? o.gain : (cool.method === 'none' ? -1 : cool.s);
      return secular / (GA.gasRate(Math.pow(10, o.gas !== undefined ? o.gas : gas.logP), (D.conangla && D.conangla.rho) || 2201, 1e-7) * (1 + GA.gain(s))) >= 0.5 ? 0 : 1;
    },
    overlay: function (ctx, X, Y, px) {      // the exact edges of the region for x (first pair) and for y (their mirror images)
      [[D.a_lower, 1, GA.colours.electric], [D.a_upper, 1, GA.colours.electric], [D.a_upper, -1, GA.colours.magnetic], [D.a_lower, -1, GA.colours.magnetic]].forEach(function (c) {
        ctx.beginPath(); var started = false;
        D.q.forEach(function (q, k) { if (D.a_upper[k] < D.a_lower[k]) return; if (started) ctx.lineTo(X(q), Y(c[1] * c[0][k])); else { ctx.moveTo(X(q), Y(c[1] * c[0][k])); started = true; } });
        ctx.strokeStyle = GA.css(c[2]); ctx.lineWidth = 1.6 * px; ctx.stroke();
      });
    } });
  var scene = { canvas: canvas, state: state, draw: draw, chartDirty: true, always: function () { if (scene.chartDirty) { scene.chartDirty = false; drawChart(); } }, onTheme: function () { scene.chartDirty = true; } };
  var showQ = GA.bind('paul-q', function (v) { state.q = v; clearPreset(); sync(); });
  var showA = GA.bind('paul-a', function (v) { state.a = v; clearPreset(); sync(); });
  var clearPreset = GA.presets('paul-presets', 'paul-preset-note', function (d) { state.q = +d.q; state.a = +d.a; sync(); });
  function sync() { showQ(state.q, state.q.toFixed(3)); showA(state.a, state.a.toFixed(3)); if (gas) gas.update(); scene.chartDirty = true; scene.dirty = true; }
  if ('ResizeObserver' in window && chart) new ResizeObserver(function () { scene.chartDirty = true; }).observe(chart);
  scene.tour = function (t) {
    var q = D.conangla.q, a = 0;
    if (t >= 6 && t < 14) q = D.conangla.q + (0.96 - D.conangla.q) * GA.ease((t - 6) / 5);
    if (t >= 14) { q = 0.96 - (0.96 - 0.5) * GA.ease((t - 14) / 2); a = 0.12 * GA.ease((t - 15) / 2); }
    if (q !== state.q || a !== state.a) { state.q = q; state.a = a; sync(); }
  };
  scene.duration = 19.5;
  if (side) scene.also = [side];
  scene.reset = function () { p.x = 0.26; p.y = 0.16; p.vx = p.vy = 0; p.slow = p.slowY = 0; trail.length = 0; tau = 0; lost = 0; };
  gas = GA.pressureControl('paul', scene, { rho: (D.conangla && D.conangla.rho) || 2201, radius: 1e-7, what: 'a silica sphere of 100 nm radius' }, function () { var b = beta(state.a, state.q); return isNaN(b) ? NaN : 0.5 * b * 1e3 * D.conangla.f_rf_kHz; }, 1, 18, function () { scene.chartDirty = true; });
  cool = GA.coolingControls('paul', scene, ['none', 'cold', 'cavity'], function () { scene.chartDirty = true; });
  sync();
  scene.clocks = function () { var b = beta(state.a, state.q), rf = 1e-3 / D.conangla.f_rf_kHz; return [['One rf period', rf, RF, 'rf field']].concat(isNaN(b) ? [] : [['One secular oscillation along x', 2 * rf / b, 2 * RF / b, 'secular motion']]); };
  scene.clockNote = 'The rf field and the particle share one clock, so the micromotion and the secular motion are in their true proportion.';
  GA.register('paul', scene);
})();
