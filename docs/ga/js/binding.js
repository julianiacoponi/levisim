// Scene 9: optical binding (Rieser et al. 2022, Reisenbauer et al. 2024). Two particles a distance d
// apart, each a dipole along y driven with its own optical phase, each in the other's dipole field.
// The fields are the closed form of levisim.ga.coherent_scattering.dipole_field and the forces
// those of levisim.ga.optical_binding, both checked on load against values from numga.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.binding, canvas = document.getElementById('binding-canvas');
  if (!canvas || !D) return;
  var B = 161, N = B * B, HALF = 4.6, K = 2 * Math.PI, raster = new GA.Raster(B, B), flow = new GA.Flow(320, 23), PERIOD = 1.9;
  var state = { d: 2.96, dphi: 0 }, f = null, key = '';
  var X = new Float32Array(N), Y = new Float32Array(N);
  for (var j = 0; j < B; j++) for (var i = 0; i < B; i++) { X[j * B + i] = (i / (B - 1) * 2 - 1) * HALF; Y[j * B + i] = (1 - j / (B - 1) * 2) * HALF; }

  // G(d) = e^{ikd}(k²/d + ik/d² - 1/d³) and its derivative, lengths in wavelengths, 4πε0 divided out
  function green(d) { var c = Math.cos(K * d), s = Math.sin(K * d), ar = K * K / d - 1 / (d * d * d), ai = K / (d * d); return [c * ar - s * ai, s * ar + c * ai]; }
  function slope(d) {
    var c = Math.cos(K * d), s = Math.sin(K * d), ar = K * K / d - 1 / (d * d * d), ai = K / (d * d);
    var br = -K * ai + (-K * K / (d * d) + 3 / (d * d * d * d)), bi = K * ar - 2 * K / (d * d * d);       // ik·a + a'
    return [c * br - s * bi, s * br + c * bi];
  }
  (function () {
    var worst = 0, C = D.check;
    C.d.forEach(function (d, q) { var g = green(d), s = slope(d), scale = Math.abs(C.dG_re[q]) + Math.abs(C.dG_im[q]);
      worst = Math.max(worst, Math.abs(g[0] - C.G_re[q]) / scale, Math.abs(g[1] - C.G_im[q]) / scale, Math.abs(s[0] - C.dG_re[q]) / scale, Math.abs(s[1] - C.dG_im[q]) / scale); });
    canvas.dataset.check = worst < 1e-5 ? 'ok' : 'differs by ' + worst.toExponential(2);
  })();
  function forces(d, dphi) {   // F_1 and F_2 along the line joining the particles, in units of ½|p|²
    var s = slope(d), c = Math.cos(dphi), sn = Math.sin(dphi);
    return [-(c * s[0] + sn * s[1]), c * s[0] - sn * s[1]];
  }

  function fields() {
    var id = state.d.toFixed(3) + '/' + state.dphi.toFixed(4);
    if (f && id === key) return f; key = id;
    f = { W: B, H: B, Hr: new Float32Array(N), Hi: new Float32Array(N), Sx: new Float32Array(N), Sy: new Float32Array(N), scale: 1 };
    var GAIN = 0.07, smax = 0;
    for (var q = 0; q < N; q++) {
      var exr = 0, exi = 0, eyr = 0, eyi = 0, hr = 0, hi = 0;
      for (var b = 0; b < 2; b++) {
        var x = X[q] - (b ? 0.5 : -0.5) * state.d, y = Y[q], r = Math.max(0.09, Math.sqrt(x * x + y * y)), nx = x / r, ny = y / r, ph = K * r + (b ? -0.5 : 0.5) * state.dphi;
        var c = Math.cos(ph), s = Math.sin(ph), k2 = K * K / r, n3 = 1 / (r * r * r), n2 = K / (r * r);
        // E = w [k²/r (p - n(n·p)) + (3n(n·p) - p)(1/r³ - ik/r²)], p along y;  ZH_z = w k²/r (1 - 1/(ikr)) n_x
        var tx = -nx * ny, ty = 1 - ny * ny, mx = 3 * nx * ny, my = 3 * ny * ny - 1;
        var axr = k2 * tx + n3 * mx, axi = -n2 * mx, ayr = k2 * ty + n3 * my, ayi = -n2 * my, hzr = k2 * nx, hzi = k2 * nx / (K * r);
        exr += c * axr - s * axi; exi += s * axr + c * axi; eyr += c * ayr - s * ayi; eyi += s * ayr + c * ayi; hr += c * hzr - s * hzi; hi += s * hzr + c * hzi;
      }
      f.Hr[q] = GAIN * hr; f.Hi[q] = GAIN * hi;
      f.Sx[q] = 0.5 * (eyr * hr + eyi * hi); f.Sy[q] = -0.5 * (exr * hr + exi * hi);     // S = ½ Re(E × ZH*)
      var away = Math.min((X[q] - 0.5 * state.d) * (X[q] - 0.5 * state.d) + Y[q] * Y[q], (X[q] + 0.5 * state.d) * (X[q] + 0.5 * state.d) + Y[q] * Y[q]);
      if (away > 0.6) smax = Math.max(smax, Math.sqrt(f.Sx[q] * f.Sx[q] + f.Sy[q] * f.Sy[q]));
    }
    f.scale = smax; f.F = forces(state.d, state.dphi);
    return f;
  }

  function arrow(ctx, x, y, length, px, colour) {
    if (Math.abs(length) < 2 * px) return;
    var s = length > 0 ? 1 : -1, tip = x + length;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(tip - s * 8 * px, y); ctx.strokeStyle = colour; ctx.lineWidth = 3 * px; ctx.lineCap = 'butt'; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(tip, y); ctx.lineTo(tip - s * 10 * px, y - 6 * px); ctx.lineTo(tip - s * 10 * px, y + 6 * px); ctx.closePath(); ctx.fillStyle = colour; ctx.fill();
  }

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, fl = fields(), P = raster.pixels, phase = 2 * Math.PI * t / PERIOD, cs = Math.cos(phase), sn = Math.sin(phase), q;
    for (q = 0; q < N; q++) { var v = fl.Hr[q] * cs + fl.Hi[q] * sn; v = v / Math.sqrt(1 + v * v); P[q] = GA.diverging[(255.5 + 255.5 * v) | 0]; }
    ctx.clearRect(0, 0, w, h); raster.paint(ctx, 0, 0, w, h);
    flow.draw(ctx, w, h, px, dt, fl, { alpha: 0.8, speed: 0.7, spawn: function () {
      var r = flow.rng, side = r() < 0.5 ? -0.5 : 0.5, rad = (0.2 + 1.6 * r()) * (B - 1) / (2 * HALF), ang = 2 * Math.PI * r();
      return [(B - 1) / 2 + side * state.d * (B - 1) / (2 * HALF) + rad * Math.cos(ang), (B - 1) / 2 + rad * Math.sin(ang)];
    } });
    var s = w / (2 * HALF), cy = h / 2, x1 = w / 2 - 0.5 * state.d * s, x2 = w / 2 + 0.5 * state.d * s;
    // forces on each particle (warm, cool) and on the pair as a whole (ink), to one scale
    var unit = 0.2 * w / 12, F = fl.F, clamp = function (v) { return Math.max(-0.22 * w, Math.min(0.22 * w, v * unit)); };
    arrow(ctx, x1, cy - 26 * px, clamp(F[0]), px, GA.css(GA.colours.electric)); arrow(ctx, x2, cy - 26 * px, clamp(F[1]), px, GA.css(GA.colours.magnetic));
    arrow(ctx, w / 2, cy + 34 * px, clamp(F[0] + F[1]), px, GA.css(GA.colours.ink));
    if (Math.abs(clamp(F[0] + F[1])) > 6 * px) GA.label(ctx, 'net force on the pair', w / 2, cy + 54 * px, px, { align: 'center', size: 10.5 });
    [x1, x2].forEach(function (x, index) {
      ctx.beginPath(); ctx.arc(x, cy, 5.5 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ground, 0.9); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.ink); ctx.lineWidth = 1.4 * px; ctx.stroke();
      var swing = 13 * px * Math.cos(phase - (index ? -0.5 : 0.5) * state.dphi);
      ctx.beginPath(); ctx.moveTo(x, cy - swing); ctx.lineTo(x, cy + swing); ctx.strokeStyle = GA.css(GA.colours.ink); ctx.lineWidth = 2 * px; ctx.stroke();
    });
    GA.axes(ctx, 26 * px, h - 26 * px, px, { right: 'x', up: 'y', third: 'z', sense: 'out' });   // the tweezers travel along z, out of the page
    GA.scrim(ctx, w, 80 * px);
    var net = Math.abs(F[0] + F[1]) > 0.02 * (Math.abs(F[0]) + Math.abs(F[1]) + 1e-9);
    GA.label(ctx, net ? 'Unequal forces: the pair is pushed' : (F[1] - F[0] < 0 ? 'Bound: the particles pull together' : 'The particles push apart'), 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'colour: Z H out of the page · streaks: energy flow · arrows: forces', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'd = ' + state.d.toFixed(2) + ' λ  ·  Δφ = ' + (state.dphi / Math.PI).toFixed(2) + 'π', 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
    var bar = w / (2 * HALF);
    ctx.beginPath(); ctx.moveTo(w - 12 * px - bar, h - 18 * px); ctx.lineTo(w - 12 * px, h - 18 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2 * px; ctx.lineCap = 'butt'; ctx.stroke();
    GA.label(ctx, '\u03bb = 1064 nm', w - 12 * px, h - 24 * px, px, { align: 'right', size: 10.5 });
  }

  var chart = document.getElementById('binding-chart'), chartMax = 0;
  function drawChart() {
    if (!chart) return;
    // scaled to the largest value that any separation and phase reach, so that no curve leaves the plot
    if (!chartMax) { for (var e = 0; e <= 40; e++) for (var dd = 0.7; dd <= 6.001; dd += 0.02) { var G = forces(dd, -Math.PI + e * Math.PI / 20); chartMax = Math.max(chartMax, Math.abs(0.5 * (G[1] - G[0]) * dd), Math.abs(0.5 * (G[0] + G[1]) * dd)); } }
    function squash(v) { return v / chartMax; }
    var ds = [], bind = [], net = [];
    for (var d = 0.7; d <= 6.001; d += 0.02) { var F = forces(d, state.dphi); ds.push(d); bind.push(squash(0.5 * (F[1] - F[0]) * d)); net.push(squash(0.5 * (F[0] + F[1]) * d)); }   // times d, to undo the 1/d fall
    var F0 = forces(state.d, state.dphi);
    GA.chart(chart, { x: [0.7, 6], y: [-1.1, 1.45], yLabel: 'force × d  (scaled to its largest value)', yTicks: [[-1, '−1'], [0, '0'], [1, '+1']], xTicks: [[1, 'd = 1 λ'], [2, '2'], [3, '3'], [4, '4'], [5, '5'], [6, '6 λ']], mark: state.d,
      series: [{ x: ds, y: bind, colour: GA.colours.electric }, { x: ds, y: net, colour: GA.colours.magnetic }],
      markDots: [[squash(0.5 * (F0[1] - F0[0]) * state.d), GA.colours.electric], [squash(0.5 * (F0[0] + F0[1]) * state.d), GA.colours.magnetic]] });
  }
  var scene = { canvas: canvas, state: state, draw: draw, chartDirty: true, always: function () { if (scene.chartDirty) { scene.chartDirty = false; drawChart(); } }, onTheme: function () { scene.chartDirty = true; } };
  var showD = GA.bind('binding-d', function (v) { state.d = v; clearPreset(); sync(); });
  var showPhi = GA.bind('binding-phi', function (v) { state.dphi = v * Math.PI; clearPreset(); sync(); });
  var clearPreset = GA.presets('binding-presets', 'binding-preset-note', function (d) { if (d.d) state.d = +d.d; state.dphi = +d.phi * Math.PI; sync(); });
  function sync() { showD(state.d, state.d.toFixed(2) + ' λ'); showPhi(state.dphi / Math.PI, (state.dphi / Math.PI).toFixed(2) + 'π'); scene.chartDirty = true; scene.dirty = true; }
  if ('ResizeObserver' in window && chart) new ResizeObserver(function () { scene.chartDirty = true; }).observe(chart);
  scene.tour = function (t) {
    var d = 2.96, dphi = 0;
    if (t >= 4 && t < 10) d = 2.96 - 1.4 * Math.sin(Math.PI * (t - 4) / 6);
    if (t >= 10) dphi = Math.PI * Math.sin(2 * Math.PI * (t - 10) / 9);
    if (d !== state.d || dphi !== state.dphi) { state.d = d; state.dphi = dphi; sync(); }
  };
  scene.duration = 19;
  sync();
  GA.register('binding', scene);
})();
