// Scene 11: gravity between two masses. Two equal spheres in harmonic traps a distance L apart
// attract each other; to second order that softens each trap and couples the two positions with
// strength η = 2Gm/(ω²L³) (Krisnanda et al., npj Quantum Inf. 6, 12 (2020)). The motion is one rotor
// of Cl(3, 2) acting on the two-particle phase space (levisim.ga.gravity_entanglement); for equal
// masses in equal states it splits into two normal modes, and the logarithmic negativity has the
// closed form evaluated below, which is checked against the rotor when the page loads.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_GRAVITY, canvas = document.getElementById('gravity-canvas');
  if (!canvas || !D) return;
  var TWO_PI = 2 * Math.PI, K = D.constants, LN10 = Math.LN10;
  var DEFAULTS = { logR: -1.659, material: 'osmium', logW: -1, logX: 0.3222, r: -1.73, logN: -4, logP: -24, logT: 0, logTau: 5.062, mode: 'trapped' };
  var state = { map: 'bath' }; Object.keys(DEFAULTS).forEach(function (k) { state[k] = DEFAULTS[k]; });
  var clock = 0, LOOP = 22;                                  // seconds of animation for one pass through the run
  var rng = GA.random(7), SAMPLES = [];
  for (var s = 0; s < 30; s++) SAMPLES.push([rng.normal(), rng.normal(), rng.normal(), rng.normal(), rng.normal(), rng.normal(), rng.normal(), rng.normal()]);

  // ---- the closed form (levisim.ga.gravity_entanglement.log_negativity) --------------------------
  function mul(A, B) { return [A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3], A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]]; }
  function tr(A) { return [A[0], A[2], A[1], A[3]]; }
  function add(A, B, f) { f = f === undefined ? 1 : f; return [A[0] + f * B[0], A[1] + f * B[1], A[2] + f * B[2], A[3] + f * B[3]]; }
  function sinh(x) { return Math.sinh ? Math.sinh(x) : (Math.exp(x) - Math.exp(-x)) / 2; }
  function log1p(x) { return Math.log1p ? Math.log1p(x) : Math.log(1 + x); }
  // (S - 1, W, det W) of one mode of squared frequency W2 after a time t: S the map of (x, p), W the covariance gained per
  // unit of momentum diffusion. The differences t - sc and t² - s² cancel over a short run and are taken from their series there
  function modeStep(W2, t) {
    var w = Math.sqrt(Math.abs(W2)), X = W2 * t * t, short = Math.abs(X) < 3e-3, s = t, c1 = 0, sc = t;
    if (W2 > 0) { s = Math.sin(w * t) / w; c1 = -2 * Math.pow(Math.sin(w * t / 2), 2); sc = Math.sin(2 * w * t) / (2 * w); }
    if (W2 < 0) { s = sinh(w * t) / w; c1 = 2 * Math.pow(sinh(w * t / 2), 2); sc = sinh(2 * w * t) / (2 * w); }
    var Wxx = short ? Math.pow(t, 3) * (1 / 3 - X / 15 + 2 * X * X / 315 - X * X * X / 2835) : (t - sc) / (2 * W2);
    return { N: [c1, s, -W2 * s, c1], W: [Wxx, s * s / 2, s * s / 2, (t + sc) / 2], det: short ? Math.pow(t, 4) * (1 / 12 - X / 90 + X * X / 1260 - X * X * X / 28350) : (t * t - s * s) / (4 * W2) };
  }
  // S_apart - S_together without cancellation at small η
  function difference(eta, t, released) {
    if (released) { var k = Math.sqrt(2 * eta), x = k * t, shc = Math.abs(x) < 1e-2 ? x * x / 6 + x * x * x * x / 120 : sinh(x) / x - 1, c1 = 2 * Math.pow(sinh(x / 2), 2); return [c1, t * shc, k * sinh(x), c1]; }
    var root = Math.sqrt(1 - 2 * eta), lag = 2 * eta / (1 + root), th = t * root, half = Math.sin(lag * t / 2);
    var dcos = 2 * Math.sin((t + th) / 2) * half, dsin = -2 * Math.cos((t + th) / 2) * half;
    return [dcos, dsin + lag / root * Math.sin(th), -dsin + lag * Math.sin(th), dcos];
  }
  // The two normal modes in the frame that follows the common one, with x multiplied by exp(r) and p divided by it (r > 0
  // squeezes the position): N = S_common⁻¹ S_relative - 1, the heating of each mode (Wc, Wr) in the same frame, and what it
  // adds to the determinant of each mode's state (p, q), which no frame changes. o = { eta, r, n, heating, released }
  function frame(o, t) {
    var sq = Math.exp(-2 * o.r), c = modeStep(o.released ? 0 : 1, t), rel = modeStep(o.released ? -2 * o.eta : 1 - 2 * o.eta, t), E = difference(o.eta, t, o.released);
    var inv = [1 + c.N[3], -c.N[1], -c.N[2], 1 + c.N[0]], N = mul(inv, E), root = Math.sqrt(sq), T = [inv[0] / root, inv[1] / root, inv[2] * root, inv[3] * root];
    function carry(W) { var M = mul(mul(T, W), tr(T)); return [o.heating * M[0], o.heating * M[1], o.heating * M[2], o.heating * M[3]]; }
    function gain(mode) { return o.heating * (o.n + 0.5) * (mode.W[0] / sq + mode.W[3] * sq) + o.heating * o.heating * mode.det; }
    return { N: [N[0], N[1] / sq, N[2] * sq, N[3]], Wc: carry(c.W), Wr: carry(rel.W), p: gain(c), q: gain(rel) };
  }
  // E_N in nats, and 2ν = exp(-E_N) of the partial transpose (1 = the vacuum's, more: not entangled)
  function negativity(o, t) {
    var f = frame(o, t), N = f.N, Wc = f.Wc, Wr = f.Wr, p = f.p, q = f.q, v = o.n + 0.5;
    var A11 = -v * (2 * N[0] + N[0] * N[0] + N[1] * N[1]), A22 = -v * (2 * N[3] + N[2] * N[2] + N[3] * N[3]), A12 = -v * (N[1] + N[2] + N[0] * N[2] + N[1] * N[3]);
    var detA = -v * v * (Math.pow(N[0] - N[3], 2) + Math.pow(N[1] + N[2], 2));
    var B11 = Wc[0] - Wr[0], B22 = Wc[3] - Wr[3], B12 = Wc[1] - Wr[1], delta = detA + B11 * B22 - B12 * B12 + A11 * B22 + A22 * B11 - 2 * A12 * B12;
    var disc = Math.max(0, Math.pow(p - q, 2) - 2 * (p + q) * delta + delta * delta - 4 * v * v * delta), a = 4 * o.n * (o.n + 1);
    // the smaller root 4ν² from the larger one and the product of the two: as a difference it would be lost in rounding at strong squeezing
    var E = 0.5 * (log1p(a + 2 * (p + q - delta) + 2 * Math.sqrt(disc)) - log1p(a + 4 * p) - log1p(a + 4 * q));
    return { EN: Math.max(0, E), twoNu: Math.exp(-E) };
  }
  // the widest that each mass gets up to the time t, in units of √(ħ/2mω): in a trap the long axis of its state turns into the
  // position; a released pair flies apart, freely when moving together and pushed on by gravity when moving apart
  function widest(o, t) {
    if (!o.released) return Math.sqrt(2 * o.n + 1) * Math.exp(Math.abs(o.r));
    var N = modeStep(-2 * o.eta, t).N;
    return Math.sqrt((2 * o.n + 1) * ((1 + Math.pow(1 + N[0], 2)) * Math.exp(-2 * o.r) + (t * t + N[1] * N[1]) * Math.exp(2 * o.r)) / 2);
  }
  // the largest E_N over the run, from `count` times spread over it
  function largest(o, wtMax, count) { var best = 0; for (var k = 1; k <= count; k++) { var e = negativity(o, wtMax * k / count).EN; if (e > best) best = e; } return best; }

  // on load: the closed form against the rotor sandwich of levisim.ga (and levisim's MultiTrap, in the tests)
  (function () {
    var worst = 0;
    D.checks.forEach(function (c) { var got = negativity({ eta: c.eta, r: c.r, n: c.n, heating: c.heating, released: c.released }, c.wt).EN; worst = Math.max(worst, Math.abs(got - c.EN) / Math.max(c.EN, 1e-12)); });
    canvas.dataset.check = worst < 1e-5 ? 'ok' : 'differs by ' + worst.toExponential(1);
  })();

  // ---- the physical set-up from the sliders ------------------------------------------------------
  function setup(over) {
    var v = {}; Object.keys(DEFAULTS).forEach(function (k) { v[k] = over && over[k] !== undefined ? over[k] : state[k]; });
    var mat = D.materials[v.material], R = Math.pow(10, v.logR), w = Math.pow(10, v.logW), x = Math.pow(10, v.logX), L = x * R, m = mat.rho * 4 / 3 * Math.PI * R * R * R;
    var P = v.logP <= -23.99 ? 0 : Math.pow(10, v.logP), T = Math.pow(10, v.logT), released = v.mode === 'released', n = v.logN <= -3.999 ? 0 : Math.pow(10, v.logN);
    var gasHz = D.gas.k_Hz_kg_per_m2_mbar * P / (mat.rho * R) * Math.sqrt(D.gas.temperature_K / T), Gamma = TWO_PI * gasHz;
    var eta = 2 * K.G * m / (w * w * L * L * L), zpf = Math.sqrt(K.hbar / (2 * m * w));
    // nothing holds released masses apart: from rest at a distance L they fall until they touch at 2R, and the run ends there
    var touch = released ? (Math.acos(Math.sqrt(2 / x)) + Math.sqrt(2 / x * (1 - 2 / x))) / (Math.sqrt(2 * eta) * w) : Infinity, tau = Math.min(Math.pow(10, v.logTau), touch);
    // the kicks of the gas act as momentum diffusion only while the mass is spread over less than the thermal wavelength
    // of the molecules; a wider state cannot lose coherence faster than they arrive, and the rate is cut off for the widest spread of the run
    var spread = zpf * widest({ eta: eta, r: v.r, n: n, released: released }, w * tau), wavelength = TWO_PI * K.hbar / Math.sqrt(TWO_PI * D.gas.molecule_kg * K.kB * T), cut = 1 / (1 + Math.pow(spread / wavelength, 2));
    return { v: v, mat: mat, R: R, w: w, x: x, L: L, m: m, P: P, T: T, tau: tau, touch: touch, n: n, r: v.r, eta: eta, zpf: zpf, Gamma: Gamma, gasHz: gasHz, spread: spread, wavelength: wavelength, cut: cut,
      nth: K.kB * T / (K.hbar * w), heating: 2 * (Gamma / w) * K.kB * T / (K.hbar * w) * cut, released: released, wtMax: w * tau,
      model: function (heated) { return { eta: this.eta, r: this.r, n: this.n, heating: heated === false ? 0 : this.heating, released: this.released }; } };
  }
  // the coupling stiffness of the other forces, relative to gravity's 2Gm²/L³
  function coulombRatio(u) { return K.e * K.e / (4 * Math.PI * K.eps0 * K.G * u.m * u.m); }
  function casimirRatio(u, x) {
    var L = x * u.R, gravity = 2 * K.G * u.m * u.m / (L * L * L);
    if (x < 2.5) { var gap = L - 2 * u.R; return u.mat.plate_factor * Math.pow(Math.PI, 3) * K.hbar * K.c * u.R / (240 * Math.pow(gap, 4)) / gravity; }
    // a perfect mirror also answers the magnetic field (α_M = -R³/2), which raises Casimir and Polder's 23 to 143/4
    if (x > 6) { var alpha = Math.pow(u.R, 3) * u.mat.polarisability_factor; return 56 * (u.mat.mirror ? 143 / 4 : 23) * K.hbar * K.c / (4 * Math.PI) * alpha * alpha / Math.pow(L, 9) / gravity; }
    return null;
  }

  // ---- formatting --------------------------------------------------------------------------------
  var SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  function pow10(e) { return '10' + String(e).replace('-', '⁻').replace(/\d/g, function (d) { return SUP[+d]; }); }
  function sci(v, digits) {
    if (!(v > 0)) return '0'; var e = Math.floor(Math.log(v) / LN10 + 1e-12), mant = v / Math.pow(10, e);
    if (e >= -2 && e <= 3) return String(parseFloat(v.toPrecision(digits || 3)));
    return mant.toFixed((digits || 3) - 1) + '×' + pow10(e);
  }
  function unit(v, base, steps) { for (var k = 0; k < steps.length; k++) if (v >= steps[k][0]) return sci(v / steps[k][0]) + ' ' + steps[k][1]; return sci(v) + ' ' + base; }
  function lengthText(v) { return unit(v, 'm', [[1, 'm'], [1e-2, 'cm'], [1e-3, 'mm'], [1e-6, 'μm'], [1e-9, 'nm'], [1e-12, 'pm'], [1e-15, 'fm']]); }
  function massText(v) { return unit(v, 'kg', [[1, 'kg'], [1e-3, 'g'], [1e-6, 'mg'], [1e-9, 'μg'], [1e-12, 'ng'], [1e-15, 'pg'], [1e-18, 'fg']]); }
  function timeText(v) { return v >= 3.156e7 ? sci(v / 3.156e7) + ' years' : v >= 86400 ? sci(v / 86400) + ' days' : v >= 3600 ? sci(v / 3600) + ' h' : v >= 60 ? sci(v / 60) + ' min' : unit(v, 's', [[1, 's'], [1e-3, 'ms'], [1e-6, 'μs'], [1e-9, 'ns']]); }
  function frequencyText(w) { return 'ω = ' + sci(w) + ' s⁻¹ (ω/2π = ' + GA.rateText(w / TWO_PI) + ')'; }

  // ---- the state to draw: the two normal modes in the frame that follows the common motion --------
  // Positions are multiplied by exp(r) and momenta divided by it, so that the starting state is a circle.
  function picture(u, t) {
    var f = frame(u.model(), t), v = u.n + 0.5, M = add([1, 0, 0, 1], f.N);
    var plus = add([v, 0, 0, v], f.Wc), minus = add(mul(M, tr(M)).map(function (z) { return v * z; }), f.Wr);
    return { M: M, plus: plus, minus: minus, A: add(plus, minus).map(function (z) { return z / 2; }), C: add(plus, minus, -1).map(function (z) { return z / 2; }), v: v, heat: [f.Wc[0], 0, 0, f.Wc[3]] };
  }
  // Spreads range over many decades, so the planes are drawn with a compressed radius: true out to the
  // vacuum's circle (u = 1) and logarithmic far beyond it.
  var WARP = 1.5, WARP_NORM = Math.log(WARP + Math.sqrt(WARP * WARP + 1));
  function warp(u) { var z = WARP * u; return Math.log(z + Math.sqrt(z * z + 1)) / WARP_NORM; }
  function reach(S) { var half = (S[0] + S[3]) / 2, d = Math.sqrt(Math.pow((S[0] - S[3]) / 2, 2) + S[1] * S[1]); return Math.sqrt((half + d) / 0.5); }   // the long axis of the 1σ ellipse, in units of the vacuum's
  function outline(S) {                                                  // points (x, p) on the 1σ ellipse of a 2×2 covariance
    var half = (S[0] + S[3]) / 2, d = Math.sqrt(Math.pow((S[0] - S[3]) / 2, 2) + S[1] * S[1]), l1 = Math.sqrt(half + d), l2 = Math.sqrt(Math.max(1e-300, half - d)), ang = 0.5 * Math.atan2(2 * S[1], S[0] - S[3]), ca = Math.cos(ang), sa = Math.sin(ang), pts = [];
    for (var k = 0; k < 96; k++) { var a = TWO_PI * k / 96, ex = l1 * Math.cos(a), ey = l2 * Math.sin(a); pts.push([ex * ca - ey * sa, ex * sa + ey * ca]); }
    return pts;
  }
  // a point (x, p) of a phase plane to the page: centre (cx, cy), vacuum radius `unit` pixels, p squashed by `squash`
  function place(cx, cy, unit, squash, X, P) { var u = Math.sqrt((X * X + P * P) / 0.5); if (!(u > 0)) return [cx, cy]; var f = warp(u) * unit / (u * Math.sqrt(0.5)); return [cx + f * X, cy - f * squash * P]; }
  function legend(target, items) {                                       // coloured dots with their names along the top of a plot
    var c = GA.fit(target), ctx = c.ctx, px = c.px, x = 52 * px;
    items.forEach(function (item) { ctx.beginPath(); ctx.arc(x, 16 * px, 3.6 * px, 0, TWO_PI); ctx.fillStyle = GA.css(item[0]); ctx.fill(); GA.label(ctx, item[1], x + 7 * px, 20 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.8) }); x += ctx.measureText(item[1]).width + 22 * px; });
  }

  // ---- the run: E_N against time, worked out again when a setting changes --------------------------
  var run = { key: '', x: [], hot: [], cold: [], top: 1e-30, best: 0, bestCold: 0 };
  function buildRun(u) {
    var key = JSON.stringify(u.v); if (run.key === key) return; run.key = key;
    var n = 240, sub = 6, o = u.model(), cold = u.model(false); run.x = []; run.hot = []; run.cold = []; run.best = 0; run.bestCold = 0;
    for (var k = 0; k <= n; k++) {
      var hi = 0, hiCold = 0;
      for (var j = 0; j < sub; j++) { var t = u.wtMax * Math.max(0, (k - 0.5 + (j + 0.5) / sub)) / n; if (t > u.wtMax) break; hi = Math.max(hi, negativity(o, t).EN); hiCold = Math.max(hiCold, negativity(cold, t).EN); }
      run.x.push(k / n); run.hot.push(hi); run.cold.push(hiCold); run.best = Math.max(run.best, hi); run.bestCold = Math.max(run.bestCold, hiCold);
    }
    run.top = Math.max(run.bestCold, run.best, 1e-300);
  }
  function warningText(u) {
    if (u.tau > 0.3 * u.touch) return 'Nothing holds the released masses apart: they fall towards each other and touch after ' + timeText(u.touch) + (u.tau < u.touch ? '' : ', where this run ends') + '. The model expands gravity about the starting distance and holds only well before that.';
    if (u.spread > 0.1 * (u.L - 2 * u.R)) return 'Each mass is spread over up to ' + lengthText(u.spread) + ' in this run, which is not small beside the gap of ' + lengthText(u.L - 2 * u.R) + ' between the spheres. The model keeps gravity to second order in the displacements and no longer holds here.';
    if (run.bestCold > 0 && run.best === 0) return 'The gas heats the masses faster than gravity entangles them: with this bath there is no entanglement at any time in the run.';
    if (run.bestCold > 0 && run.best < 0.5 * run.bestCold) return 'Heating by the gas removes more than half of the entanglement that gravity alone would give in this run.';
    return '';
  }

  // ---- the main picture ----------------------------------------------------------------------------
  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px * Math.min(1, w / c.px / 340), u = setup(), k, q;      // on a small canvas the lettering shrinks with it
    buildRun(u);
    clock = (clock + dt / LOOP) % 1;
    var now = u.wtMax * clock, pic = picture(u, now), verdict = negativity(u.model(), now), EN = verdict.EN;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);

    // real space: the two spheres to scale with the distance between their centres, and their traps
    var ry = 0.29 * h, near = Math.min(1, Math.log(u.x / 2.1) / LN10 / 1.5), half = (0.163 + 0.11 * near) * w, xa = w / 2 - half, xb = w / 2 + half, trueR = 2 * half / u.x, beadR = Math.max(4.5 * px, trueR), toScale = beadR === trueR;
    var kind = { silica: 'glass', diamond: 'diamond', gold: 'gold', osmium: 'osmium' }[state.material];
    for (k = -3; k <= 3; k++) {                                         // the field between them: threads that shimmer
      ctx.beginPath(); ctx.moveTo(xa, ry); ctx.quadraticCurveTo(w / 2, ry + k * 0.035 * h, xb, ry);
      ctx.strokeStyle = GA.css(GA.colours.magnetic, 0.2 + 0.12 * Math.sin(TWO_PI * (t / 2.6 + k / 7))); ctx.lineWidth = 1 * px; ctx.setLineDash([2 * px, 5 * px]); ctx.lineDashOffset = -t * 14 * px * (k % 2 ? 1 : -1); ctx.stroke();
    }
    ctx.setLineDash([]);
    [xa, xb].forEach(function (x0, which) {
      if (!u.released) { var wide = beadR + 0.07 * w, foot = ry + beadR + 2 * px; ctx.beginPath(); for (q = -30; q <= 30; q++) { var X = x0 + q / 30 * wide, Y = foot - 0.075 * h * q * q / 900; if (q === -30) ctx.moveTo(X, Y); else ctx.lineTo(X, Y); } ctx.strokeStyle = GA.css(GA.colours.ink, 0.45); ctx.lineWidth = 1.3 * px; ctx.stroke(); }
      GA.bead(ctx, x0, ry, beadR, px, kind);
      GA.label(ctx, which ? 'B' : 'A', x0, ry + beadR + 17 * px, px, { align: 'center', size: 11.5, weight: 600 });
    });
    var rule = ry - beadR - 10 * px;
    ctx.beginPath(); ctx.moveTo(xa, rule); ctx.lineTo(xb, rule); [xa, xb].forEach(function (x0) { ctx.moveTo(x0, rule - 4 * px); ctx.lineTo(x0, rule + 4 * px); });
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 1.6 * px; ctx.stroke();
    GA.label(ctx, 'L = ' + lengthText(u.L) + '  ·  R = ' + lengthText(u.R) + (toScale ? '' : ' (spheres drawn larger)'), w / 2, rule - 7 * px, px, { align: 'center', size: 10.5 });
    GA.axes(ctx, 24 * px, ry + 0.1 * h, px, { right: 'x', up: 'y', third: 'z', sense: 'out', length: 16 });

    // the two phase planes, tilted, with the camera swaying a little
    var SE = 0.46 + 0.05 * Math.sin(TWO_PI * t / 17), Rd = 0.17 * w, cyD = 0.655 * h, lift = 0.012 * h * Math.sin(TWO_PI * t / 23);
    var centres = [[0.265 * w, cyD + 0.018 * h + lift], [0.735 * w, cyD - 0.018 * h - lift]];
    var spin = u.released ? 0 : TWO_PI * t / 11, cs = Math.cos(spin), sn = Math.sin(spin);   // the turning of the traps, shown slowed: the same turn of both planes changes nothing between them
    var fit = Math.min(1, 1.25 / warp(2.2 * reach(pic.A))), unit = Rd * fit;
    function onDisc(d, X, Pm) { return place(centres[d][0], centres[d][1], unit, SE, X * cs + Pm * sn, -X * sn + Pm * cs); }
    // partner samples: one draw of the joint state, shown as a dot on each plane
    var root = Math.sqrt(pic.v), hx = Math.sqrt(Math.max(0, pic.heat[0])), hp = Math.sqrt(Math.max(0, pic.heat[3]));
    var dots = SAMPLES.map(function (z) {
      var plus = [root * z[0] + hx * z[4], root * z[1] + hp * z[5]], m0 = [root * z[2], root * z[3]], minus = [pic.M[0] * m0[0] + pic.M[1] * m0[1] + hx * z[6], pic.M[2] * m0[0] + pic.M[3] * m0[1] + hp * z[7]];
      return [onDisc(0, (plus[0] + minus[0]) / Math.SQRT2, (plus[1] + minus[1]) / Math.SQRT2), onDisc(1, (plus[0] - minus[0]) / Math.SQRT2, (plus[1] - minus[1]) / Math.SQRT2)];
    });
    var corr = Math.sqrt(pic.C[0] * pic.C[0] + pic.C[3] * pic.C[3] + 2 * pic.C[1] * pic.C[1]) / Math.sqrt(pic.A[0] * pic.A[0] + pic.A[3] * pic.A[3] + 2 * pic.A[1] * pic.A[1]);
    var glow = Math.min(1, corr * 1.4), knot = EN / (EN + 0.35), crest = cyD - 1.3 * Rd * SE - 0.085 * h;
    // every strand leaves a dot on A, gathers with the others over the middle, and lands on the partner dot on B
    function strand(k2) { var a = dots[k2][0], b = dots[k2][1], y = crest + ((k2 * 29) % 13 - 6) * 0.0045 * h, dx = (0.05 + ((k2 * 17) % 7) * 0.006) * w; return [a, [w / 2 - dx, y - 0.03 * h], [w / 2 + dx, y - 0.03 * h], b]; }
    function trace(s) { ctx.beginPath(); ctx.moveTo(s[0][0], s[0][1]); ctx.bezierCurveTo(s[1][0], s[1][1], s[2][0], s[2][1], s[3][0], s[3][1]); }
    function at(s, f) { var g = 1 - f; return [g * g * g * s[0][0] + 3 * g * g * f * s[1][0] + 3 * g * f * f * s[2][0] + f * f * f * s[3][0], g * g * g * s[0][1] + 3 * g * g * f * s[1][1] + 3 * g * f * f * s[2][1] + f * f * f * s[3][1]]; }
    function discBase(d) {
      ctx.beginPath(); ctx.ellipse(centres[d][0], centres[d][1], 1.3 * Rd, 1.3 * Rd * SE, 0, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink, 0.07); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.ink, 0.32); ctx.lineWidth = 1 * px; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(centres[d][0] - 1.3 * Rd, centres[d][1]); ctx.lineTo(centres[d][0] + 1.3 * Rd, centres[d][1]); ctx.moveTo(centres[d][0], centres[d][1] - 1.3 * Rd * SE); ctx.lineTo(centres[d][0], centres[d][1] + 1.3 * Rd * SE); ctx.strokeStyle = GA.css(GA.colours.ink, 0.14); ctx.stroke();
    }
    discBase(0); discBase(1);
    [0, 1].forEach(function (d) {
      // the vacuum's circle, and the state of this particle on its own
      ctx.setLineDash([3 * px, 4 * px]); ctx.beginPath(); ctx.ellipse(centres[d][0], centres[d][1], unit, unit * SE, 0, 0, TWO_PI); ctx.strokeStyle = GA.css(GA.colours.ink, 0.5); ctx.lineWidth = 1 * px; ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); outline(pic.A).forEach(function (pt, k2) { var p = onDisc(d, pt[0], pt[1]); if (k2) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.closePath();
      ctx.fillStyle = GA.css(GA.colours.electric, 0.16); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.electric); ctx.lineWidth = 1.9 * px; ctx.stroke();
      GA.label(ctx, d ? 'x_B' : 'x_A', centres[d][0] + (d ? -1 : 1) * (1.3 * Rd + 3 * px), centres[d][1] + (d ? -5 : 13) * px, px, { size: 10.5, align: d ? 'left' : 'right' });
      GA.label(ctx, d ? 'p_B' : 'p_A', centres[d][0] + 5 * px, centres[d][1] + 1.3 * Rd * SE - 4 * px, px, { size: 10.5 });
      GA.label(ctx, 'phase plane of ' + (d ? 'B' : 'A'), centres[d][0], centres[d][1] + 1.3 * Rd * SE + 15 * px, px, { align: 'center', size: 10.5, colour: GA.css(GA.colours.ink, 0.7) });
    });
    // the ribbon: a faint thread for every pair, and beads of light that run along it. On two strands in three the
    // light crosses from one plane to the other (exchange); on the third it leaves the middle for both planes at once (pairs).
    ctx.lineCap = 'round';
    for (k = 0; k < dots.length; k++) {
      var s4 = strand(k), outward = k % 3 === 0, tint = knot > 0.02 && k % 2 ? GA.colours.electric : GA.colours.magnetic, speed = 0.11 + 0.05 * ((k * 37) % 10) / 10, phase = (k * 0.618) % 1;
      trace(s4); ctx.strokeStyle = GA.css(GA.colours.magnetic, 0.1 + 0.22 * glow); ctx.lineWidth = (0.7 + 0.9 * glow) * px; ctx.stroke();
      for (var bead = 0; bead < 3; bead++) {
        var f0 = (t * speed + phase + bead / 3) % 1, tails = outward ? [0.5 + f0 / 2, 0.5 - f0 / 2] : [k % 2 ? f0 : 1 - f0], fade = Math.sin(Math.PI * f0);
        tails.forEach(function (f) {
          for (var seg = 0; seg < 5; seg++) { var back = outward ? (f > 0.5 ? -1 : 1) : (k % 2 ? -1 : 1), p0 = at(s4, Math.max(0, Math.min(1, f + back * 0.014 * seg))), p1 = at(s4, Math.max(0, Math.min(1, f + back * 0.014 * (seg + 1))));
            ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.strokeStyle = GA.css(tint, (0.25 + 0.7 * Math.max(glow, knot)) * fade * (1 - seg / 5)); ctx.lineWidth = (2.4 - 0.3 * seg) * px; ctx.stroke(); }
        });
      }
    }
    ctx.lineCap = 'butt';
    dots.forEach(function (pair, k2) { pair.forEach(function (p) { ctx.beginPath(); ctx.arc(p[0], p[1], (k2 % 2 ? 1.7 : 2.2) * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink, 0.85); ctx.fill(); }); });

    // foot: E_N over the run with the present time, and the mirror test as two circles
    var left = 14 * px, right = w - 92 * px, base = h - 30 * px, tall = 0.085 * h, top = run.top;
    ctx.beginPath(); ctx.moveTo(left, base); ctx.lineTo(right, base); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.stroke();
    [[run.cold, GA.colours.ink, 0.4, 1.1], [run.hot, GA.colours.electric, 1, 1.8]].forEach(function (line) {
      ctx.beginPath(); line[0].forEach(function (e, k2) { var X = left + run.x[k2] * (right - left), Y = base - e / top * tall; if (k2) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); });
      ctx.strokeStyle = GA.css(line[1], line[2]); ctx.lineWidth = line[3] * px; ctx.lineJoin = 'round'; ctx.stroke();
    });
    var mx = left + clock * (right - left);
    ctx.beginPath(); ctx.moveTo(mx, base); ctx.lineTo(mx, base - tall - 4 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.8); ctx.lineWidth = 1.2 * px; ctx.stroke();
    ctx.beginPath(); ctx.arc(mx, base - Math.min(1, EN / top) * tall, 3.4 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink); ctx.fill();
    GA.label(ctx, 'entanglement E_N = ' + (EN > 0 ? sci(EN) : '0') + '  ·  t = ' + timeText(now / u.w) + ' of ' + timeText(u.tau), left, h - 10 * px, px, { size: 10.5, colour: GA.css(GA.colours.electric) });
    var gx = w - 46 * px, gy = base - tall / 2 - 2 * px, gr = 0.42 * tall + 6 * px, twoNu = verdict.twoNu;
    ctx.setLineDash([3 * px, 3 * px]); ctx.beginPath(); ctx.arc(gx, gy, gr, 0, TWO_PI); ctx.strokeStyle = GA.css(GA.colours.ink, 0.7); ctx.lineWidth = 1.1 * px; ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(gx, gy, gr * Math.min(1.25, Math.sqrt(twoNu)), 0, TWO_PI); ctx.fillStyle = GA.css(EN > 0 ? GA.colours.electric : GA.colours.dim, 0.5); ctx.fill(); ctx.strokeStyle = GA.css(EN > 0 ? GA.colours.electric : GA.colours.dim); ctx.lineWidth = 1.6 * px; ctx.stroke();
    GA.label(ctx, 'mirror test', gx, h - 10 * px, px, { align: 'center', size: 10, colour: GA.css(GA.colours.ink, 0.75) });

    var warn = warningText(u); GA.warn('gravity-warning', warn);
    GA.scrim(ctx, w, 80 * px);
    GA.label(ctx, EN > 0 ? 'Entangled by gravity' : run.best > 0 ? 'Not entangled at this moment' : 'Not entangled', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'dots joined by a strand: one draw of the pair · dashed: the vacuum', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'η = ' + sci(u.eta) + '  ·  ' + massText(u.m) + ' of ' + state.material + ' each  ·  ' + (u.released ? 'released' : 'trapped') , 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
    if (warn) GA.banner(ctx, w, 0.455 * h, px, warn.indexOf('heats') >= 0 || warn.indexOf('Heating') >= 0 ? 'The gas wins' : 'Beyond the model');
    drawMirror(u, pic, verdict, now);
  }

  // ---- the mirror test, step by step ---------------------------------------------------------------
  var mirror = document.getElementById('gravity-mirror');
  function drawMirror(u, pic, verdict, now) {
    if (!mirror || !mirror.offsetParent) return;
    var c = GA.fit(mirror), ctx = c.ctx, w = c.w, h = c.h, px = c.px, EN = verdict.EN, twoNu = verdict.twoNu;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);
    var cy = 0.42 * h, R = Math.min(0.1 * w, 0.19 * h), cols = [0.17 * w, 0.5 * w, 0.83 * w];
    var hybridA = [pic.plus[0], 0, 0, pic.minus[3]], hybridB = [pic.minus[0], 0, 0, pic.plus[3]];
    var fit = Math.min(1, 1.3 / warp(Math.max(reach(pic.plus), reach(pic.minus), reach(hybridA), reach(hybridB)))), unit = R * fit;
    function frame2(cx, title, xl, pl) {
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.15); ctx.lineWidth = 1 * px; ctx.beginPath(); ctx.moveTo(cx - 1.4 * R, cy); ctx.lineTo(cx + 1.4 * R, cy); ctx.moveTo(cx, cy - 1.4 * R); ctx.lineTo(cx, cy + 1.4 * R); ctx.stroke();
      ctx.setLineDash([3 * px, 4 * px]); ctx.beginPath(); ctx.arc(cx, cy, unit, 0, TWO_PI); ctx.strokeStyle = GA.css(GA.colours.ink, 0.55); ctx.stroke(); ctx.setLineDash([]);
      GA.label(ctx, title, cx, 16 * px, px, { align: 'center', size: 11, weight: 600 });
      GA.label(ctx, xl, cx + 1.4 * R, cy + 12 * px, px, { align: 'right', size: 9.5, colour: GA.css(GA.colours.dim) }); GA.label(ctx, pl, cx + 4 * px, cy - 1.4 * R + 8 * px, px, { size: 9.5, colour: GA.css(GA.colours.dim) });
    }
    function oval(cx, S, colour) { ctx.beginPath(); outline(S).forEach(function (pt, k) { var p = place(cx, cy, unit, 1, pt[0], pt[1]); if (k) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.closePath(); ctx.fillStyle = GA.css(colour, 0.14); ctx.fill(); ctx.strokeStyle = GA.css(colour); ctx.lineWidth = 1.9 * px; ctx.stroke(); }
    frame2(cols[0], '1 · the state', 'x', 'p'); oval(cols[0], pic.plus, GA.colours.electric); oval(cols[0], pic.minus, GA.colours.magnetic);
    frame2(cols[1], '2 · after the mirror', 'x', 'p of the other'); oval(cols[1], hybridA, GA.colours.electric); oval(cols[1], hybridB, GA.colours.magnetic);
    // between 1 and 2: the mirror
    var mxm = (cols[0] + cols[1]) / 2, g = ctx.createLinearGradient(mxm - 5 * px, 0, mxm + 5 * px, 0); g.addColorStop(0, GA.css(GA.colours.ink, 0)); g.addColorStop(0.5, GA.css(GA.colours.ink, 0.55)); g.addColorStop(1, GA.css(GA.colours.ink, 0));
    ctx.fillStyle = g; ctx.fillRect(mxm - 5 * px, cy - 1.2 * R, 10 * px, 2.4 * R);
    // 3: the verdict
    GA.label(ctx, '3 · allowed?', cols[2], 16 * px, px, { align: 'center', size: 11, weight: 600 });
    GA.label(ctx, 'smallest area ÷ vacuum', cols[2], cy - 1.4 * R + 8 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) });
    ctx.setLineDash([3 * px, 4 * px]); ctx.beginPath(); ctx.arc(cols[2], cy, R, 0, TWO_PI); ctx.strokeStyle = GA.css(GA.colours.ink, 0.7); ctx.lineWidth = 1.2 * px; ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(cols[2], cy, R * Math.min(1.3, Math.sqrt(twoNu)), 0, TWO_PI); ctx.fillStyle = GA.css(EN > 0 ? GA.colours.electric : GA.colours.dim, 0.45); ctx.fill(); ctx.strokeStyle = GA.css(EN > 0 ? GA.colours.electric : GA.colours.dim); ctx.lineWidth = 2 * px; ctx.stroke();
    var below = cy + 1.4 * R + 13 * px;
    GA.label(ctx, EN > 0 ? (EN > 0.01 ? sci(twoNu, 2) : '1 − ' + sci(-(Math.expm1 ? Math.expm1(-EN) : Math.exp(-EN) - 1), 2)) : twoNu > 1.0005 ? twoNu.toPrecision(4) : '1', cols[2], below, px, { align: 'center', size: 10.5, weight: 600 });
    GA.label(ctx, EN > 0 ? 'smaller: entangled' : 'not smaller: not entangled', cols[2], below + 13 * px, px, { align: 'center', size: 10, colour: GA.css(EN > 0 ? GA.colours.electric : GA.colours.dim) });
    GA.label(ctx, 'moving together', cols[0], below, px, { align: 'center', size: 10, colour: GA.css(GA.colours.electric) }); GA.label(ctx, 'moving apart', cols[0], below + 13 * px, px, { align: 'center', size: 10, colour: GA.css(GA.colours.magnetic) });
    GA.label(ctx, 'x together, p apart', cols[1], below, px, { align: 'center', size: 10, colour: GA.css(GA.colours.electric) }); GA.label(ctx, 'x apart, p together', cols[1], below + 13 * px, px, { align: 'center', size: 10, colour: GA.css(GA.colours.magnetic) });
    // how far below the vacuum, on a logarithmic ruler
    var left = 16 * px, right = w - 16 * px, y = h - 26 * px, lo = -26, hi = 1;
    function X(v) { return left + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (right - left); }
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.strokeStyle = GA.css(GA.colours.ink, 0.4); ctx.lineWidth = 1 * px; ctx.stroke();
    for (var e = -24; e <= 0; e += 4) { ctx.beginPath(); ctx.moveTo(X(e), y - 3 * px); ctx.lineTo(X(e), y + 3 * px); ctx.stroke(); GA.label(ctx, e ? pow10(e) : '1', X(e), y + 15 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) }); }
    ctx.fillStyle = GA.css(GA.colours.electric, 0.2); ctx.fillRect(X(-2), y - 7 * px, right - X(-2), 7 * px);
    GA.label(ctx, 'measurable so far', right, y - 11 * px, px, { align: 'right', size: 9.5, colour: GA.css(GA.colours.electric) });
    GA.label(ctx, 'E_N now, and the most in this run (ring)', left, y - 11 * px, px, { size: 9.5, colour: GA.css(GA.colours.ink, 0.75) });
    if (run.best > 0) { ctx.beginPath(); ctx.arc(X(Math.log(run.best) / LN10), y, 5.5 * px, 0, TWO_PI); ctx.strokeStyle = GA.css(GA.colours.ink); ctx.lineWidth = 1.6 * px; ctx.stroke(); }
    if (EN > 0) { ctx.beginPath(); ctx.arc(X(Math.log(EN) / LN10), y, 3.2 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.electric); ctx.fill(); }
  }

  // ---- the plots -----------------------------------------------------------------------------------
  var chart = document.getElementById('gravity-chart'), forces = document.getElementById('gravity-forces'), criterion = document.getElementById('gravity-criterion'), mapCanvas = document.getElementById('gravity-map'), drawMap = null;
  function decadeTicks(lo, hi, step) { var ticks = []; for (var e = Math.ceil(lo); e <= hi + 1e-9; e += step) ticks.push([e, e === 0 ? '1' : pow10(e)]); return ticks; }
  function drawCharts() {
    var u = setup(); buildRun(u);
    if (chart && (chart.offsetParent || window.GA_AUDIT)) {
      var top = run.top * 1.3, ticks = [[0, '0'], [run.top / 2, sci(run.top / 2, 2)], [run.top, sci(run.top, 2)]];
      GA.chart(chart, { x: [0, 1], y: [-0.05 * top, top], yTicks: ticks, xTicks: [[0, 't = 0'], [0.5, timeText(u.tau / 2)], [1, timeText(u.tau)]],
        series: [{ x: run.x, y: run.cold, colour: GA.colours.dim }, { x: run.x, y: run.hot, colour: GA.colours.electric }] });
      legend(chart, [[GA.colours.electric, 'E_N (nats) with the gas'], [GA.colours.dim, 'gravity alone']]);
    }
    if (forces && (forces.offsetParent || window.GA_AUDIT)) {
      var xs = [], cas = [], cou = [], lo = 0, hi = 0, lc = Math.log(coulombRatio(u)) / LN10;
      for (var k = 0; k <= 140; k++) { var lx = 0.3054 + k / 140 * (3 - 0.3054), v = casimirRatio(u, Math.pow(10, lx)); xs.push(lx); cas.push(v === null ? null : Math.log(v) / LN10); cou.push(lc); if (v !== null) { lo = Math.min(lo, Math.log(v) / LN10); hi = Math.max(hi, Math.log(v) / LN10); } }
      lo = Math.floor(Math.min(lo, lc) - 1); hi = Math.ceil(Math.max(hi, lc) + 1); hi += Math.ceil(0.22 * (hi - lo));
      var here = casimirRatio(u, u.x);
      GA.chart(forces, { x: [0.3054, 3], y: [lo, hi], yTicks: decadeTicks(lo, hi, Math.max(1, Math.round((hi - lo) / 6))), xTicks: [[0.3222, 'L = 2.1 R'], [1, '10 R'], [2, '100 R'], [3, '1000 R']], mark: state.logX,
        series: [{ x: [0.3054, 3], y: [0, 0], colour: GA.colours.dim }, { x: xs, y: cou, colour: GA.colours.electric }, { x: xs, y: cas, colour: GA.colours.magnetic }],
        markDots: [[lc, GA.colours.electric]].concat(here === null ? [] : [[Math.log(here) / LN10, GA.colours.magnetic]]) });
      legend(forces, [[GA.colours.electric, 'one charge each'], [GA.colours.magnetic, 'Casimir'], [GA.colours.dim, 'gravity = 1']]);
    }
    if (criterion && (criterion.offsetParent || window.GA_AUDIT)) {
      var ps = [], ratio = [], cold = Math.max(largest(u.model(false), u.wtMax, 96), 1e-300);
      for (var j = 0; j <= 72; j++) { var lp = -24 + j / 72 * 18, uu = setup({ logP: lp }); ps.push(lp); ratio.push(Math.min(1, largest(uu.model(), uu.wtMax, 96) / cold)); }
      GA.chart(criterion, { x: [-24, -6], y: [-0.06, 1.3], yTicks: [[0, '0'], [0.5, 'half'], [1, 'all']], xTicks: [[-24, pow10(-24) + ' mbar'], [-18, pow10(-18)], [-12, pow10(-12)], [-6, pow10(-6)]], mark: state.logP,
        series: [{ x: [-24, -6], y: [0.5, 0.5], colour: GA.colours.dim }, { x: ps, y: ratio, colour: GA.colours.electric }], markDots: [[Math.min(1, run.best / Math.max(run.bestCold, 1e-300)), GA.colours.electric]] });
      legend(criterion, [[GA.colours.electric, 'share of the entanglement that survives the gas']]);
    }
    if (drawMap && mapCanvas.offsetParent) drawMap();
  }
  // Any two of the eight settings can be the axes of the map. It is coloured in one of two ways: by how much of
  // gravity's entanglement survives the gas (more than half, some, none), or by whether the run reaches 0.01 nats.
  function decade(v) { return pow10(Math.round(v)); }
  var MAP_AXES = [
    { key: 'logP', name: 'Gas pressure', bind: 'gravity-pressure', min: -24, max: -6, label: 'pressure (mbar)', ticks: [[-24, 'none'], [-18, pow10(-18)], [-12, pow10(-12)], [-6, pow10(-6)]] },
    { key: 'logT', name: 'Gas temperature', bind: 'gravity-temperature', min: -2, max: 2.5, label: 'temperature of the gas (K)', ticks: [[-2, '0.01'], [0, '1'], [2, '100']] },
    { key: 'logW', name: 'Trap frequency', bind: 'gravity-frequency', min: -2.5, max: 6, label: 'trap frequency ω (s⁻¹)', ticks: [[-2, '0.01'], [0, '1'], [2, '100'], [4, pow10(4)], [6, pow10(6)]] },
    { key: 'r', name: 'Squeezing', bind: 'gravity-squeeze', min: -20, max: 20, label: 'squeezing r of the position', ticks: [[-20, '−20'], [-10, '−10'], [0, '0'], [10, '10'], [20, '20']] },
    { key: 'logR', name: 'Radius', bind: 'gravity-radius', min: -7, max: -1.5, label: 'radius of each sphere (m)', ticks: [[-7, '100 nm'], [-5, '10 μm'], [-3, '1 mm'], [-2, '1 cm']] },
    { key: 'logX', name: 'Separation', bind: 'gravity-separation', min: 0.3222, max: 3, label: 'distance between centres', ticks: [[0.3222, '2.1 R'], [1, '10 R'], [2, '100 R'], [3, '1000 R']] },
    { key: 'logN', name: 'Phonons', bind: 'gravity-thermal', min: -4, max: 1.3, label: 'phonons left by the cooling', ticks: [[-4, '0'], [-2, '0.01'], [0, '1'], [1.3, '20']] },
    { key: 'logTau', name: 'Length of the run', bind: 'gravity-time', min: -5, max: 7, label: 'length of the run (s)', tick: decade, ticks: [[-4, pow10(-4)], [0, '1'], [4, pow10(4)], [7, pow10(7)]] }
  ];
  if (mapCanvas) drawMap = GA.workingPoint(mapCanvas, { set mapDirty(v) { if (v && scene) scene.chartDirty = true; } }, { nx: 64, ny: 44,
    key: function () { return [state.map, state.material, state.mode].join('/'); },
    axes: MAP_AXES,
    classes: [{ colour: 'electric', alpha: 0.6 }, { colour: 'dim', alpha: 0.45 }, { colour: 'magnetic', alpha: 0.55 }],
    legend: function () { return state.map === 'design' ? ['the run reaches 0.01 nats', 'entangled, but by less', 'never entangled'] : ['over half of gravity’s entanglement survives the gas', 'some survives', 'none survives']; },
    verdict: function (o) {
      var uu = setup(o), best = largest(uu.model(), uu.wtMax, 40);
      if (state.map === 'design') return best >= 0.01 ? 0 : best > 0 ? 1 : 2;
      var share = best / Math.max(largest(uu.model(false), uu.wtMax, 40), 1e-300); return share >= 0.5 ? 0 : share > 0 ? 1 : 2;
    } });

  // ---- controls ------------------------------------------------------------------------------------
  var scene = { canvas: canvas, state: state, draw: draw, chartDirty: true, always: function () { if (scene.chartDirty) { scene.chartDirty = false; drawCharts(); } }, onTheme: function () { scene.chartDirty = true; } };
  var SLIDERS = { 'gravity-radius': 'logR', 'gravity-frequency': 'logW', 'gravity-separation': 'logX', 'gravity-squeeze': 'r', 'gravity-thermal': 'logN', 'gravity-pressure': 'logP', 'gravity-temperature': 'logT', 'gravity-time': 'logTau' }, shows = {};
  Object.keys(SLIDERS).forEach(function (name) { shows[name] = GA.bind(name, function (v) { state[SLIDERS[name]] = v; clearPreset(); sync(); }); });
  var materialRoot = document.getElementById('gravity-material'), modeRoot = document.getElementById('gravity-mode'), mapRoot = document.getElementById('gravity-map-kind');
  var pickMaterial = materialRoot ? GA.segmented(materialRoot, function (v) { state.material = v; clearPreset(); sync(); }) : function () {};
  var pickMode = modeRoot ? GA.segmented(modeRoot, function (v) { state.mode = v; clearPreset(); sync(); }) : function () {};
  var pickMap = mapRoot ? GA.segmented(mapRoot, function (v) { state.map = v; sync(); }) : function () {};
  var clearPreset = GA.presets('gravity-presets', 'gravity-preset-note', function (d) {
    state.logR = +d.radius; state.material = d.material; state.logW = +d.frequency; state.logX = +d.separation; state.r = +d.squeeze; state.logN = +d.thermal; state.logP = +d.pressure; state.logT = +d.temperature; state.logTau = +d.time; state.mode = d.mode; clock = 0; sync();
  });
  var bestButton = document.getElementById('gravity-best-time');
  if (bestButton) bestButton.addEventListener('click', function () {
    // the time of the most entanglement that the gas leaves, searched over the whole range of the slider
    var best = 0, at = state.logTau, grid = [], lt, k;
    for (lt = -5; lt <= 7.0001; lt += 0.01) { var u = setup({ logTau: lt }); grid.push([lt, negativity(u.model(), u.wtMax).EN]); best = Math.max(best, grid[grid.length - 1][1]); }
    if (!(best > 0)) return;
    for (k = 0; k < grid.length; k++) if (grid[k][1] >= 0.97 * best) { at = grid[k][0]; break; }      // the first time that comes within 3% of the most
    state.logTau = Math.min(7, at + 0.0414); clock = 0; clearPreset(); sync();          // a little past it, so that the peak is inside the run
  });
  function sync() {
    var u = setup(); buildRun(u);
    shows['gravity-radius'](state.logR, 'R = ' + lengthText(u.R) + ' (' + massText(u.m) + ')');
    shows['gravity-frequency'](state.logW, frequencyText(u.w));
    shows['gravity-separation'](state.logX, 'L = ' + sci(u.x) + ' R = ' + lengthText(u.L));
    shows['gravity-squeeze'](state.r, 'r = ' + state.r.toFixed(2) + ' (spread ×' + sci(Math.exp(-state.r)) + ')');
    shows['gravity-thermal'](state.logN, u.n ? 'n = ' + sci(u.n) : 'n = 0 (ground state)');
    shows['gravity-pressure'](state.logP, u.P ? GA.pressureText(u.P) : 'no gas');
    shows['gravity-temperature'](state.logT, sci(u.T) + ' K');
    shows['gravity-time'](state.logTau, timeText(u.tau));
    pickMaterial(state.material); pickMode(state.mode); pickMap(state.map);
    var el = document.getElementById('gravity-readout'), casimir = casimirRatio(u, u.x), note = document.getElementById('gravity-gas-note');
    if (note) note.textContent = !u.P ? 'No gas: the lowest setting of the pressure slider switches the bath off.' : 'Gas damping of each sphere: Γ/2π = ' + sci(u.gasHz) + ' Hz. ' + (u.released ? 'Its kicks spread the momentum of a released mass at the same rate as a trapped one.' : 'A bath at ' + sci(u.T) + ' K holds n = ' + sci(u.nth) + ' phonons of this trap, so the motion gains ' + sci(u.Gamma * u.nth) + ' phonons a second.') + (u.cut < 0.5 ? ' Each mass is spread over up to ' + lengthText(u.spread) + ' in this run, wider than the ' + lengthText(u.wavelength) + ' wavelength of the gas molecules, so a kick cannot do more than localise it: the loss is cut to ' + sci(u.cut, 2) + ' of the diffusion rate.' : '');
    if (el) el.innerHTML = '<div><dt>Coupling, η = 2Gm/ω²L³</dt><dd>' + sci(u.eta) + '</dd></div>' +
      '<div><dt>Zero-point spread, √(ħ/2mω)</dt><dd>' + lengthText(u.zpf) + '</dd></div>' +
      '<div><dt>Spread of each mass at the start</dt><dd>' + lengthText(u.zpf * Math.exp(-u.r) * Math.sqrt(2 * u.n + 1)) + '</dd></div>' +
      '<div><dt>Widest spread in this run</dt><dd>' + lengthText(u.spread) + '</dd></div>' +
      (u.released ? '' : '<div><dt>Time for half an exchange, π/(2ηω)</dt><dd>' + timeText(Math.PI / (2 * u.eta * u.w)) + '</dd></div>') +
      '<div><dt>Most entanglement in this run</dt><dd>' + (run.best > 0 ? sci(run.best) + ' nats' : 'none') + (run.bestCold > run.best * 1.001 ? ' (' + sci(run.bestCold) + ' without the gas)' : '') + '</dd></div>' +
      '<div><dt>One stray charge on each, against gravity</dt><dd>' + sci(coulombRatio(u)) + ' ×</dd></div>' +
      '<div><dt>Casimir coupling, against gravity</dt><dd>' + (casimir === null ? 'between the two formulas' : sci(casimir) + ' ×') + '</dd></div>';
    scene.chartDirty = true; scene.dirty = true;
  }
  if ('ResizeObserver' in window) [chart, forces, criterion, mapCanvas, mirror].forEach(function (el) { if (el) new ResizeObserver(function () { scene.chartDirty = true; }).observe(el); });
  scene.reset = function () { clock = 0; };
  scene.tour = function (t) {
    // the squeezed pair of Krisnanda et al.; from 9 s the gas is let in, and from 15 s pumped out again
    var logP = t < 9 ? -24 : t < 15 ? -20 + 4.4 * GA.ease((t - 9) / 4.5) : t < 18 ? -15.6 - 4.4 * GA.ease((t - 15) / 3) : -24;
    if (logP !== state.logP) { state.logP = logP; sync(); }
  };
  scene.duration = 22;
  scene.also = [mirror].filter(Boolean);
  sync();
  scene.clocks = function () { var u = setup(); return [['The whole run', u.tau, LOOP, 'whole run']].concat(u.released ? [] : [['One turn of the traps', 2 * Math.PI / u.w, 11, 'turning of the traps']]); };
  scene.clockNote = function () { return setup().released ? '' : 'The run and the turning of the traps are on different clocks: the common turning is drawn slowly for the eye and changes nothing between the two masses.'; };
  GA.register('gravity', scene);
})();
