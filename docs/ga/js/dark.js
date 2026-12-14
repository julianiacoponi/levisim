// Scene 5: the dark focus, a bottle beam (Almeida et al. 2023). levisim's DarkFocusTweezer adds a
// Gaussian mode and the Laguerre-Gauss mode (0, 1) with relative phase θ. The page evaluates the
// closed-form envelope of levisim.ga.dark_focus and checks it on load against that module (numga).
// A silica sphere in clove oil is repelled by light, so it is held in the dark core.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.dark, canvas = document.getElementById('dark-canvas');
  if (!canvas || !D) return;
  var HX = 1.7, HZ = 5.1, W = 121, H = 181, N = W * H, raster = new GA.Raster(W, H);     // half-widths in μm: z is drawn compressed
  var K = 2 * Math.PI * D.n_medium / (D.wavelength_nm / 1000), PERIOD = 1.6;
  var state = { theta: D.theta_default, weight: D.gauss_weight_default, layer: 'intensity' };
  var side = document.getElementById('dark-side');
  var rng = GA.random(31), bead = { x: 0.02, z: 0.1 }, trail = [];

  // envelope without the carrier exp(ikz): [re, im] at radius rho and height z (μm)
  function envelope(rho, z, theta, weight) {
    var zeta = z / D.zR_um, spread = 1 / (1 + zeta * zeta), xi2 = rho * rho / (D.w0_um * D.w0_um) * spread, psi = Math.atan(zeta);
    var wg = Math.sqrt(weight), wl = Math.sqrt(1 - weight) * (1 - 2 * xi2), a = Math.sqrt(spread) * Math.exp(-xi2), curve = xi2 * zeta;
    var re = wg * Math.cos(-psi) + wl * Math.cos(theta - 3 * psi), im = wg * Math.sin(-psi) + wl * Math.sin(theta - 3 * psi);
    return [a * (re * Math.cos(curve) - im * Math.sin(curve)), a * (re * Math.sin(curve) + im * Math.cos(curve))];
  }
  function intensity(rho, z) { var u = envelope(rho, z, state.theta, state.weight); return u[0] * u[0] + u[1] * u[1]; }

  (function () {   // check against levisim.ga
    var worst = 0, q = 0, C = D.check;
    C.z_over_zR.forEach(function (zz) { C.rho_over_w0.forEach(function (rr) {
      var u = envelope(rr * D.w0_um, zz * D.zR_um, D.theta_default, D.gauss_weight_default);
      worst = Math.max(worst, Math.abs(u[0] - C.re[q]), Math.abs(u[1] - C.im[q])); q++;
    }); });
    canvas.dataset.check = worst < 1e-5 ? 'ok' : 'differs by ' + worst.toExponential(2);
  })();

  var f = null, key = '';
  function fields() {
    var id = state.theta.toFixed(4) + '/' + state.weight.toFixed(4);
    if (f && id === key) return f; key = id;
    f = { re: new Float32Array(N), im: new Float32Array(N), I: new Float32Array(N), max: 0 };
    for (var j = 0; j < H; j++) for (var i = 0; i < W; i++) {
      var x = (i / (W - 1) * 2 - 1) * HX, z = (1 - j / (H - 1) * 2) * HZ, u = envelope(Math.abs(x), z, state.theta, state.weight), k = j * W + i;
      f.re[k] = u[0]; f.im[k] = u[1]; f.I[k] = u[0] * u[0] + u[1] * u[1]; f.max = Math.max(f.max, f.I[k]);
    }
    // barriers that hold the sphere: the least intensity it must cross to leave, sideways and along the beam
    var side = 0, along = 0, r, here = intensity(0, 0);
    for (r = 0; r <= 3; r += 0.01) side = Math.max(side, intensity(r, 0));
    for (r = 0; r <= 9; r += 0.02) along = Math.max(along, intensity(0, r));
    f.side = (side - here) * D.potential_scale_kT; f.along = (along - here) * D.potential_scale_kT; f.core = here;
    // stability: the stiffness at the centre in each direction (kT per μm²), then the height of the wall
    var e = 0.15;   // μm: a perfect dark focus is flat at its very centre (the light grows as the fourth power), so the test is made a little way out
    f.kSide = D.potential_scale_kT * (intensity(e, 0) - here) * 2 / (e * e); f.kAlong = D.potential_scale_kT * (intensity(0, 3 * e) - here) * 2 / (9 * e * e);
    // minima of the light away from the axis, in the focal plane: a ring around the axis where a sphere that light repels
    // could also rest. Its walls: towards the axis, outwards, and along the beam at that radius (the lowest decides).
    f.ring = null;
    for (r = 0.06; r <= 2.6; r += 0.01) {
      var at = intensity(r, 0);
      if (at < intensity(r - 0.01, 0) && at <= intensity(r + 0.01, 0)) {
        var inner = 0, outer = 0, up = 0, q;
        for (q = 0; q <= r; q += 0.01) inner = Math.max(inner, intensity(q, 0));
        for (q = r; q <= 4; q += 0.01) outer = Math.max(outer, intensity(q, 0));
        for (q = 0; q <= 9; q += 0.02) up = Math.max(up, intensity(r, q));
        var depth = (Math.min(inner, outer, up) - at) * D.potential_scale_kT;
        if (!f.ring || depth > f.ring.depth) f.ring = { r: r, depth: depth, weakest: inner <= outer && inner <= up ? 'towards the axis' : outer <= up ? 'outwards' : 'along the beam' };
      }
    }
    var low = Math.min(f.side, f.along), which = f.side <= f.along ? 'sideways' : 'along the beam', centre = f.kSide > 0 && f.kAlong > 0, ringHolds = f.ring && f.ring.depth >= 10;
    var ringText = f.ring && f.ring.depth > 0.5 ? ' There is a ring of darkness ' + f.ring.r.toFixed(2) + ' μm from the axis' + (ringHolds ? ', with walls of at least ' + Math.round(f.ring.depth) + ' kT: a small enough sphere is held there instead.' : ', but its lowest wall (' + f.ring.weakest + ') is only ' + f.ring.depth.toFixed(1) + ' kT.') : '';
    f.held = centre && low >= 10 ? 'centre' : ringHolds ? 'ring' : '';
    f.trouble = f.held === 'centre' ? '' : (!centre ? 'The centre is not a minimum of the light ' + (f.kSide <= 0 && f.kAlong <= 0 ? 'in any direction' : f.kSide <= 0 ? 'sideways' : 'along the beam') + ': a sphere that light repels is pushed out of it.' :
      'The wall of light around the centre is only ' + low.toFixed(1) + ' kT high ' + which + '. Thermal kicks carry the sphere over a wall of a few kT; about 10 kT or more is needed to hold it.') + ringText + (f.held ? '' : ' Nothing holds the sphere at this setting.');
    f.verdict = f.held === 'centre' ? '' : f.held === 'ring' ? 'OFF AXIS: held in a ring ' + f.ring.r.toFixed(2) + ' μm out, not at the centre' : !centre ? 'UNSTABLE: the centre is not dark enough' : 'WEAK: the sphere escapes over a ' + low.toFixed(1) + ' kT wall';
    return f;
  }

  // overdamped Brownian motion of the sphere in U = potential_scale · I (units of kT), D in μm²/s
  var DIFF = 0.2465, DT = 1e-4;
  function step() {
    var h = 0.004, r = Math.abs(bead.x), sgn = bead.x < 0 ? -1 : 1;
    var fx = -D.potential_scale_kT * (intensity(r + h, bead.z) - intensity(Math.abs(r - h), bead.z)) / (2 * h) * sgn;
    var fz = -D.potential_scale_kT * (intensity(r, bead.z + h) - intensity(r, bead.z - h)) / (2 * h), kick = Math.sqrt(2 * DIFF * DT);
    bead.x += DIFF * DT * Math.max(-4e4, Math.min(4e4, fx)) + kick * rng.normal(); bead.z += DIFF * DT * Math.max(-4e4, Math.min(4e4, fz)) + kick * rng.normal();
    if (Math.abs(bead.x) > HX * 0.97 || Math.abs(bead.z) > HZ * 0.97) { bead.x = 0.02; bead.z = 0.1; trail.length = 0; state.escaped = (state.escaped || 0) + 1; }
  }

  var CAPTIONS = {
    intensity: ['A bottle of light', 'glow: intensity |u|² · the sphere is pushed away from the light'],
    field: ['Two modes, two Gouy phases', 'colour: the field through one optical cycle']
  };

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, fl = fields(), P = raster.pixels, k, v;
    if (state.layer === 'intensity') for (k = 0; k < N; k++) P[k] = GA.sequential[Math.min(511, (Math.pow(fl.I[k] / fl.max, 0.6) * 511) | 0)];
    else {
      var phase = 2 * Math.PI * t / PERIOD, norm = 1 / Math.sqrt(fl.max);
      for (var j = 0; j < H; j++) { var z = (1 - j / (H - 1) * 2) * HZ, cs = Math.cos(K * z - phase), sn = Math.sin(K * z - phase);
        for (var i = 0; i < W; i++) { k = j * W + i; v = (fl.re[k] * cs - fl.im[k] * sn) * norm; P[k] = GA.diverging[Math.max(0, Math.min(511, (255.5 + 255.5 * v) | 0))]; } }
    }
    ctx.clearRect(0, 0, w, h); raster.paint(ctx, 0, 0, w, h);
    var sx = w / (2 * HX), sz = h / (2 * HZ), X = function (x) { return w / 2 + x * sx; }, Z = function (z) { return h / 2 - z * sz; };
    var steps = dt > 0 ? Math.round(dt * 3600) : 0;                      // 0.36 of real time
    for (k = 0; k < steps; k++) { step(); if (k % 12 === 0) { trail.push(bead.x, bead.z); if (trail.length > 360) trail.splice(0, 2); } }
    ctx.lineWidth = 1.1 * px; ctx.lineCap = 'round';
    for (k = 2; k < trail.length; k += 2) { ctx.strokeStyle = GA.css(GA.colours.ink, 0.6 * k / trail.length); ctx.beginPath(); ctx.moveTo(X(trail[k - 2]), Z(trail[k - 1])); ctx.lineTo(X(trail[k]), Z(trail[k + 1])); ctx.stroke(); }
    // the sphere to scale (an ellipse here, because the vertical axis is compressed)
    ctx.globalAlpha = 0.72; GA.bead(ctx, X(bead.x), Z(bead.z), D.bead_radius_um * sx, px, 'glass', D.bead_radius_um * sz); ctx.globalAlpha = 1;   // see-through glass, so the light behind it shows
    ctx.beginPath(); ctx.arc(X(bead.x), Z(bead.z), 1.8 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fill();
    // the energy across the focus, in kT, with the sphere on it
    if (side) (function (ctx, sw, sh) {
      ctx.clearRect(0, 0, sw, sh); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, sw, sh);
      var bx0 = 10 * px, bw = sw - 20 * px, bh = sh - 20 * px, by0 = 10 * px, top = Math.max(12, 1.15 * fl.side), base = by0 + bh - 14 * px, hgt = bh - 40 * px, q, n = Math.max(200, Math.round(bw / px));   // one sample per pixel, so that sharp walls stay smooth
      var XX = function (x) { return bx0 + bw / 2 + x / HX * (bw / 2 - 5 * px); }, YY = function (u) { return base - u / top * hgt; };
      var here = intensity(0, 0), lowest = 0, r0; for (r0 = 0; r0 <= HX; r0 += 0.02) lowest = Math.min(lowest, intensity(r0, 0) - here);   // where the centre is a hill, measure from the lowest point so that the hill shows
      var Uof = function (x) { return (intensity(Math.abs(x), 0) - here - lowest) * D.potential_scale_kT; }; top = Math.max(top, -1.15 * lowest * D.potential_scale_kT);
      ctx.fillStyle = GA.css(GA.colours.ground, 0.84); ctx.fillRect(bx0, by0, bw, bh); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.strokeRect(bx0, by0, bw, bh);
      ctx.save(); ctx.beginPath(); ctx.rect(bx0 + 1 * px, by0 + 30 * px, bw - 2 * px, bh - 31 * px); ctx.clip();
      ctx.beginPath(); for (q = 0; q <= n; q++) { var xs = (q / n * 2 - 1) * HX; if (q) ctx.lineTo(XX(xs), YY(Uof(xs))); else ctx.moveTo(XX(xs), YY(Uof(xs))); }
      ctx.strokeStyle = GA.css(fl.held === 'centre' ? GA.colours.electric : GA.colours.magnetic); ctx.lineWidth = 1.8 * px; ctx.lineJoin = 'round'; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(bx0, YY(10)); ctx.lineTo(bx0 + bw, YY(10)); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]);
      var xb = Math.max(-HX, Math.min(HX, bead.x)); GA.bead(ctx, XX(xb), YY(Uof(xb)) - 4.8 * px, 4.4 * px, px);
      ctx.restore();
      GA.label(ctx, 'energy across the focus (x), in kT', bx0 + 6 * px, by0 + 13 * px, px, { size: 9.5, colour: GA.css(GA.colours.ink, 0.85) });
      GA.label(ctx, 'wall ' + (fl.side > 0.5 ? Math.round(fl.side) + ' kT' : 'none') + ' · dashes: 10 kT', bx0 + 6 * px, by0 + 25 * px, px, { size: 9.5, colour: GA.css(GA.colours.dim) });
      [-1, 0, 1].forEach(function (um) { GA.label(ctx, um === 1 ? 'x = 1 μm' : String(um), XX(um), by0 + bh - 3 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) }); });
    })(GA.fit(side).ctx, side.width, side.height);
    if (fl.verdict) GA.banner(ctx, w, h - 62 * px, px, fl.verdict);
    GA.axes(ctx, w - 52 * px, 0.3 * h, px, { right: 'x', up: 'z', third: 'y', sense: 'in', length: 20 });
    GA.scrim(ctx, w, 86 * px);
    GA.label(ctx, CAPTIONS[state.layer][0], 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, CAPTIONS[state.layer][1], 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'θ = ' + (state.theta / Math.PI).toFixed(2) + 'π  ·  Gaussian share ' + (100 * state.weight).toFixed(0) + '%  ·  beam travels up', 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
    // two scale bars: the axes have different scales
    var bx = w - 16 * px, by = h - 20 * px;
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2 * px; ctx.lineCap = 'butt';
    ctx.beginPath(); ctx.moveTo(bx - 1 * sx, by); ctx.lineTo(bx, by); ctx.moveTo(bx, by); ctx.lineTo(bx, by - 2 * sz); ctx.stroke();
    GA.label(ctx, '1 μm', bx - 0.5 * sx, by + 14 * px, px, { align: 'center', size: 10.5 });
    GA.label(ctx, '2 μm', bx - 6 * px, by - 1 * sz, px, { align: 'right', size: 10.5 });
    GA.label(ctx, 'sphere, 575 nm radius, to scale', 12 * px, h - 9 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.75) });
  }

  function readout() {
    var fl = fields(), el = document.getElementById('dark-readout'); if (!el) return;
    var fmt = function (v) { return v > 0.5 ? Math.round(v) + ' kT' : 'none'; };
    el.innerHTML = '<div><dt>Barrier sideways</dt><dd>' + fmt(fl.side) + '</dd></div><div><dt>Barrier along the beam</dt><dd>' + fmt(fl.along) + '</dd></div><div><dt>Light at the centre</dt><dd>' + (100 * fl.core / Math.max(1e-9, fl.max)).toFixed(0) + '% of peak</dd></div>' +
      '<div><dt>Mean stiffness within 150 nm, sideways</dt><dd>' + (fl.kSide > 0 ? fl.kSide.toPrecision(2) + ' kT/μm²' : 'negative') + '</dd></div><div><dt>Ring of darkness off the axis</dt><dd>' + (fl.ring && fl.ring.depth > 0.5 ? fl.ring.r.toFixed(2) + ' μm out, lowest wall ' + (fl.ring.depth >= 10 ? Math.round(fl.ring.depth) : fl.ring.depth.toFixed(1)) + ' kT' : 'none') + '</dd></div><div><dt>Verdict</dt><dd>' + (fl.held === 'centre' ? 'held at the centre' : fl.held === 'ring' ? 'held in the ring' : 'not held') + '</dd></div>';
    GA.warn('dark-warning', fl.trouble);
  }
  var scene = { canvas: canvas, state: state, draw: draw };
  if (side) scene.also = [side];
  var showTheta = GA.bind('dark-theta', function (v) { state.theta = v * Math.PI; clearPreset(); sync(); });
  var showWeight = GA.bind('dark-weight', function (v) { state.weight = v; clearPreset(); sync(); });
  var clearPreset = GA.presets('dark-presets', 'dark-preset-note', function (d) { state.theta = +d.theta * Math.PI; state.weight = +d.weight; sync(); });
  var selectLayer = GA.segmented(document.getElementById('dark-layer'), function (v) { state.layer = v; scene.dirty = true; });
  function sync() { showTheta(state.theta / Math.PI, (state.theta / Math.PI).toFixed(2) + 'π'); showWeight(state.weight, (100 * state.weight).toFixed(0) + '%'); readout(); scene.dirty = true; }
  scene.tour = function (t) {
    var layer = t < 5 ? 'intensity' : t < 8 ? 'field' : 'intensity', theta = Math.PI, weight = 0.5;
    if (t >= 8 && t < 13) theta = Math.PI * (1 + 0.9 * Math.sin(2 * Math.PI * (t - 8) / 5));
    if (t >= 13) weight = 0.5 + 0.45 * Math.sin(2 * Math.PI * (t - 13) / 5);
    if (layer !== state.layer) { state.layer = layer; selectLayer(layer); }
    if (theta !== state.theta || weight !== state.weight) { state.theta = theta; state.weight = weight; sync(); }
  };
  scene.duration = 18;
  selectLayer(state.layer); sync();
  GA.register('dark', scene);
})();
