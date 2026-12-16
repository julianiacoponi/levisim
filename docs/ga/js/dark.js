// Scene 5: the dark focus, a bottle beam (Almeida et al. 2023). levisim's DarkFocusTweezer adds a
// Gaussian mode and the Laguerre-Gauss mode (0, 1) with relative phase θ. The page evaluates the
// closed-form envelope of levisim.ga.dark_focus and checks it on load against that module (numga).
// A silica sphere in clove oil is repelled by light, so it is held in the dark core.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.dark, canvas = document.getElementById('dark-canvas');
  if (!canvas || !D) return;
  var HX = 2.4, HZ = 3.6, W = 121, H = 181, N = W * H, raster = new GA.Raster(W, H);     // half-widths in μm, the same scale along both axes
  var K = 2 * Math.PI * D.n_medium / (D.wavelength_nm / 1000), PERIOD = 1.6;
  var state = { theta: D.theta_default, weight: D.gauss_weight_default, layer: 'intensity', power: 0, temp: 300 };   // power: log10 of the laser power relative to the default; temp: of the liquid, K
  // the energy scale in kT goes as the power over the temperature (the export is for 300 K)
  function scaleKT(power, temp) { return D.potential_scale_kT * Math.pow(10, power === undefined ? state.power : power) * 300 / (temp === undefined ? state.temp : temp); }
  var side = document.getElementById('dark-side');
  var rng = GA.random(31), bead = { x: 0.02, z: 0.1 }, shown = { x: 0.02, z: 0.1 }, trail = [];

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

  // Where can the sphere rest at these two settings? The walls around the centre (sideways and along the beam), whether the
  // centre is a minimum at all, and any ring of darkness off the axis with its three walls. `step` (μm) sets how finely to look.
  function analyse(theta, weight, step, power, temp) {
    var I = function (r, z) { var u = envelope(r, z, theta, weight); return u[0] * u[0] + u[1] * u[1]; }, S = scaleKT(power, temp);
    var here = I(0, 0), side = 0, along = 0, r, q, e = 0.15, out = { core: here, ring: null };
    for (r = 0; r <= 3; r += step) side = Math.max(side, I(r, 0));
    for (r = 0; r <= 9; r += 2 * step) along = Math.max(along, I(0, r));
    out.side = (side - here) * S; out.along = (along - here) * S;
    out.kSide = S * (I(e, 0) - here) * 2 / (e * e); out.kAlong = S * (I(0, 3 * e) - here) * 2 / (9 * e * e);   // a perfect dark focus is flat at its very centre, so the test is made a little way out
    for (r = 0.06; r <= 2.6; r += step) {
      var at = I(r, 0);
      if (at < I(r - step, 0) && at <= I(r + step, 0)) {
        var inner = 0, outer = 0, up = 0;
        for (q = 0; q <= r; q += step) inner = Math.max(inner, I(q, 0));
        for (q = r; q <= 4; q += step) outer = Math.max(outer, I(q, 0));
        for (q = 0; q <= 9; q += 2 * step) up = Math.max(up, I(r, q));
        var depth = (Math.min(inner, outer, up) - at) * S;
        if (!out.ring || depth > out.ring.depth) out.ring = { r: r, depth: depth, weakest: inner <= outer && inner <= up ? 'towards the axis' : outer <= up ? 'outwards' : 'along the beam' };
      }
    }
    out.centreWall = out.kSide > 0 && out.kAlong > 0 ? Math.min(out.side, out.along) : 0;
    out.held = out.centreWall >= 10 ? 'centre' : out.ring && out.ring.depth >= 10 ? 'ring' : '';
    return out;
  }
  var f = null, key = '';
  function fields() {
    var id = state.theta.toFixed(4) + '/' + state.weight.toFixed(4) + '/' + state.power.toFixed(3) + '/' + state.temp.toFixed(1);
    if (f && id === key) return f; key = id;
    f = { re: new Float32Array(N), im: new Float32Array(N), I: new Float32Array(N), max: 0 };
    for (var j = 0; j < H; j++) for (var i = 0; i < W; i++) {
      var x = (i / (W - 1) * 2 - 1) * HX, z = (1 - j / (H - 1) * 2) * HZ, u = envelope(Math.abs(x), z, state.theta, state.weight), k = j * W + i;
      f.re[k] = u[0]; f.im[k] = u[1]; f.I[k] = u[0] * u[0] + u[1] * u[1]; f.max = Math.max(f.max, f.I[k]);
    }
    var A = analyse(state.theta, state.weight, 0.01);
    f.side = A.side; f.along = A.along; f.core = A.core; f.kSide = A.kSide; f.kAlong = A.kAlong; f.ring = A.ring; f.held = A.held;
    var low = Math.min(f.side, f.along), which = f.side <= f.along ? 'sideways' : 'along the beam', centre = f.kSide > 0 && f.kAlong > 0, ringHolds = f.ring && f.ring.depth >= 10;
    var ringText = f.ring && f.ring.depth > 0.5 ? ' There is a ring of darkness ' + f.ring.r.toFixed(2) + ' μm from the axis' + (ringHolds ? ', with walls of at least ' + Math.round(f.ring.depth) + ' kT: a small enough sphere is held there instead.' : ', but its lowest wall (' + f.ring.weakest + ') is only ' + f.ring.depth.toFixed(1) + ' kT.') : '';
    f.trouble = f.held === 'centre' ? '' : (!centre ? 'The centre is not a minimum of the light ' + (f.kSide <= 0 && f.kAlong <= 0 ? 'in any direction' : f.kSide <= 0 ? 'sideways' : 'along the beam') + ': a sphere that light repels is pushed out of it.' :
      'The wall of light around the centre is only ' + low.toFixed(1) + ' kT high ' + which + '. Thermal kicks carry the sphere over a wall of a few kT; about 10 kT or more is needed to hold it.') + ringText + (f.held ? '' : ' Nothing holds the sphere at this setting.');
    f.verdict = f.held === 'centre' ? '' : f.held === 'ring' ? 'OFF AXIS: held in a ring ' + f.ring.r.toFixed(2) + ' μm out, not at the centre' : !centre ? 'UNSTABLE: the centre is not dark enough' : 'WEAK: the sphere escapes over a ' + low.toFixed(1) + ' kT wall';
    return f;
  }

  // overdamped Brownian motion of the sphere in U = potential_scale · I (units of kT), D in μm²/s
  var DIFF = 0.2465, DT = 1e-4, PACE = 0.15;      // PACE: seconds of the sphere's wandering drawn in one second
  function step() {
    var h = 0.004, r = Math.abs(bead.x), sgn = bead.x < 0 ? -1 : 1, S = scaleKT(), diff = DIFF * state.temp / 300;   // at a fixed viscosity the diffusion goes as the temperature
    var fx = -S * (intensity(r + h, bead.z) - intensity(Math.abs(r - h), bead.z)) / (2 * h) * sgn;
    var fz = -S * (intensity(r, bead.z + h) - intensity(r, bead.z - h)) / (2 * h), kick = Math.sqrt(2 * diff * DT);
    bead.x += diff * DT * Math.max(-4e4, Math.min(4e4, fx)) + kick * rng.normal(); bead.z += diff * DT * Math.max(-4e4, Math.min(4e4, fz)) + kick * rng.normal();
    if (Math.abs(bead.x) > HX * 0.97 || Math.abs(bead.z) > HZ * 0.97) { bead.x = shown.x = 0.02; bead.z = shown.z = 0.1; trail.length = 0; state.escaped = (state.escaped || 0) + 1; }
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
    // Brownian motion is rough at every scale, so the sphere is drawn at the average of its last tenth of a second on screen
    var steps = dt > 0 ? Math.round(dt * PACE / DT) : 0, ease = dt > 0 ? 1 - Math.exp(-dt / 0.1) : 0;
    for (k = 0; k < steps; k++) step();
    shown.x += ease * (bead.x - shown.x); shown.z += ease * (bead.z - shown.z);
    if (steps) { trail.push(shown.x, shown.z); if (trail.length > 2 * 240) trail.splice(0, 2); }
    ctx.lineWidth = 1.3 * px; ctx.lineCap = 'round';
    for (k = 2; k < trail.length; k += 2) { ctx.strokeStyle = GA.css(GA.colours.ink, 0.5 * k / trail.length); ctx.beginPath(); ctx.moveTo(X(trail[k - 2]), Z(trail[k - 1])); ctx.lineTo(X(trail[k]), Z(trail[k + 1])); ctx.stroke(); }
    // the sphere, to scale
    ctx.globalAlpha = 0.72; GA.bead(ctx, X(shown.x), Z(shown.z), D.bead_radius_um * sx, px, 'glass'); ctx.globalAlpha = 1;   // see-through glass, so the light behind it shows
    ctx.beginPath(); ctx.arc(X(shown.x), Z(shown.z), 1.8 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fill();
    // the energy across the focus, in kT, with the sphere on it
    if (side) (function (ctx, sw, sh) {
      ctx.clearRect(0, 0, sw, sh); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, sw, sh);
      var bx0 = 10 * px, bw = sw - 20 * px, bh = sh - 20 * px, by0 = 10 * px, top = 12, base = by0 + bh - 14 * px, hgt = bh - 40 * px, q, n = Math.max(200, Math.round(bw / px));   // one sample per pixel, so that sharp walls stay smooth
      var XX = function (x) { return bx0 + bw / 2 + x / HX * (bw / 2 - 5 * px); }, YY = function (u) { return base - u / top * hgt; };
      var here = intensity(0, 0), lowest = 0, r0; for (r0 = 0; r0 <= HX; r0 += 0.02) lowest = Math.min(lowest, intensity(r0, 0) - here);   // where the centre is a hill, measure from the lowest point so that the hill shows
      var SK = scaleKT(), Uof = function (x) { return (intensity(Math.abs(x), 0) - here - lowest) * SK; }; for (r0 = 0; r0 <= HX; r0 += 0.02) top = Math.max(top, 1.12 * (intensity(r0, 0) - here - lowest) * SK);   // the plot grows to hold the highest wall in view
      ctx.fillStyle = GA.css(GA.colours.ground, 0.84); ctx.fillRect(bx0, by0, bw, bh); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.strokeRect(bx0, by0, bw, bh);
      ctx.save(); ctx.beginPath(); ctx.rect(bx0 + 1 * px, by0 + 30 * px, bw - 2 * px, bh - 31 * px); ctx.clip();
      ctx.beginPath(); for (q = 0; q <= n; q++) { var xs = (q / n * 2 - 1) * HX; if (q) ctx.lineTo(XX(xs), YY(Uof(xs))); else ctx.moveTo(XX(xs), YY(Uof(xs))); }
      ctx.strokeStyle = GA.css(fl.held === 'centre' ? GA.colours.electric : GA.colours.magnetic); ctx.lineWidth = 1.8 * px; ctx.lineJoin = 'round'; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(bx0, YY(10)); ctx.lineTo(bx0 + bw, YY(10)); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]);
      var xb = Math.max(-HX, Math.min(HX, shown.x)); GA.trail(ctx, 'bead', XX(xb), YY(Uof(xb)) - 4.8 * px, px, { max: 50 }); GA.bead(ctx, XX(xb), YY(Uof(xb)) - 4.8 * px, 4.4 * px, px);
      ctx.restore();
      GA.label(ctx, 'energy across the focus (x), in kT', bx0 + 6 * px, by0 + 13 * px, px, { size: 9.5, colour: GA.css(GA.colours.ink, 0.85) });
      GA.label(ctx, (fl.held !== 'centre' && fl.ring && fl.ring.depth > 0.5 ? 'ring ' + fl.ring.r.toFixed(2) + ' μm out, lowest wall ' + (fl.ring.depth >= 10 ? Math.round(fl.ring.depth) : fl.ring.depth.toFixed(1)) + ' kT' : 'wall around the centre ' + (fl.side > 0.5 ? Math.round(fl.side) + ' kT' : 'none')) + ' · dashes: 10 kT', bx0 + 6 * px, by0 + 25 * px, px, { size: 9.5, colour: GA.css(GA.colours.dim) });
      [-2, -1, 0, 1, 2].forEach(function (um) { GA.label(ctx, um === 2 ? 'x = 2 μm' : String(um), XX(um), by0 + bh - 3 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) }); });
    })(GA.fit(side).ctx, side.width, side.height);
    if (fl.verdict) GA.banner(ctx, w, h - 62 * px, px, fl.verdict);
    GA.axes(ctx, w - 52 * px, 0.3 * h, px, { right: 'x', up: 'z', third: 'y', sense: 'in', length: 20 });
    GA.scrim(ctx, w, 86 * px);
    GA.label(ctx, CAPTIONS[state.layer][0], 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, CAPTIONS[state.layer][1], 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'θ = ' + (state.theta / Math.PI).toFixed(2) + 'π  ·  Gaussian share ' + (100 * state.weight).toFixed(0) + '%  ·  beam travels up', 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
    GA.scaleBar(ctx, w - 16 * px, h - 16 * px, 1 * sx, px, '1 μm');
    GA.label(ctx, 'sphere, 575 nm radius, to scale', 12 * px, h - 9 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.75) });
  }

  function readout() {
    var fl = fields(), el = document.getElementById('dark-readout'); if (!el) return;
    var fmt = function (v) { return v > 0.5 ? Math.round(v) + ' kT' : 'none'; };
    el.innerHTML = '<div><dt>Barrier sideways</dt><dd>' + fmt(fl.side) + '</dd></div><div><dt>Barrier along the beam</dt><dd>' + fmt(fl.along) + '</dd></div><div><dt>Light at the centre</dt><dd>' + (100 * fl.core / Math.max(1e-9, fl.max)).toFixed(0) + '% of peak</dd></div>' +
      '<div><dt>Mean stiffness within 150 nm, sideways</dt><dd>' + (fl.kSide > 0 ? fl.kSide.toPrecision(2) + ' kT/μm²' : 'negative') + '</dd></div><div><dt>Ring of darkness off the axis</dt><dd>' + (fl.ring && fl.ring.depth > 0.5 ? fl.ring.r.toFixed(2) + ' μm out, lowest wall ' + (fl.ring.depth >= 10 ? Math.round(fl.ring.depth) : fl.ring.depth.toFixed(1)) + ' kT' : 'none') + '</dd></div><div><dt>Verdict</dt><dd>' + (fl.held === 'centre' ? 'held at the centre' : fl.held === 'ring' ? 'held in the ring' : 'not held') + '</dd></div>';
    GA.warn('dark-warning', fl.trouble);
  }
  // the working-point chooser, and the lowest wall against the phase
  var mapCanvas = document.getElementById('dark-map'), critCanvas = document.getElementById('dark-criterion'), drawMap = null;
  function drawCriterion() {
    if (!critCanvas) return;
    var xs = [], centre = [], ring = [], top = 20;
    for (var th = 0; th <= 2.0001; th += 0.02) { var A = analyse(th * Math.PI, state.weight, 0.03); xs.push(th); centre.push(A.centreWall); ring.push(A.ring ? Math.max(0, A.ring.depth) : 0); top = Math.max(top, centre[centre.length - 1], ring[ring.length - 1]); }
    top = Math.ceil(top * 1.1 / 20) * 20;
    var now = analyse(state.theta, state.weight, 0.03), ticks = [[0, '0'], [10, '10 kT']]; for (var v = 50; v <= top; v += top > 220 ? 100 : 50) ticks.push([v, String(v)]);
    GA.chart(critCanvas, { x: [0, 2], y: [-0.04 * top, top], yLabel: 'lowest wall (kT)', yTicks: ticks, xTicks: [[0, 'θ = 0'], [0.5, 'π/2'], [1, 'π'], [1.5, '3π/2'], [2, '2π']], mark: state.theta / Math.PI,
      series: [{ x: [0, 2], y: [10, 10], colour: GA.colours.dim }, { x: xs, y: centre, colour: GA.colours.electric }, { x: xs, y: ring, colour: GA.colours.magnetic }],
      markDots: [[now.centreWall, GA.colours.electric], [now.ring ? Math.max(0, now.ring.depth) : 0, GA.colours.magnetic]] });
  }
  var scene = { canvas: canvas, state: state, draw: draw, mapDirty: true, always: function () { if (scene.mapDirty) { scene.mapDirty = false; if (drawMap) drawMap(); drawCriterion(); } }, onTheme: function () { scene.mapDirty = true; } };
  if (mapCanvas) drawMap = GA.workingPoint(mapCanvas, scene, { nx: 54, ny: 36, key: function () { return 'dark'; },
    axes: [
      { key: 'theta', bind: 'dark-theta', min: 0, max: 2, label: 'phase between the modes, θ', ticks: [[0, '0'], [0.5, 'π/2'], [1, 'π'], [1.5, '3π/2'], [2, '2π']] },
      { key: 'weight', bind: 'dark-weight', min: 0, max: 1, label: 'share of power in the Gaussian mode', ticks: [[0, '0%'], [0.5, '50%'], [1, '100%']] },
      { key: 'power', bind: 'dark-power', min: -1.5, max: 0.5, label: 'laser power (× the default)', ticks: [[-1.5, '0.03'], [-1, '0.1'], [-0.5, '0.3'], [0, '1'], [0.5, '3']] },
      { key: 'temp', bind: 'dark-temp', min: 270, max: 370, label: 'temperature of the liquid (K)', ticks: [[270, '270'], [300, '300'], [335, '335'], [370, '370']] }
    ],
    classes: [{ colour: 'electric', alpha: 0.6, name: 'held at the dark centre' }, { colour: 'dim', alpha: 0.5, name: 'held in a ring off the axis' }, { colour: 'magnetic', alpha: 0.55, name: 'not held' }],
    verdict: function (o) { var A = analyse(o.theta !== undefined ? o.theta * Math.PI : state.theta, o.weight !== undefined ? o.weight : state.weight, 0.05, o.power, o.temp); return A.held === 'centre' ? 0 : A.held === 'ring' ? 1 : 2; } });
  if (side) scene.also = [side];
  scene.reset = function () { bead.x = shown.x = 0.02; bead.z = shown.z = 0.1; trail.length = 0; };
  var showTheta = GA.bind('dark-theta', function (v) { state.theta = v * Math.PI; clearPreset(); sync(); });
  var showPower = GA.bind('dark-power', function (v) { state.power = v; sync(); });
  var showTemp = GA.bind('dark-temp', function (v) { state.temp = v; sync(); });
  var showWeight = GA.bind('dark-weight', function (v) { state.weight = v; clearPreset(); sync(); });
  var clearPreset = GA.presets('dark-presets', 'dark-preset-note', function (d) { state.theta = +d.theta * Math.PI; state.weight = +d.weight; sync(); });
  var selectLayer = GA.segmented(document.getElementById('dark-layer'), function (v) { state.layer = v; scene.dirty = true; });
  function sync() { showTheta(state.theta / Math.PI, (state.theta / Math.PI).toFixed(2) + 'π'); showWeight(state.weight, (100 * state.weight).toFixed(0) + '%'); showPower(state.power, '× ' + (+Math.pow(10, state.power).toPrecision(2))); showTemp(state.temp, state.temp.toFixed(0) + ' K'); readout(); scene.dirty = true; scene.mapDirty = true; }
  scene.tour = function (t) {
    var layer = t < 5 ? 'intensity' : t < 8 ? 'field' : 'intensity', theta = Math.PI, weight = 0.5;
    if (t >= 8 && t < 13) theta = Math.PI * (1 + 0.9 * Math.sin(2 * Math.PI * (t - 8) / 5));
    if (t >= 13) weight = 0.5 + 0.45 * Math.sin(2 * Math.PI * (t - 13) / 5);
    if (layer !== state.layer) { state.layer = layer; selectLayer(layer); }
    if (theta !== state.theta || weight !== state.weight) { state.theta = theta; state.weight = weight; sync(); }
  };
  scene.duration = 18;
  selectLayer(state.layer); sync();
  scene.clocks = function () { return [['One cycle of the light', D.wavelength_nm * 1e-9 / 299792458, PERIOD, 'light'], ['The wandering of the sphere over ' + (1e3 * PACE).toFixed(0) + ' ms', PACE, 1, 'sphere’s drift']]; };
  scene.clockNote = 'The sphere wanders in oil with no oscillation. Brownian motion is jagged at every scale, so the sphere is drawn at the average of its last tenth of a second on screen.';
  GA.register('dark', scene);
})();
