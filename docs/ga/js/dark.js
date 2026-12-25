// Scene 5: the dark focus, a bottle beam (Almeida et al. 2023). levisim's DarkFocusTweezer adds a
// Gaussian mode and the Laguerre-Gauss mode (0, 1) with relative phase θ. The page evaluates the
// closed-form envelope of levisim.ga.dark_focus and checks it on load against that module (numga).
// A silica sphere in clove oil is repelled by light, so it is held in the dark core. Its energy is
// the light averaged over its volume, times one scale (levisim's DarkFocusTweezer).
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.dark, canvas = document.getElementById('dark-canvas');
  if (!canvas || !D) return;
  var HX = 2.4, HZ = 3.6, W = 121, H = 181, N = W * H, raster = new GA.Raster(W, H);     // half-widths in μm, the same scale along both axes
  var K = 2 * Math.PI * D.n_medium / (D.wavelength_nm / 1000), PERIOD = 1.6;
  var state = { theta: D.theta_default, weight: D.gauss_weight_default, layer: 'intensity', power: 0, temp: 300 };   // power: log10 of the laser power relative to the default; temp: of the liquid, K
  // energy of the sphere in kT per unit of averaged light: it goes as the power over the temperature (the export is for 300 K)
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

  // the light on a sphere centred at (rho, z): the average over its volume, at levisim's points (offsets in μm) and weights
  var BALL = D.sphere;
  function felt(rho, z) { for (var sum = 0, q = 0; q < BALL.w.length; q++) sum += BALL.w[q] * intensity(Math.hypot(rho + BALL.x[q], BALL.y[q]), z + BALL.z[q]); return sum; }

  // The averaged light on a map of the beam, in rows of the radius over the beam's width and columns of the Gouy phase. |u|² is a
  // sum of four terms that contain neither θ nor the share of power, so each of them is averaged once, when the page loads: three
  // are the same before and behind the focus, the fourth changes its sign.
  var NR = 41, NZ = 81, zAt = [], rhoAt = new Float64Array(NR * NZ), terms = [0, 1, 2, 3].map(function () { return new Float64Array(NR * NZ); });
  for (var col = 0; col < NZ; col++) zAt.push(D.zR_um * Math.tan((2 * col - 80) * Math.PI / 180));
  for (var place = 0; place < NR * NZ; place++) {
    var row = Math.floor(place / NZ), mirror = row * NZ + NZ - 1 - (place - row * NZ), z0 = zAt[place - row * NZ], sum = [0, 0, 0, 0];
    rhoAt[place] = row / (12 * Math.SQRT2) * D.w0_um * Math.sqrt(1 + z0 * z0 / (D.zR_um * D.zR_um));
    if (mirror < place) { for (var k0 = 0; k0 < 4; k0++) terms[k0][place] = (k0 < 3 ? 1 : -1) * terms[k0][mirror]; continue; }
    for (var q0 = 0; q0 < BALL.w.length; q0++) {
      var x0 = rhoAt[place] + BALL.x[q0], y0 = BALL.y[q0], zeta = (z0 + BALL.z[q0]) / D.zR_um, spread = 1 / (1 + zeta * zeta), l = 1 - 2 * (x0 * x0 + y0 * y0) / (D.w0_um * D.w0_um) * spread, g = BALL.w[q0] * spread * Math.exp(l - 1);
      sum[0] += g; sum[1] += g * l * l; sum[2] += g * l * (1 - zeta * zeta) * spread; sum[3] += g * l * 2 * zeta * spread;
    }
    for (var k1 = 0; k1 < 4; k1++) terms[k1][place] = sum[k1];
  }
  // Where can the sphere rest at these two settings? The deepest dark pocket on the axis and the deepest one off it (a ring), each
  // with its lowest way out: from the edge of the map inwards, a place is left over the higher of its own light and its best
  // neighbour's way out. `stride` 2 takes every second row and column, for the maps. Light in units of the peak of the Gaussian alone
  function lowestNeighbour(values, at, nz) {      // of the eight around a place; on the axis (the first row) there are five
    var low = Math.min(values[at - 1], values[at + 1], values[at + nz - 1], values[at + nz], values[at + nz + 1]);
    return at < nz ? low : Math.min(low, values[at - nz - 1], values[at - nz], values[at - nz + 1]);
  }
  // the light at the minimum or on the pass next to a place of the map, and how many columns away it is: the level point of the
  // parabola through the eight places around
  function level(light, c, nz) {
    var up = c + nz, down = c < nz ? up : c - nz, gi = (light[up] - light[down]) / 2, gj = (light[c + 1] - light[c - 1]) / 2;
    var ii = light[up] + light[down] - 2 * light[c], jj = light[c + 1] + light[c - 1] - 2 * light[c], ij = c < nz ? 0 : (light[up + 1] - light[up - 1] - light[down + 1] + light[down - 1]) / 4;
    var det = ii * jj - ij * ij, di = (ij * gj - jj * gi) / det, dj = (ij * gi - ii * gj) / det;
    return Math.max(Math.abs(di), Math.abs(dj)) < 1 ? [light[c] + (gi * di + gj * dj) / 2, dj] : [light[c], 0];
  }
  var known = {};
  function pockets(theta, weight, stride) {
    var id = theta.toFixed(4) + '/' + weight.toFixed(4) + '/' + stride; if (known[id]) return known[id];
    var nr = (NR - 1) / stride + 1, nz = (NZ - 1) / stride + 1, light = new Float64Array(nr * nz), out = new Float64Array(nr * nz), i, j, c, at, step = 1, changed = true;
    var mix = 2 * Math.sqrt(weight * (1 - weight)), mixC = mix * Math.cos(theta), mixS = mix * Math.sin(theta), found = { axis: { depth: 0 }, ring: { depth: 0 } };
    for (i = 0, c = 0; i < nr; i++) for (j = 0; j < nz; j++, c++) {
      at = stride * (i * NZ + j); light[c] = weight * terms[0][at] + (1 - weight) * terms[1][at] + mixC * terms[2][at] + mixS * terms[3][at];
      out[c] = i === nr - 1 || j === 0 || j === nz - 1 ? light[c] : Infinity;
    }
    for (; changed; step = -step) {      // to and fro over the map until nothing changes
      changed = false;
      for (i = step > 0 ? 0 : nr - 2; i >= 0 && i < nr - 1; i += step) for (j = step > 0 ? 1 : nz - 2; j > 0 && j < nz - 1; j += step) {
        c = i * nz + j; if (out[c] === light[c]) continue;
        var way = Math.max(light[c], lowestNeighbour(out, c, nz)); if (way < out[c]) { out[c] = way; changed = true; }
      }
    }
    for (i = 0; i < nr - 1; i++) for (j = 1; j < nz - 1; j++) {
      c = i * nz + j; var kind = i ? 'ring' : 'axis';
      if (out[c] - light[c] > found[kind].depth && light[c] <= lowestNeighbour(light, c, nz)) found[kind] = { depth: out[c] - light[c], r: rhoAt[stride * (i * NZ + j)], z: zAt[stride * j], i: i, j: j };
    }
    [found.axis, found.ring].forEach(function (p) {
      if (!p.depth) return;
      var at = p.i * nz + p.j, pass = light.indexOf(out[at]), edge = pass >= (nr - 1) * nz || pass % nz === 0 || pass % nz === nz - 1;
      var bottom = level(light, at, nz); p.low = bottom[0]; p.dj = bottom[1];
      p.depth = Math.max(0, (edge ? light[pass] : level(light, pass, nz)[0]) - p.low);
    });
    if (found.axis.depth) {      // the walls on the two lines through it: across the beam, and the lower of the two along it
      var a = found.axis, up = 0, down = 0, wall = [-1, 0, 1].map(function (dj) { var top = 0; for (i = 0; i < nr; i++) top = Math.max(top, light[i * nz + a.j + dj]); return top; });
      a.side = wall[1] + a.dj * (wall[2] - wall[0]) / 2 + a.dj * a.dj * (wall[2] + wall[0] - 2 * wall[1]) / 2 - a.low;
      for (j = 0; j < nz; j++) if (j > a.j) up = Math.max(up, light[j] - a.low); else down = Math.max(down, light[j] - a.low);
      a.along = Math.min(up, down);
    }
    return known[id] = found;
  }
  function analyse(theta, weight, stride, power, temp) {
    var P = pockets(Math.min(theta, 2 * Math.PI - theta), weight, stride), S = scaleKT(power, temp), centre = P.axis.depth * S, ring = P.ring.depth * S;      // θ and 2π − θ are mirror images along the beam
    return { centre: centre, ring: ring, held: centre >= 10 ? 'centre' : ring >= 10 ? 'ring' : '' };
  }

  (function () {   // check against levisim: the envelope of levisim.ga, the averaged light, and the depth of the trap at the default setting
    var worst = 0, q = 0, C = D.check, depth = pockets(D.theta_default, D.gauss_weight_default, 1).axis.depth * D.potential_scale_kT / window.GA_MORE.four.dark_report.trap_depth_kT;
    C.z_over_zR.forEach(function (zz) { C.rho_over_w0.forEach(function (rr) {
      var u = envelope(rr * D.w0_um, zz * D.zR_um, D.theta_default, D.gauss_weight_default);
      worst = Math.max(worst, Math.abs(u[0] - C.re[q]), Math.abs(u[1] - C.im[q]), Math.abs(felt(rr * D.w0_um, zz * D.zR_um) - C.mean[q])); q++;
    }); });
    canvas.dataset.check = worst < 1e-5 && Math.abs(depth - 1) < 0.01 ? 'ok' : 'light differs by ' + worst.toExponential(2) + ', depth by ' + (depth - 1).toExponential(2);
  })();
  var f = null, key = '';
  function fields() {
    var id = state.theta.toFixed(4) + '/' + state.weight.toFixed(4) + '/' + state.power.toFixed(3) + '/' + state.temp.toFixed(1);
    if (f && id === key) return f; key = id;
    f = { re: new Float32Array(N), im: new Float32Array(N), I: new Float32Array(N), max: 0 };
    for (var j = 0; j < H; j++) for (var i = 0; i < W; i++) {
      var x = (i / (W - 1) * 2 - 1) * HX, z = (1 - j / (H - 1) * 2) * HZ, u = envelope(Math.abs(x), z, state.theta, state.weight), k = j * W + i;
      f.re[k] = u[0]; f.im[k] = u[1]; f.I[k] = u[0] * u[0] + u[1] * u[1]; f.max = Math.max(f.max, f.I[k]);
    }
    var A = analyse(state.theta, state.weight, 1), P = pockets(state.theta, state.weight, 1), S = scaleKT(), ring = A.held === 'ring' || !A.held && A.ring > A.centre, best = ring ? A.ring : A.centre;
    f.held = A.held; f.ring = ring ? P.ring : null; f.depth = best; f.core = intensity(0, 0); f.at = ring ? P.ring : P.axis; f.z = best > 0.5 ? f.at.z : 0;      // z: where the line of the energy curve crosses the axis
    f.kSide = S * (felt(0.15, f.z) - felt(0, f.z)) * 2 / (0.15 * 0.15);
    f.curve = []; f.floor = Infinity; for (var k = 0; k <= 240; k++) { f.curve.push(felt(k / 240 * HX, f.z)); f.floor = Math.min(f.floor, f.curve[k]); }   // where the axis is a hill, the energy is measured from the lowest point so that the hill shows
    var kT = function (v) { return v >= 10 ? Math.round(v) : v.toFixed(1); }, ringAt = ring ? f.at.r.toFixed(2) + ' μm' : '';
    f.trouble = f.held === 'centre' ? '' : f.held === 'ring' ? 'The light that the sphere feels is lowest not on the axis but on a ring ' + ringAt + ' from it, and the lowest way out of there is ' + kT(best) + ' kT high: the sphere is held, and wanders round the axis.' :
      (best < 0.5 ? 'The light, averaged over the sphere, has no dark place that is closed on all sides: the sphere is pushed out by the light.' :
      'The lowest way out of the dark ' + (ring ? 'ring, ' + ringAt + ' from the axis,' : 'core') + ' is only ' + kT(best) + ' kT high. Thermal kicks carry the sphere over a wall of a few kT; about 10 kT or more is needed to hold it.') + ' Nothing holds the sphere at this setting.';
    f.verdict = f.held === 'centre' ? '' : f.held === 'ring' ? 'OFF AXIS: held on a ring ' + ringAt + ' from the axis' : best < 0.5 ? 'UNSTABLE: no dark place closed on all sides' : 'WEAK: the sphere escapes over a ' + kT(best) + ' kT wall';
    return f;
  }

  // overdamped Brownian motion of the sphere in U = potential_scale · averaged light (units of kT), with levisim's diffusion constant in μm²/s
  var DIFF = window.GA_MORE.four.dark_report.D_m2_s * 1e12, DT = 1e-4, PACE = 0.05;      // PACE: seconds of the sphere's wandering drawn in one second
  function step() {
    var h = 0.004, r = Math.abs(bead.x), sgn = bead.x < 0 ? -1 : 1, S = scaleKT(), diff = DIFF * state.temp / 300;   // at a fixed viscosity the diffusion goes as the temperature
    var fx = -S * (felt(r + h, bead.z) - felt(r - h, bead.z)) / (2 * h) * sgn;
    var fz = -S * (felt(r, bead.z + h) - felt(r, bead.z - h)) / (2 * h), kick = Math.sqrt(2 * diff * DT);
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
      var bx0 = 10 * px, bw = sw - 20 * px, bh = sh - 20 * px, by0 = 10 * px, top = 12, base = by0 + bh - 14 * px, hgt = bh - 40 * px, q, n = 2 * (fl.curve.length - 1);
      var XX = function (x) { return bx0 + bw / 2 + x / HX * (bw / 2 - 5 * px); }, YY = function (u) { return base - u / top * hgt; };
      var SK = scaleKT(), Uof = function (x) { return (felt(Math.abs(x), fl.z) - fl.floor) * SK; }; fl.curve.forEach(function (v) { top = Math.max(top, 1.12 * (v - fl.floor) * SK); });   // the plot grows to hold the highest wall in view
      ctx.fillStyle = GA.css(GA.colours.ground, 0.84); ctx.fillRect(bx0, by0, bw, bh); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.strokeRect(bx0, by0, bw, bh);
      ctx.save(); ctx.beginPath(); ctx.rect(bx0 + 1 * px, by0 + 30 * px, bw - 2 * px, bh - 31 * px); ctx.clip();
      ctx.beginPath(); for (q = 0; q <= n; q++) { var xs = (q / n * 2 - 1) * HX, us = (fl.curve[Math.abs(q - n / 2)] - fl.floor) * SK; if (q) ctx.lineTo(XX(xs), YY(us)); else ctx.moveTo(XX(xs), YY(us)); }
      ctx.strokeStyle = GA.css(fl.held === 'centre' ? GA.colours.electric : GA.colours.magnetic); ctx.lineWidth = 1.8 * px; ctx.lineJoin = 'round'; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(bx0, YY(10)); ctx.lineTo(bx0 + bw, YY(10)); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]);
      var xb = Math.max(-HX, Math.min(HX, shown.x)); GA.trail(ctx, 'bead', XX(xb), YY(Uof(xb)) - 4.8 * px, px, { max: 50 }); GA.bead(ctx, XX(xb), YY(Uof(xb)) - 4.8 * px, 4.4 * px, px);
      ctx.restore();
      GA.label(ctx, 'energy across the beam (x)' + (Math.abs(fl.z) > 0.05 ? ' at z = ' + fl.z.toFixed(2).replace('-', '−') + ' μm' : '') + ', in kT', bx0 + 6 * px, by0 + 13 * px, px, { size: 9.5, colour: GA.css(GA.colours.ink, 0.85) });
      GA.label(ctx, (fl.ring && fl.depth > 0.5 ? 'ring ' + fl.ring.r.toFixed(2) + ' μm out, ' : '') + 'lowest way out ' + (fl.depth > 0.5 ? (fl.depth >= 10 ? Math.round(fl.depth) : fl.depth.toFixed(1)) + ' kT' : 'none') + ' · dashes: 10 kT', bx0 + 6 * px, by0 + 25 * px, px, { size: 9.5, colour: GA.css(GA.colours.dim) });
      [-2, -1, 0, 1, 2].forEach(function (um) { GA.label(ctx, um === 2 ? 'x = 2 μm' : String(um), XX(um), by0 + bh - 3 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) }); });
    })(GA.fit(side).ctx, side.width, side.height);
    if (fl.verdict) GA.banner(ctx, w, h - 62 * px, px, fl.verdict);
    GA.axes(ctx, w - 52 * px, 0.3 * h, px, { right: 'x', up: 'z', third: 'y', sense: 'in', length: 20 });
    GA.scrim(ctx, w, 86 * px);
    GA.label(ctx, CAPTIONS[state.layer][0], 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, CAPTIONS[state.layer][1], 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'θ = ' + (state.theta / Math.PI).toFixed(2) + 'π  ·  Gaussian share ' + (100 * state.weight).toFixed(0) + '%  ·  beam travels up', 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
    GA.scaleBar(ctx, w - 16 * px, h - 16 * px, 1 * sx, px, '1 μm');
    GA.label(ctx, 'sphere, ' + (1000 * D.bead_radius_um).toFixed(0) + ' nm radius, to scale', 12 * px, h - 9 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.75) });
  }

  function readout() {
    var fl = fields(), el = document.getElementById('dark-readout'); if (!el) return;
    var fmt = function (v) { return v > 0.5 ? (v >= 10 ? Math.round(v) : v.toFixed(1)) + ' kT' : 'none'; }, S = fl.depth > 0.5 ? scaleKT() : 0;
    el.innerHTML = '<div><dt>Lowest way out of the trap</dt><dd>' + fmt(fl.depth) + '</dd></div><div><dt>Wall across the beam</dt><dd>' + (fl.ring ? '–' : fmt(S * fl.at.side)) + '</dd></div><div><dt>Wall along the beam</dt><dd>' + (fl.ring ? '–' : fmt(S * fl.at.along)) + '</dd></div><div><dt>Light at the focus</dt><dd>' + (100 * fl.core / Math.max(1e-9, fl.max)).toFixed(0) + '% of peak</dd></div>' +
      '<div><dt>Mean stiffness within 150 nm of the axis, across the beam</dt><dd>' + (fl.kSide > 0 ? fl.kSide.toPrecision(2) + ' kT/μm²' : 'negative') + '</dd></div><div><dt>Verdict</dt><dd>' + (fl.held === 'centre' ? 'held on the axis' + (Math.abs(fl.z) > 0.05 ? ', at z = ' + fl.z.toFixed(2).replace('-', '−') + ' μm' : ', at the focus') : fl.held === 'ring' ? 'held on a ring, ' + fl.at.r.toFixed(2) + ' μm from the axis' : 'not held') + '</dd></div>';
    GA.warn('dark-warning', fl.trouble);
  }
  // the working-point chooser, and the lowest wall against the phase
  var mapCanvas = document.getElementById('dark-map'), critCanvas = document.getElementById('dark-criterion'), drawMap = null;
  function drawCriterion() {
    if (!critCanvas) return;
    var xs = [], centre = [], ring = [], top = 20;
    for (var th = 0; th <= 2.0001; th += 0.04) { var A = analyse(th * Math.PI, state.weight, 1); xs.push(th); centre.push(A.centre); ring.push(A.ring); top = Math.max(top, centre[centre.length - 1], ring[ring.length - 1]); }
    top = Math.ceil(top * 1.1 / 20) * 20;
    var now = analyse(state.theta, state.weight, 1), ticks = [[0, '0'], [10, '10 kT']]; for (var v = 50; v <= top; v += top > 220 ? 100 : 50) ticks.push([v, String(v)]);
    GA.chart(critCanvas, { x: [0, 2], y: [-0.04 * top, top], yLabel: 'lowest way out (kT)', yTicks: ticks, xTicks: [[0, 'θ = 0'], [0.5, 'π/2'], [1, 'π'], [1.5, '3π/2'], [2, '2π']], mark: state.theta / Math.PI,
      series: [{ x: [0, 2], y: [10, 10], colour: GA.colours.dim }, { x: xs, y: centre, colour: GA.colours.electric }, { x: xs, y: ring, colour: GA.colours.magnetic }],
      markDots: [[now.centre, GA.colours.electric], [now.ring, GA.colours.magnetic]] });
  }
  var scene = { canvas: canvas, state: state, draw: draw, pockets: pockets, mapDirty: true, always: function () { if (scene.mapDirty) { scene.mapDirty = false; if (drawMap) drawMap(); drawCriterion(); } }, onTheme: function () { scene.mapDirty = true; } };
  if (mapCanvas) drawMap = GA.workingPoint(mapCanvas, scene, { nx: 54, ny: 36, key: function () { return 'dark'; },
    axes: [
      { key: 'theta', bind: 'dark-theta', min: 0, max: 2, label: 'phase between the modes, θ', ticks: [[0, '0'], [0.5, 'π/2'], [1, 'π'], [1.5, '3π/2'], [2, '2π']] },
      { key: 'weight', bind: 'dark-weight', min: 0, max: 1, label: 'share of power in the Gaussian mode', ticks: [[0, '0%'], [0.5, '50%'], [1, '100%']] },
      { key: 'power', bind: 'dark-power', min: -1.5, max: 0.5, label: 'laser power (× the default)', ticks: [[-1.5, '0.03'], [-1, '0.1'], [-0.5, '0.3'], [0, '1'], [0.5, '3']] },
      { key: 'temp', bind: 'dark-temp', min: 270, max: 370, label: 'temperature of the liquid (K)', ticks: [[270, '270'], [300, '300'], [335, '335'], [370, '370']] }
    ],
    classes: [{ colour: 'electric', alpha: 0.6, name: 'held on the axis' }, { colour: 'dim', alpha: 0.5, name: 'held in a ring off the axis' }, { colour: 'magnetic', alpha: 0.55, name: 'not held' }],
    verdict: function (o) { var A = analyse(o.theta !== undefined ? o.theta * Math.PI : state.theta, o.weight !== undefined ? o.weight : state.weight, 2, o.power, o.temp); return A.held === 'centre' ? 0 : A.held === 'ring' ? 1 : 2; } });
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
