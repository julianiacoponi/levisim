// Scene 10: libration and rotation. An anisotropic particle (a dumbbell) seen along the beam. Its
// polarisability is a scalar plus one dyad along its long axis n, and the torque of the light is
// the bivector ½ Re(p* ∧ E) (levisim.ga.libration): a restoring part ∝ cos 2ε sin 2θ towards the
// major axis of the polarisation ellipse, and a steady part ∝ sin 2ε from the spin it scatters.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.libration, canvas = document.getElementById('libration-canvas');
  if (!canvas || !D) return;
  var TWO_PI = 2 * Math.PI, SPIN = 0.05, OMEGA = TWO_PI * 0.55;   // screen units: the spin torque is drawn stronger than levisim's
  var state = { eps: 0, damp: -1.3, power: 0, temp: Math.log(300) / Math.LN10 },      // power: log10 of the laser power relative to the experiment's; temp: log10 of the gas temperature in K
       rng = GA.random(41), body = { th: 0.7, w: 0 }, turns = 0, past = [];

  // the torque in units of OMEGA²: the restoring part is in units of ½ Δα E²
  function torque(th, eps) { return OMEGA * OMEGA * (-0.5 * Math.cos(2 * eps) * Math.sin(2 * th) + SPIN * Math.sin(2 * eps)); }
  function step(dt) {
    var eps = state.eps * Math.PI / 180, n = Math.max(1, Math.ceil(dt / 0.004)), h = dt / n, GAMMA = Math.pow(10, state.damp);   // damping by the gas, in units of the libration rate: the kicks grow with it, so the temperature stays the same
    for (var m = 0; m < n; m++) { body.w += (torque(body.th, eps) - GAMMA * OMEGA * body.w) * h + 0.35 * Math.sqrt(GAMMA / 0.05) * Math.sqrt(Math.pow(10, state.temp) / 300 / Math.pow(10, state.power)) * Math.sqrt(h) * rng.normal(); body.th += body.w * h; }
  }
  function potential(th, eps) { return -0.25 * Math.cos(2 * eps) * Math.cos(2 * th) - SPIN * Math.sin(2 * eps) * th; }
  (function () {   // check against the bivector torque of levisim.ga, and the potential against the torque
    var worst = 0, h = 1e-4;
    D.check.forEach(function (c) {
      var mine = torque(c[1], c[0]) / (OMEGA * OMEGA);
      worst = Math.max(worst, Math.abs(mine - SPIN * Math.sin(2 * c[0]) - c[2]), Math.abs((potential(c[1] + h, c[0]) - potential(c[1] - h, c[0])) / (2 * h) + mine));
    });
    canvas.dataset.check = worst < 1e-6 ? 'ok' : 'differs by ' + worst.toExponential(2);
  })();

  // a tilted view of the plane of polarisation, with the beam running up through it. The camera
  // drifts slowly from side to side, so that near and far parts move against each other.
  function draw(t, dt) {
    if (drawMap) drawMap();
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, eps = state.eps * Math.PI / 180, cx = w / 2, cy = 0.47 * h, R = 0.33 * w;
    step(dt);
    var az = 0.45 + 0.42 * Math.sin(TWO_PI * t / 16), ca = Math.cos(az), sa = Math.sin(az), SE = Math.sin(0.56), CE = Math.cos(0.56), Z = 0.25 * h / CE;
    function P(x, y, z) { var xr = x * ca - y * sa, yr = x * sa + y * ca, f = 1 / (1 + 0.16 * yr / R); return [cx + xr * f, cy - (yr * SE + z * CE) * f, f, yr]; }
    function path(points) { ctx.beginPath(); points.forEach(function (p, k) { if (k) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); }
    function ring(rx, ry, z) { var pts = []; for (var k = 0; k <= 72; k++) { var a = TWO_PI * k / 72; pts.push(P(rx * Math.cos(a), ry * Math.sin(a), z)); } return pts; }
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);
    var ph = TWO_PI * t / 0.9, kz = TWO_PI / (Z / 1.4), ae = R * Math.cos(eps), be = R * Math.sin(eps), q, a, b;
    function tip(z) { return [ae * Math.cos(ph - kz * z), be * Math.sin(ph - kz * z), z]; }
    // the wave along the beam: the tip of E at each height, a flat wave for linear light and a helix for circular
    function wave(z0, z1, strength) {
      var n = 60, prev = null;
      for (q = 0; q <= n; q++) {
        var z = z0 + (z1 - z0) * q / n, e = tip(z), p = P(e[0], e[1], e[2]), o = P(0, 0, z), fade = strength * (1 - 0.75 * Math.abs(z) / Z);
        if (q % 3 === 0) { ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(p[0], p[1]); ctx.strokeStyle = GA.css(GA.colours.electric, 0.3 * fade); ctx.lineWidth = 1 * px; ctx.stroke(); }
        if (prev) { ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(p[0], p[1]); ctx.strokeStyle = GA.css(GA.colours.electric, 0.95 * fade); ctx.lineWidth = (1.2 + 1.2 * p[2]) * px; ctx.stroke(); }
        prev = p;
      }
    }
    function axis(z0, z1, alpha) { a = P(0, 0, z0); b = P(0, 0, z1); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = GA.css(GA.colours.ink, alpha); ctx.lineWidth = 1 * px; ctx.stroke(); }
    // below the plane
    axis(-Z, 0, 0.25); wave(-Z, -0.12 * Z, 0.55);
    // the plane of polarisation: a disc with rings and its two axes
    path(ring(1.28 * R, 1.28 * R, 0)); ctx.fillStyle = GA.css(GA.colours.ink, 0.07); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.stroke();
    path(ring(0.64 * R, 0.64 * R, 0)); ctx.strokeStyle = GA.css(GA.colours.ink, 0.12); ctx.stroke();
    [[1, 0], [0, 1]].forEach(function (d) { a = P(-1.28 * R * d[0], -1.28 * R * d[1], 0); b = P(1.28 * R * d[0], 1.28 * R * d[1], 0); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = GA.css(GA.colours.ink, 0.14); ctx.stroke(); });
    [[1.36, 0, 'x'], [0, 1.36, 'y']].forEach(function (d) { var e2 = P(d[0] * R, d[1] * R, 0); GA.label(ctx, d[2], e2[0], e2[1] + 4 * px, px, { align: 'center', size: 11, colour: GA.css(GA.colours.ink, 0.85) }); });
    // the polarisation ellipse lying in it
    path(ring(ae, Math.max(0.004 * R, be), 0)); ctx.strokeStyle = GA.css(GA.colours.electric, 0.95); ctx.lineWidth = 1.8 * px; ctx.stroke();
    // the torque bivector: a sector of the plane, from the long axis towards where it is being turned
    var tq = torque(body.th, eps) / (OMEGA * OMEGA), sweep = Math.max(-1.3, Math.min(1.3, 2.6 * tq)), sector = [P(0, 0, 0)];
    for (q = 0; q <= 24; q++) { var sa2 = body.th + sweep * q / 24; sector.push(P(0.8 * R * Math.cos(sa2), 0.8 * R * Math.sin(sa2), 0)); }
    path(sector); ctx.closePath(); ctx.fillStyle = GA.css(tq >= 0 ? GA.colours.electric : GA.colours.magnetic, 0.42); ctx.fill();
    // the long axis n, and the shadow of the dumbbell on the plane
    var nx = Math.cos(body.th), ny = Math.sin(body.th), rad = 0.3 * R, lift = 1.05 * rad;
    a = P(-1.28 * R * nx, -1.28 * R * ny, 0); b = P(1.28 * R * nx, 1.28 * R * ny, 0);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = GA.css(GA.colours.ink, 0.45); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 5 * px]); ctx.stroke(); ctx.setLineDash([]);
    GA.label(ctx, 'n', b[0] + 8 * px * (b[0] > cx ? 1 : -1), b[1] + 4 * px, px, { align: 'center', size: 11 });
    [1, -1].forEach(function (sgn) { path(ring(rad, rad, 0).map(function (p0, k) { var an = TWO_PI * k / 72; return P(sgn * nx * rad + rad * Math.cos(an), sgn * ny * rad + rad * Math.sin(an), 0); })); ctx.fillStyle = 'rgba(0, 0, 0, 0.28)'; ctx.fill(); });
    // where the two spheres have just been: a faint trail of their centres, redrawn through the moving camera
    if (!past.length || Math.abs(past[past.length - 1] - body.th) > 0.004) { past.push(body.th); if (past.length > 46) past.shift(); }
    [1, -1].forEach(function (sgn) { for (q = 1; q < past.length; q++) { a = P(sgn * rad * Math.cos(past[q - 1]), sgn * rad * Math.sin(past[q - 1]), lift); b = P(sgn * rad * Math.cos(past[q]), sgn * rad * Math.sin(past[q]), lift);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = GA.css(GA.colours.ink, 0.5 * q / past.length); ctx.lineWidth = 1.6 * px; ctx.lineCap = 'round'; ctx.stroke(); } });
    // the dumbbell: two shaded spheres just above the plane, the farther one first
    var balls = [1, -1].map(function (sgn) { return P(sgn * nx * rad, sgn * ny * rad, lift); }).sort(function (u, v) { return v[3] - u[3]; });
    balls.forEach(function (p) {
      var r = rad * p[2], g = ctx.createRadialGradient(p[0] - 0.38 * r, p[1] - 0.42 * r, 0.06 * r, p[0], p[1], r);
      g.addColorStop(0, 'rgba(255, 255, 255, 0.98)'); g.addColorStop(0.35, 'rgba(188, 200, 222, 0.95)'); g.addColorStop(1, 'rgba(62, 76, 108, 0.96)');
      ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, TWO_PI); ctx.fillStyle = g; ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.ink, 0.55); ctx.lineWidth = 1 * px; ctx.stroke();
    });
    // the electric vector in the plane, and the wave above it
    var e0 = tip(0); a = P(0, 0, 0); b = P(e0[0], e0[1], 0);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = GA.css(GA.colours.electric, 0.75); ctx.lineWidth = 1.6 * px; ctx.stroke();
    ctx.beginPath(); ctx.arc(b[0], b[1], 3.8 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.electric); ctx.fill();
    GA.label(ctx, 'E', b[0] + 8 * px, b[1] + 4 * px, px, { size: 11, colour: GA.css(GA.colours.electric) });
    axis(lift + rad, Z, 0.3); wave(lift + 1.25 * rad, Z, 1);
    a = P(0, 0, Z); ctx.beginPath(); ctx.moveTo(a[0], a[1] - 9 * px); ctx.lineTo(a[0] - 4.5 * px, a[1]); ctx.lineTo(a[0] + 4.5 * px, a[1]); ctx.closePath(); ctx.fillStyle = GA.css(GA.colours.ink, 0.55); ctx.fill();
    GA.label(ctx, 'z (beam)', a[0] + 9 * px, a[1] - 2 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.7) });
    GA.scaleBar(ctx, w - 14 * px, 0.74 * h, rad / 0.573, px, '100 nm');   // each sphere of the dumbbell is 57.3 nm in radius
    var spinning = Math.abs(body.w) > 1.2 * OMEGA * Math.sqrt(Math.max(0.02, Math.cos(2 * eps))) && SPIN * Math.sin(2 * eps) > 0.5 * Math.cos(2 * eps);
    var fLib = D.f_lib_kHz * Math.sqrt(Math.pow(10, state.power) * Math.max(0, Math.cos(2 * eps)));
    GA.scrim(ctx, w, 80 * px);
    GA.label(ctx, spinning ? 'No axis to hold on to: it spins' : 'Librating about the polarisation', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'disc: plane of polarisation · wave: E along the beam · sector: torque p* ∧ E', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'ellipticity ε = ' + state.eps.toFixed(1) + '°  ·  libration Ω/2π = ' + (fLib >= 1 ? fLib.toFixed(0) + ' kHz' : 'none'), 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });

    // the washboard: the energy against angle, with the particle's angle marked
    var left = 16 * px, right = w - 16 * px, base = h - 30 * px, amp = 0.05 * h, mid = base - amp * 1.25, centre = body.th, q;
    function X(a) { return left + (a - centre + Math.PI) / TWO_PI * (right - left); }
    var u0 = potential(centre, eps);
    ctx.beginPath();
    for (q = 0; q <= 120; q++) { var a = centre - Math.PI + q / 120 * TWO_PI, yy = mid - (potential(a, eps) - u0) / 0.25 * amp * 0.5; if (q) ctx.lineTo(X(a), yy); else ctx.moveTo(X(a), yy); }
    ctx.strokeStyle = GA.css(GA.colours.magnetic); ctx.lineWidth = 1.8 * px; ctx.stroke();
    GA.bead(ctx, X(centre), mid - 6 * px, 4.8 * px, px);
    GA.label(ctx, 'energy against angle, around where the particle is now', left, h - 9 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
  }
  var scene = { canvas: canvas, state: state, draw: draw };
  var showEps = GA.bind('libration-eps', function (v) { state.eps = v; clearPreset(); sync(); });
  scene.reset = function () { body.th = 0.7; body.w = 0; past.length = 0; };
  // the map: is there still a well to librate in, or does the spin torque carry the particle round?
  var mapCanvas = document.getElementById('libration-map'), drawMap = mapCanvas && GA.workingPoint(mapCanvas, { mapDirty: true }, { nx: 80, ny: 60, key: function () { return 'libration'; },
    axes: GA.sliderAxes('libration', {
      'libration-eps': { key: 'eps', label: 'ellipticity, ε', ticks: [[0, '0°'], [15, '15°'], [30, '30°'], [45, '45°']] },
      'libration-damp': { key: 'damp', label: 'gas damping (× the libration rate)', ticks: [[-2, '0.01'], [-1.3, '0.05'], [-0.3, '0.5']] },
      'libration-power': { key: 'power', label: 'laser power (W)', ticks: [[-1, '0.1'], [-0.5, '0.33'], [0, '1.05'], [0.5, '3.3']] },
      'libration-temp': { key: 'temp', label: 'gas temperature (K)', ticks: [[1.5, '32'], [2, '100'], [2.5, '316'], [3, '1000']] } }),
    classes: [{ colour: 'electric', alpha: 0.6, name: 'librates, and the libration rings' }, { colour: 'electric', alpha: 0.22, name: 'held near the polarisation, overdamped' }, { colour: 'magnetic', alpha: 0.55, name: 'no well left: the light spins it' }],
    verdict: function (o) {
      var eps = (o.eps !== undefined ? o.eps : state.eps) * Math.PI / 180, damp = Math.pow(10, o.damp !== undefined ? o.damp : state.damp);
      if (0.5 * Math.cos(2 * eps) <= SPIN * Math.sin(2 * eps)) return 2;            // the restoring torque can no longer balance the spin torque anywhere
      return Math.sqrt(Math.cos(2 * eps)) / damp >= 0.5 ? 0 : 1;
    } });
  var showPower = GA.bind('libration-power', function (v) { state.power = v; sync(); });
  var showTemp = GA.bind('libration-temp', function (v) { state.temp = v; sync(); });
  var showDamp = GA.bind('libration-damp', function (v) { state.damp = v; sync(); });
  var clearPreset = GA.presets('libration-presets', 'libration-preset-note', function (d) { state.eps = +d.eps; sync(); });
  function sync() {
    var eps = state.eps * Math.PI / 180, el = document.getElementById('libration-readout'), f = D.f_lib_kHz * Math.sqrt(Math.pow(10, state.power) * Math.max(0, Math.cos(2 * eps)));
    showEps(state.eps, state.eps.toFixed(1) + '°');
    showPower(state.power, (1.05 * Math.pow(10, state.power)).toPrecision(2) + ' W'); showTemp(state.temp, (+Math.pow(10, state.temp).toPrecision(2)).toFixed(0) + ' K');
    var gas = Math.pow(10, state.damp); showDamp(state.damp, 'Γ = ' + gas.toFixed(gas < 0.1 ? 3 : 2) + ' Ω');
    if (el) el.innerHTML = '<div><dt>Libration, Ω/2π</dt><dd>' + f.toFixed(0) + ' kHz</dd></div><div><dt>Restoring torque</dt><dd>' + (100 * Math.cos(2 * eps)).toFixed(0) + '% of linear</dd></div><div><dt>Spin torque</dt><dd>' + (100 * Math.sin(2 * eps)).toFixed(0) + '% of circular</dd></div><div><dt>Spin the gas allows (drawn scale)</dt><dd>' + (SPIN * Math.sin(2 * eps) / gas < 0.005 ? 'none' : (SPIN * Math.sin(2 * eps) / gas).toFixed(2) + ' × Ω') + '</dd></div>';
    scene.dirty = true;
  }
  scene.tour = function (t) {
    var eps = t < 5 ? 0 : t < 13 ? 45 * GA.ease((t - 5) / 6) : 45 - 45 * GA.ease((t - 13) / 4);
    if (eps !== state.eps) { state.eps = eps; sync(); }
  };
  scene.duration = 19;
  sync();
  scene.clocks = function () { var eps = state.eps * Math.PI / 180, f = D.f_lib_kHz * Math.sqrt(Math.pow(10, state.power) * Math.max(0, Math.cos(2 * eps))); return [['One cycle of the light', D.wavelength_nm * 1e-9 / 299792458, 0.9, 'light']].concat(f >= 1 ? [['One libration', 1e-3 / f, 2 * Math.PI / (OMEGA * Math.sqrt(Math.max(0.02, Math.cos(2 * eps)))), 'libration']] : []); };
  scene.clockNote = 'The light and the particle are slowed by different amounts.';
  GA.register('libration', scene);
})();
