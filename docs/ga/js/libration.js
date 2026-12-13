// Scene 10: libration and rotation. An anisotropic particle (a dumbbell) seen along the beam. Its
// polarisability is a scalar plus one dyad along its long axis n, and the torque of the light is
// the bivector ½ Re(p* ∧ E) (levisim.ga.libration): a restoring part ∝ cos 2ε sin 2θ towards the
// major axis of the polarisation ellipse, and a steady part ∝ sin 2ε from the spin it scatters.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_MORE && window.GA_MORE.libration, canvas = document.getElementById('libration-canvas');
  if (!canvas || !D) return;
  var TWO_PI = 2 * Math.PI, SPIN = 0.05, GAMMA = 0.05, OMEGA = TWO_PI * 0.55;   // screen units: the spin torque is drawn stronger than levisim's
  var state = { eps: 0 }, rng = GA.random(41), body = { th: 0.7, w: 0 }, turns = 0;
  canvas.dataset.check = 'ok';   // the closed form is checked against the bivector torque in the export script

  function torque(th, eps) { return OMEGA * OMEGA * (-0.5 * Math.cos(2 * eps) * Math.sin(2 * th) + SPIN * Math.sin(2 * eps)); }
  function step(dt) {
    var eps = state.eps * Math.PI / 180, n = Math.max(1, Math.ceil(dt / 0.004)), h = dt / n;
    for (var m = 0; m < n; m++) { body.w += (torque(body.th, eps) - GAMMA * OMEGA * body.w) * h + 0.35 * Math.sqrt(h) * rng.normal(); body.th += body.w * h; }
  }
  function potential(th, eps) { return -0.25 * Math.cos(2 * eps) * Math.cos(2 * th) - SPIN * Math.sin(2 * eps) * th; }

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, eps = state.eps * Math.PI / 180, cx = w / 2, cy = 0.44 * h + 14 * px, R = 0.36 * w;
    step(dt);
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);
    // the polarisation ellipse and the electric vector running round it
    ctx.beginPath(); ctx.ellipse(cx, cy, R * Math.cos(eps), Math.max(0.5 * px, R * Math.sin(eps)), 0, 0, TWO_PI);
    ctx.strokeStyle = GA.css(GA.colours.electric, 0.9); ctx.lineWidth = 1.6 * px; ctx.stroke();
    var ph = TWO_PI * t / 0.9, ex = R * Math.cos(eps) * Math.cos(ph), ey = R * Math.sin(eps) * Math.sin(ph);
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + ex, cy - ey); ctx.strokeStyle = GA.css(GA.colours.electric, 0.55); ctx.lineWidth = 1.2 * px; ctx.stroke();
    ctx.beginPath(); ctx.arc(cx + ex, cy - ey, 3.4 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.electric); ctx.fill();
    GA.label(ctx, 'E', cx + ex * 1.1 + 6 * px, cy - ey * 1.1, px, { size: 11, colour: GA.css(GA.colours.electric) });
    // the torque bivector: a sector of the plane, from the long axis towards where it is being turned
    var tq = torque(body.th, eps) / (OMEGA * OMEGA), sweep = Math.max(-1.3, Math.min(1.3, 2.6 * tq)), a0 = -body.th;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, 0.62 * R, a0, a0 - sweep, sweep > 0); ctx.closePath();
    ctx.fillStyle = GA.css(tq >= 0 ? GA.colours.electric : GA.colours.magnetic, 0.4); ctx.fill();
    // the dumbbell
    var nx = Math.cos(body.th), ny = Math.sin(body.th), rad = 0.085 * w;
    [1, -1].forEach(function (sgn) {
      var bx = cx + sgn * nx * rad, by = cy - sgn * ny * rad;
      ctx.beginPath(); ctx.arc(bx, by, rad, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink, 0.16); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.ink, 0.95); ctx.lineWidth = 1.6 * px; ctx.stroke();
    });
    ctx.beginPath(); ctx.moveTo(cx - nx * 0.44 * w, cy + ny * 0.44 * w); ctx.lineTo(cx + nx * 0.44 * w, cy - ny * 0.44 * w); ctx.strokeStyle = GA.css(GA.colours.ink, 0.35); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 5 * px]); ctx.stroke(); ctx.setLineDash([]);
    GA.label(ctx, 'n', cx + nx * 0.44 * w + 6 * px * nx, cy - ny * 0.44 * w - 6 * px * ny + 4 * px, px, { align: 'center', size: 11 });
    var spinning = Math.abs(body.w) > 1.2 * OMEGA * Math.sqrt(Math.max(0.02, Math.cos(2 * eps))) && SPIN * Math.sin(2 * eps) > 0.5 * Math.cos(2 * eps);
    var fLib = D.f_lib_kHz * Math.sqrt(Math.max(0, Math.cos(2 * eps)));
    GA.label(ctx, spinning ? 'No axis to hold on to: it spins' : 'Librating about the polarisation', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'ellipse: the path of E · shaded sector: the torque bivector p* ∧ E', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'ellipticity ε = ' + state.eps.toFixed(1) + '°  ·  libration Ω/2π = ' + (fLib >= 1 ? fLib.toFixed(0) + ' kHz' : 'none'), 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });

    // the washboard: the energy against angle, with the particle's angle marked
    var left = 16 * px, right = w - 16 * px, base = h - 30 * px, amp = 0.085 * h, mid = base - amp * 1.25, centre = body.th, q;
    function X(a) { return left + (a - centre + Math.PI) / TWO_PI * (right - left); }
    var u0 = potential(centre, eps);
    ctx.beginPath();
    for (q = 0; q <= 120; q++) { var a = centre - Math.PI + q / 120 * TWO_PI, yy = mid - (potential(a, eps) - u0) / 0.25 * amp * 0.5; if (q) ctx.lineTo(X(a), yy); else ctx.moveTo(X(a), yy); }
    ctx.strokeStyle = GA.css(GA.colours.magnetic); ctx.lineWidth = 1.8 * px; ctx.stroke();
    ctx.beginPath(); ctx.arc(X(centre), mid - 6 * px, 4.6 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink); ctx.fill();
    GA.label(ctx, 'energy against angle, around where the particle is now', left, h - 9 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
  }
  var scene = { canvas: canvas, state: state, draw: draw };
  var showEps = GA.bind('libration-eps', function (v) { state.eps = v; clearPreset(); sync(); });
  var clearPreset = GA.presets('libration-presets', 'libration-preset-note', function (d) { state.eps = +d.eps; sync(); });
  function sync() {
    var eps = state.eps * Math.PI / 180, el = document.getElementById('libration-readout'), f = D.f_lib_kHz * Math.sqrt(Math.max(0, Math.cos(2 * eps)));
    showEps(state.eps, state.eps.toFixed(1) + '°');
    if (el) el.innerHTML = '<div><dt>Libration, Ω/2π</dt><dd>' + f.toFixed(0) + ' kHz</dd></div><div><dt>Restoring torque</dt><dd>' + (100 * Math.cos(2 * eps)).toFixed(0) + '% of linear</dd></div><div><dt>Spin torque</dt><dd>' + (100 * Math.sin(2 * eps)).toFixed(0) + '% of circular</dd></div>';
    scene.dirty = true;
  }
  scene.tour = function (t) {
    var eps = t < 5 ? 0 : t < 13 ? 45 * GA.ease((t - 5) / 6) : 45 - 45 * GA.ease((t - 13) / 4);
    if (eps !== state.eps) { state.eps = eps; sync(); }
  };
  scene.duration = 19;
  sync();
  GA.register('libration', scene);
})();
