// Scene 3: a directional noise bath. The bead's x and y motions share one random force along the
// direction ψ, on top of the isotropic thermal force. The spectral map S(f) = χ* D χᵀ is formed
// here with the same 2x2 arithmetic as levisim.ga.directional_noise (numga), and checked on load
// against the values that module exported.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_NOISE, canvas = document.getElementById('noise-canvas');
  if (!canvas || !D) return;
  var TWO_PI = 2 * Math.PI, F0 = 118, F1 = 174;
  var state = { psi: D.psi_deg, beta: D.beta };
  var rng = GA.random(2024);

  // spectral map at frequency f [kHz]: returns Sxx, Syy, Re Sxy, Im Sxy (arbitrary common unit)
  function spectral(f, psi, beta) {
    var c = Math.cos(psi), s = Math.sin(psi), b2 = beta * beta;
    var ax = D.fx_kHz * D.fx_kHz - f * f, bx = D.gx_kHz * f, ay = D.fy_kHz * D.fy_kHz - f * f, by = D.gy_kHz * f;
    var nx = ax * ax + bx * bx, ny = ay * ay + by * by;
    // χ_j = 1/(a_j + i b_j); conj(χx) χy = (ax + i bx)(ay - i by)/(nx ny)
    var re = (ax * ay + bx * by) / (nx * ny), im = (bx * ay - ax * by) / (nx * ny), dxy = b2 * c * s;
    return [(1 + b2 * c * c) / nx, (1 + b2 * s * s) / ny, re * dxy, im * dxy];
  }
  function ellipse(S) {
    var half = 0.5 * (S[0] + S[1]), diff = 0.5 * (S[0] - S[1]), root = Math.sqrt(diff * diff + S[2] * S[2]);
    var tilt = 0.5 * Math.atan2(2 * S[2], S[0] - S[1]);
    return { major: Math.sqrt(half + root), minor: Math.sqrt(Math.max(0, half - root)), tilt: tilt };
  }

  // check against numga: the tilt of the motion ellipse at the exported frequencies
  (function () {
    var worst = 0, psi = D.psi_deg * Math.PI / 180;
    D.check.f_kHz.forEach(function (f, q) {
      var e = ellipse(spectral(f, psi, D.beta)), d = Math.abs(e.tilt * 180 / Math.PI - D.check.tilt_deg[q]);
      d = Math.min(d, Math.abs(d - 180)); worst = Math.max(worst, d);
      worst = Math.max(worst, Math.abs(e.minor / e.major - D.check.minor[q] / D.check.major[q]) * 50);
    });
    canvas.dataset.check = worst < 0.02 ? 'ok' : 'differs by ' + worst.toFixed(3);
    if (worst >= 0.02 && window.console) console.warn('levisim.ga check failed', worst);
  })();

  // fixed scales that hold for every setting of the sliders (β up to 3)
  var reference = (function () {
    var cmax = 0, lo = Infinity, hi = -Infinity;
    for (var f = F0; f <= F1; f += 0.1) {
      var S = spectral(f, Math.PI / 4, 3); cmax = Math.max(cmax, Math.abs(S[2]));
      hi = Math.max(hi, Math.log(S[0] + S[1]), Math.log(spectral(f, 0, 3)[0] + spectral(f, 0, 3)[1]), Math.log(spectral(f, Math.PI / 2, 3)[0] + spectral(f, Math.PI / 2, 3)[1]));
      var T = spectral(f, 0, 0); lo = Math.min(lo, Math.log(T[0] + T[1]));
    }
    return { cmax: cmax, lo: lo - 0.25, hi: hi + 0.25 };
  })();

  // equal-time covariance: the integral of the one-sided spectral map over frequency
  var cov = null, covKey = '';
  function covariance() {
    var id = state.psi.toFixed(2) + '/' + state.beta.toFixed(3);
    if (id === covKey) return cov; covKey = id;
    var psi = state.psi * Math.PI / 180, sxx = 0, syy = 0, sxy = 0, n = 6000, df = 600 / n;
    for (var q = 1; q < n; q++) { var S = spectral(q * df, psi, state.beta); sxx += S[0]; syy += S[1]; sxy += S[2]; }
    return (cov = { xx: sxx * df, yy: syy * df, xy: sxy * df });
  }
  var covRef = (function () { var n = 6000, df = 600 / n, s = 0; for (var q = 1; q < n; q++) s += spectral(q * df, 0, 0)[0]; return s * df; })();

  // the bead: two damped oscillators with a shared directed force, time in ms
  var Ox = TWO_PI * D.fx_kHz, Oy = TWO_PI * D.fy_kHz, Gx = TWO_PI * D.gx_kHz, Gy = TWO_PI * D.gy_kHz;
  var DT = 1 / (40 * D.fx_kHz), sigma = Math.sqrt(1 / (2 * Gx * Ox * Ox));
  var bead = { x: 0.6 * sigma, y: -0.4 * sigma, vx: 0, vy: 0, kick: 0 }, trail = [], budget = 0;
  function step() {
    var psi = state.psi * Math.PI / 180, k = 1 / Math.sqrt(DT);
    var fd = state.beta * rng.normal() * k, fx = rng.normal() * k + fd * Math.cos(psi), fy = rng.normal() * k + fd * Math.sin(psi);
    bead.vx += (-Ox * Ox * bead.x - Gx * bead.vx + fx) * DT; bead.vy += (-Oy * Oy * bead.y - Gy * bead.vy + fy) * DT;
    bead.x += bead.vx * DT; bead.y += bead.vy * DT;
    bead.kick += 0.12 * (fd / k - bead.kick);
    trail.push(bead.x, bead.y); if (trail.length > 2 * 150) trail.splice(0, 2);
  }
  for (var warm = 0; warm < 6000; warm++) step();

  var samples = (function () { var r = GA.random(11), out = []; for (var q = 0; q < 5200; q++) out.push(r.normal()); return out; })();

  var NM_PER = D.sigma_x_pm / 1000 / Math.sqrt(covariance().xx);   // nanometres per unit of the covariance's square root, from levisim's spread at the exported setting
  var lanes = document.getElementById('noise-lanes'), buffer = null, SHAPE = 704 / 358;
  if (lanes && window.GA_FILM) { lanes.parentNode.hidden = true; canvas.style.aspectRatio = '358 / 704'; var topRows = document.getElementById('noise-top-controls'); if (topRows) topRows.hidden = true; lanes = null; }   // a film shows the whole scene in one frame
  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, shown = c;
    if (lanes) {     // the page shows the animation and the spectra as two canvases with the sliders between: paint both into one buffer, then copy each part out
      if (!buffer) buffer = document.createElement('canvas');
      h = Math.round(w * SHAPE); if (buffer.width !== w || buffer.height !== h) { buffer.width = w; buffer.height = h; }
      ctx = buffer.getContext('2d');
    }
    var psi = state.psi * Math.PI / 180, beta = state.beta, ux = Math.cos(psi), uy = Math.sin(psi);
    var top = w, cx = w / 2, cy = top / 2, view = 4.6 * sigma, unit = (top / 2) / view;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);

    // advance the bead (about 2.4 oscillations per second of screen time)
    budget += dt * 2.4 * 40; while (budget >= 1) { step(); budget -= 1; }

    // the cloud: fixed standard-normal samples shaped by the covariance, the integrated spectral map
    var C = covariance(); scene.metres = [Math.sqrt(C.xx), Math.sqrt(C.yy), Math.sqrt(covRef)];
    var L11 = Math.sqrt(C.xx / covRef) * sigma, L21 = C.xy / covRef * sigma * sigma / L11, L22 = Math.sqrt(Math.max(0, C.yy / covRef * sigma * sigma - L21 * L21));
    ctx.fillStyle = GA.css(GA.colours.ink, 0.2);
    for (var q = 0; q < samples.length; q += 2) ctx.fillRect(cx + L11 * samples[q] * unit, cy - (L21 * samples[q] + L22 * samples[q + 1]) * unit, 1.3 * px, 1.3 * px);

    // trap axes
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.16); ctx.lineWidth = 1 * px;
    ctx.beginPath(); ctx.moveTo(0.06 * w, cy); ctx.lineTo(0.94 * w, cy); ctx.moveTo(cx, 0.14 * top); ctx.lineTo(cx, 0.94 * top); ctx.stroke();
    GA.label(ctx, 'x', 0.94 * w + 4 * px, cy + 4 * px, px, { size: 11, colour: GA.css(GA.colours.dim) });
    GA.label(ctx, 'y', cx + 6 * px, 0.14 * top + 8 * px, px, { size: 11, colour: GA.css(GA.colours.dim) });

    // the directed force: a double-headed arrow along u = R x R~, as long as the force is strong (β, up to the slider's 3); none when β = 0
    if (beta > 0.004) {
    var reach = 0.36 * w * beta / 3, head = Math.min(13 * px, 0.45 * reach), half = Math.min(6 * px, 0.5 * head), strength = Math.min(1, 0.55 + 0.15 * beta);
    var x1 = cx - ux * reach, y1 = cy + uy * reach, x2 = cx + ux * reach, y2 = cy - uy * reach;
    var shaft = ctx.createLinearGradient(x1, y1, x2, y2);
    shaft.addColorStop(0, GA.css(GA.colours.electric, strength)); shaft.addColorStop(0.5, GA.css(GA.colours.electric, 0.28 * strength)); shaft.addColorStop(1, GA.css(GA.colours.electric, strength));
    ctx.lineCap = 'butt';
    ctx.beginPath(); ctx.moveTo(x1 + ux * head, y1 - uy * head); ctx.lineTo(x2 - ux * head, y2 + uy * head);
    ctx.strokeStyle = GA.css(GA.colours.electric, 0.1 * strength); ctx.lineWidth = (5 + 2 * beta) * px; ctx.stroke();
    ctx.strokeStyle = shaft; ctx.lineWidth = (1.6 + 0.5 * beta) * px; ctx.stroke();
    [[x2, y2, 1], [x1, y1, -1]].forEach(function (tip) {
      var bxh = tip[0] - tip[2] * ux * head, byh = tip[1] + tip[2] * uy * head;
      ctx.beginPath(); ctx.moveTo(tip[0], tip[1]); ctx.lineTo(bxh - uy * half, byh - ux * half); ctx.lineTo(bxh + uy * half, byh + ux * half); ctx.closePath();
      ctx.fillStyle = GA.css(GA.colours.electric, strength); ctx.fill();
    });
    // its label runs along the arrow, near the upper head
    var along = Math.max(reach * 0.6, Math.min(reach + 0.12 * w, 0.2 * w));   // beside a long arrow, beyond the tip of a short one
    ctx.save(); ctx.translate(cx + ux * along, cy - uy * along); ctx.rotate(-Math.atan2(uy, ux)); if (ux < 0) ctx.rotate(Math.PI);
    GA.label(ctx, 'directed force, β = ' + beta.toFixed(2), 0, -9 * px, px, { align: 'center', size: 10.5, colour: GA.css(GA.colours.electric) });
    ctx.restore();
    }

    // 1σ ellipse of the cloud
    var e = ellipse([C.xx, C.yy, C.xy, 0]), k1 = sigma / Math.sqrt(covRef) * unit;
    ctx.save(); ctx.translate(cx, cy); ctx.rotate(-e.tilt); ctx.beginPath(); ctx.ellipse(0, 0, e.major * k1, e.minor * k1, 0, 0, TWO_PI);
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.55); ctx.lineWidth = 1 * px; ctx.setLineDash([4 * px, 4 * px]); ctx.stroke(); ctx.restore(); ctx.setLineDash([]);

    // trail and bead
    ctx.lineWidth = 1.6 * px; ctx.lineCap = 'round';
    for (var p = 2; p < trail.length; p += 2) {
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.75 * p / trail.length);
      ctx.beginPath(); ctx.moveTo(cx + trail[p - 2] * unit, cy - trail[p - 1] * unit); ctx.lineTo(cx + trail[p] * unit, cy - trail[p + 1] * unit); ctx.stroke();
    }
    var bx = cx + bead.x * unit, by = cy - bead.y * unit, kick = bead.kick * 9 * px * beta;
    ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx + ux * kick, by - uy * kick); ctx.strokeStyle = GA.css(GA.colours.electric, 0.95); ctx.lineWidth = 2.4 * px; ctx.stroke();
    GA.bead(ctx, bx, by, 5 * px, px);

    GA.label(ctx, 'One shared kick, two motions', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, '\u03c8 = ' + (state.psi > 0 ? '+' : '') + state.psi.toFixed(0) + '\u00b0   \u03b2 = ' + beta.toFixed(2), 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
    GA.label(ctx, 'dots: where the bead dwells \u00b7 dashes: 1\u03c3 \u00b7 x\u2013y correlation ' + (100 * C.xy / Math.sqrt(C.xx * C.yy)).toFixed(1) + '%', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });

    // --- the frequency axis: motion ellipses, the summed PSD and the co-spectrum ---------------------
    var left = 14 * px, right = w - 14 * px, l1 = 0.24 * w, l2 = 0.27 * w, l3 = 0.38 * w, bottom = top + l1 + l2 + l3;
    function xOf(f) { return left + (f - F0) / (F1 - F0) * (right - left); }
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.14); ctx.lineWidth = 1 * px;
    [D.fy_kHz, D.fx_kHz].forEach(function (f) { ctx.beginPath(); ctx.moveTo(xOf(f), top + 4 * px); ctx.lineTo(xOf(f), bottom + 4 * px); ctx.stroke(); });
    [130, 140, 150, 170].forEach(function (f) { GA.label(ctx, f === 170 ? '\u03c9/2\u03c0 = 170 kHz' : String(f), f === 170 ? right : xOf(f), bottom + 19 * px, px, { align: f === 170 ? 'right' : 'center', size: 10, colour: GA.css(GA.colours.dim) }); });
    GA.label(ctx, '\u03a9y/2\u03c0', xOf(D.fy_kHz) + 4 * px, top + 14 * px, px, { size: 10.5, colour: GA.css(GA.colours.dim) });
    GA.label(ctx, '\u03a9x/2\u03c0', xOf(D.fx_kHz) + 4 * px, top + 14 * px, px, { size: 10.5, colour: GA.css(GA.colours.dim) });

    // lane 1: the ellipse of Re S at each frequency, filled by the sense of circulation (the bivector part)
    var y1 = top + l1 * 0.54, rmax = Math.min(l1 * 0.34, (right - left) / 13 * 0.62), big = 0, items = [], f, S;
    for (f = 122; f <= 170.01; f += 4) { S = spectral(f, psi, beta); var el0 = ellipse(S); items.push([f, S, el0]); big = Math.max(big, el0.major); }
    items.forEach(function (it) {
      var el = it[2], Sb = it[1], r = rmax * Math.pow(el.major / big, 0.16), turn = -Sb[3] / Math.sqrt(Sb[0] * Sb[1]);
      ctx.save(); ctx.translate(xOf(it[0]), y1); ctx.rotate(-el.tilt); ctx.beginPath(); ctx.ellipse(0, 0, r, Math.max(0.8 * px, r * el.minor / el.major), 0, 0, TWO_PI);
      ctx.fillStyle = GA.css(turn >= 0 ? GA.colours.electric : GA.colours.magnetic, Math.min(0.9, 0.08 + 1.6 * Math.abs(turn))); ctx.fill();
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 1.2 * px; ctx.stroke(); ctx.restore();
    });
    GA.label(ctx, 'the path of the motion in each 4 kHz band: tilt and sense of turning', left, top + l1 - 4 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });

    // lane 2: S_xx + S_yy on a log scale, which does not know the sign of ψ
    var y2a = top + l1 + 10 * px, y2b = top + l1 + l2 - 20 * px, started = false;
    ctx.beginPath();
    for (f = F0; f <= F1; f += 0.2) {
      S = spectral(f, psi, beta); var v = (Math.log(S[0] + S[1]) - reference.lo) / (reference.hi - reference.lo); if (window.GA_AUDIT && (v > 1.0001 || v < -0.0001)) window.GA_AUDIT['noise-lane2'] = Math.max(window.GA_AUDIT['noise-lane2'] || 0, v > 1 ? v - 1 : -v); var yy = y2b - Math.max(0, Math.min(1, v)) * (y2b - y2a);
      if (started) ctx.lineTo(xOf(f), yy); else { ctx.moveTo(xOf(f), yy); started = true; }
    }
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 1.5 * px; ctx.stroke();
    GA.label(ctx, 'S\u2093\u2093 + S\u1d67\u1d67 (log scale): the same for +\u03c8 and \u2212\u03c8', left, top + l1 + l2 - 4 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });

    // lane 3: the co-spectrum C_xy = Re S_xy, whose sign is the quadrant of the force (square-root scale)
    var y3 = top + l1 + l2 + (l3 - 16 * px) / 2, amp = (l3 - 16 * px) / 2 - 4 * px;
    [[1, GA.colours.electric], [-1, GA.colours.magnetic]].forEach(function (part) {
      ctx.beginPath(); ctx.moveTo(xOf(F0), y3);
      for (var g = F0; g <= F1; g += 0.2) { var val = spectral(g, psi, beta)[2] / reference.cmax; if (window.GA_AUDIT && Math.abs(val) > 1.0001) window.GA_AUDIT['noise-lane3'] = Math.max(window.GA_AUDIT['noise-lane3'] || 0, Math.abs(val) - 1); val = (val < 0 ? -1 : 1) * Math.sqrt(Math.min(1, Math.abs(val))); ctx.lineTo(xOf(g), y3 - (val * part[0] > 0 ? val : 0) * amp); }
      ctx.lineTo(xOf(F1), y3); ctx.closePath(); ctx.fillStyle = GA.css(part[1], 0.85); ctx.fill();
    });
    ctx.beginPath(); ctx.moveTo(left, y3); ctx.lineTo(right, y3); ctx.strokeStyle = GA.css(GA.colours.ink, 0.35); ctx.lineWidth = 1 * px; ctx.stroke();
    GA.label(ctx, 'co-spectrum C\u2093\u1d67 (square-root scale): flips with the sign of \u03c8', left, bottom - 2 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
    GA.axes(ctx, 24 * px, w - 22 * px, px, { right: 'x', up: 'y', third: 'z', sense: 'out', length: 18 });
    // a length scale from levisim's spread of this motion; the bead itself (60 nm radius) is far larger than its motion and is not to scale
    GA.scaleBar(ctx, w - 14 * px, w - 14 * px, 5 / NM_PER * k1, px, '5 nm');
    GA.label(ctx, 'bead (60 nm radius) not to scale', w - 14 * px, w - 34 * px, px, { align: 'right', size: 9.5, colour: GA.css(GA.colours.dim) });
    if (lanes) {
      shown.ctx.clearRect(0, 0, shown.w, shown.h); shown.ctx.drawImage(buffer, 0, 0, w, shown.h, 0, 0, shown.w, shown.h);
      var lc = GA.fit(lanes); lc.ctx.clearRect(0, 0, lc.w, lc.h); lc.ctx.drawImage(buffer, 0, w, w, h - w, 0, 0, lc.w, lc.h);
    }
  }

  var scene = { canvas: canvas, state: state, draw: draw };
  var mirror = document.getElementById('noise-mirror');
  var showPsi = GA.bind('noise-psi', function (v) { state.psi = v; clearPreset(); sync(); });
  var showBeta = GA.bind('noise-beta', function (v) { state.beta = v; clearPreset(); sync(); });
  var clearPreset = GA.presets('noise-presets', 'noise-preset-note', function (d) { state.psi = +d.psi; state.beta = +d.beta; sync(); });
  function sync() {
    showPsi(state.psi, (state.psi > 0 ? '+' : '') + state.psi.toFixed(0) + '\u00b0');
    showBeta(state.beta, state.beta.toFixed(2));
    scene.dirty = true;
  }
  if (mirror) mirror.addEventListener('click', function () { state.psi = -state.psi; clearPreset(); sync(); });
  // drag in the trap view to turn the force direction
  var dragging = false;
  function turn(ev) {
    var box = canvas.getBoundingClientRect(), x = ev.clientX - box.left - box.width / 2, y = box.width / 2 - (ev.clientY - box.top);
    if (ev.clientY - box.top > box.width || x * x + y * y < 100) return;
    var a = Math.atan2(y, x) * 180 / Math.PI; if (a > 90) a -= 180; if (a < -90) a += 180;
    state.psi = Math.round(a); clearPreset(); sync();
  }
  canvas.addEventListener('pointerdown', function (ev) { if (ev.clientY - canvas.getBoundingClientRect().top < canvas.getBoundingClientRect().width) { dragging = true; canvas.setPointerCapture(ev.pointerId); turn(ev); } });
  canvas.addEventListener('pointermove', function (ev) { if (dragging) turn(ev); });
  canvas.addEventListener('pointerup', function () { dragging = false; });
  canvas.addEventListener('pointercancel', function () { dragging = false; });
  scene.tour = function (t) { state.psi = 45 * Math.cos(TWO_PI * t / 12); sync(); };
  scene.duration = 12;
  sync();
  if (lanes) scene.also = [lanes];
  GA.register('noise', scene);
})();
