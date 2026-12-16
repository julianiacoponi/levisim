// Scene 4: an array of particles in one cavity mode (PRR 8). Seen from above: the cavity axis runs
// left to right and the tweezers come out of the page. Each particle has two motions, x and y, at
// 45° to the cavity axis. The modes, their shapes and their brightness come from
// levisim.ga.array_modes (numga), whose roots equal the eigenvalues of levisim's drift matrix; the
// spectra are levisim's: S_aout,aout on both sides of the carrier, from which the heterodyne
// spectrum at any local-oscillator detuning follows, and the homodyne spectrum at three angles,
// from which the spectrum at any angle follows. All frequencies are ω/2π in kHz.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_ARRAY, canvas = document.getElementById('array-canvas');
  if (!canvas || !D) return;
  var TWO_PI = 2 * Math.PI, S2 = Math.SQRT1_2;
  var HET = D.het_kHz, HOM = D.hom_kHz, HET_AXIS = [0, 800], Y_LO = -0.7, Y_HI = 4.5;
  var state = { N: 8, mode: 0, model: 'equal', detect: 'het', het: 400, hom: D.theta_hom_default_deg };
  var phase = 0, growth = 0, rng = GA.random(88), photons = [], cache = {}, lost = [], pick = GA.random(2026);

  // ---- an array with particles removed, solved here (levisim.ga.array_modes in JavaScript) --------
  // Complex numbers are [re, im]. All rates are ω/2π in kHz; only the thermal occupancy needs SI.
  function cmul(a, b) { return [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]; }
  function cinv(a) { var d = a[0] * a[0] + a[1] * a[1]; return [a[0] / d, -a[1] / d]; }
  var G_C = D.g_kHz, DELTA = D.delta_kHz, KAPPA = D.kappa_kHz, GAMMA = D.gamma_kHz, HBAR = 1.0545718176461565e-34, KB = 1.380649e-23;
  var HBAR_KHZ_OVER_KBT = HBAR * TWO_PI * 1e3 / (KB * D.temperature_K);
  // the secular function 1 + c(λ) (q | K0(λ)⁻¹ q) and its derivative; its roots are the modes
  function secular(lam, Om) {
    var lk = [lam[0] + KAPPA / 2, lam[1]], lg = [lam[0] + GAMMA / 2, lam[1]], den = cmul(lk, lk); den[0] += DELTA * DELTA;
    var c = cinv(den); c = [DELTA * c[0], DELTA * c[1]];
    var dc = cmul(cmul(c, c), [-2 * lk[0] / DELTA, -2 * lk[1] / DELTA]), lg2 = cmul(lg, lg), S = [0, 0], dS = [0, 0];
    for (var j = 0; j < Om.length; j++) {
      var q2 = 4 * G_C * G_C * Om[j], ik = cinv([lg2[0] + Om[j] * Om[j], lg2[1]]), t = cmul(cmul(ik, ik), lg);
      S[0] += q2 * ik[0]; S[1] += q2 * ik[1]; dS[0] -= 2 * q2 * t[0]; dS[1] -= 2 * q2 * t[1];
    }
    var cS = cmul(c, S), a = cmul(dc, S), b = cmul(c, dS);
    return { f: [1 + cS[0], cS[1]], df: [a[0] + b[0], a[1] + b[1]] };
  }
  function newton(lam, Om) {
    for (var k = 0; k < 80; k++) {
      var s = secular(lam, Om), step = cmul(s.f, cinv(s.df));
      lam = [lam[0] - step[0], lam[1] - step[1]];
      if (!isFinite(lam[0]) || !isFinite(lam[1])) return null;
      if (Math.hypot(step[0], step[1]) < 1e-11 * (Math.hypot(lam[0], lam[1]) + 1)) return lam;
    }
    return null;
  }
  // the coefficients of a_out and a_out† on each input at ω/2π = f, as their weighted squares: S_aa and the homodyne spectrum at 0°, 45°, 90°
  function spectraAt(f, Om) {
    var eta = cinv([KAPPA / 2, -(f + DELTA)]), etc = cinv([KAPPA / 2, -(f - DELTA)]), M = Om.length, chi = [], chc = [], Sig = [0, 0], j;
    for (j = 0; j < M; j++) { chi[j] = cinv([GAMMA / 2, -(f - Om[j])]); chc[j] = cinv([GAMMA / 2, -(f + Om[j])]); Sig[0] += G_C * G_C * (chi[j][0] - chc[j][0]); Sig[1] += G_C * G_C * (chi[j][1] - chc[j][1]); }
    var Dn = cmul(Sig, [eta[0] - etc[0], eta[1] - etc[1]]); Dn[0] += 1; var iD = cinv(Dn), rk = Math.sqrt(KAPPA), rg = Math.sqrt(GAMMA);
    var out = [0, 0, 0, 0], ROT = [[1, 0], [S2, S2], [0, 1]];
    function add(z, weight, extraA, extraD) {            // one input: its coefficient z on Z, its weight, and what it adds directly to a_out or a_out†
      var a = cmul([eta[1] * rk, -eta[0] * rk], z), d = cmul([-etc[1] * rk, etc[0] * rk], z);   // -i√κ η Z and +i√κ η̃ Z
      if (extraA) { a[0] += extraA[0]; a[1] += extraA[1]; }
      if (extraD) { d[0] += extraD[0]; d[1] += extraD[1]; }
      out[0] += weight * (a[0] * a[0] + a[1] * a[1]);
      for (var r = 0; r < 3; r++) { var e = ROT[r], u = cmul(e, a), v = cmul([e[0], -e[1]], d), re = u[0] + v[0], im = u[1] + v[1]; out[1 + r] += weight * (re * re + im * im); }
    }
    var iSig = [-Sig[1], Sig[0]];
    add(cmul(cmul(iSig, [rk * eta[0], rk * eta[1]]), iD), 1, [1 - KAPPA * eta[0], -KAPPA * eta[1]], null);
    add(cmul(cmul(iSig, [rk * etc[0], rk * etc[1]]), iD), 0, null, [1 - KAPPA * etc[0], -KAPPA * etc[1]]);
    for (j = 0; j < M; j++) {
      var n = 1 / Math.expm1(HBAR_KHZ_OVER_KBT * Om[j]);
      add(cmul([G_C * rg * chi[j][0], G_C * rg * chi[j][1]], iD), n + 1, null, null);
      add(cmul([G_C * rg * chc[j][0], G_C * rg * chc[j][1]], iD), n, null, null);
    }
    return out;
  }
  // the modes, their shapes and the spectra of the particles in `keep` (indices into the full array), frequencies unchanged
  function solve(full, keep) {
    var Om = [], index = [], j, k;
    keep.forEach(function (p) { Om.push(full.bare_kHz[2 * p], full.bare_kHz[2 * p + 1]); index.push(2 * p, 2 * p + 1); });
    var M = Om.length, sorted = Om.slice().sort(function (a, b) { return a - b; }), roots = [];
    function push(lam) { if (lam && !roots.some(function (r) { return Math.hypot(r[0] - lam[0], r[1] - lam[1]) < 1e-6; })) { roots.push(lam); return true; } return false; }
    for (j = 0; j + 1 < M; j++) {                       // one nearly dark mode between each pair of neighbouring teeth
      var lo = sorted[j], hi = sorted[j + 1], found = false;
      [0.5, 0.3, 0.7, 0.15, 0.85, 0.05, 0.95].forEach(function (u) { if (!found) { var r = newton([-GAMMA / 2, -(lo + u * (hi - lo))], Om); if (r && -r[1] > lo - 1e-9 && -r[1] < hi + 1e-9) found = push(r); } });
    }
    // the bright mode: start from its static frequency, where 1 + c(0) Σ q²/(Ω² - μ) = 0
    var c0 = DELTA / (KAPPA * KAPPA / 4 + DELTA * DELTA);
    function stat(mu) { var v = 1; for (var m = 0; m < M; m++) v += c0 * 4 * G_C * G_C * Om[m] / (Om[m] * Om[m] - mu); return v; }
    var stable = stat(0) > 0, a = -1e7, b = sorted[0] * sorted[0] * (1 - 1e-12);
    for (k = 0; k < 200; k++) { var mid = 0.5 * (a + b); if (stat(mid) > 0) a = mid; else b = mid; }
    if (stable) {
      var bright = newton([-0.05 * KAPPA, -Math.sqrt(Math.max(a, 0.04 * sorted[0] * sorted[0]))], Om);
      if (bright && -bright[1] < sorted[0] && bright[0] < 0) push([bright[0], Math.min(bright[1], 0)]);
    } else {                                            // past the static limit one root is real and positive: the runaway
      var x0 = 0, x1 = 1e4;
      for (k = 0; k < 200; k++) { var xm = 0.5 * (x0 + x1); if (secular([xm, 0], Om).f[0] < 0) x0 = xm; else x1 = xm; }
      push([x0, 0]);
    }
    roots.sort(function (r1, r2) { return r2[1] - r1[1]; });   // lowest frequency first (Im λ = -Ω)
    var modes = [], amp = new Float32Array(roots.length * M), ph = new Float32Array(roots.length * M);
    roots.forEach(function (lam, r) {
      var lg = [lam[0] + GAMMA / 2, lam[1]], lg2 = cmul(lg, lg), u = [], norm = 0, ov = [0, 0], q2 = 0, top = 0, at = 0;
      for (j = 0; j < M; j++) { var qj = 2 * G_C * Math.sqrt(Om[j]), uj = cinv([lg2[0] + Om[j] * Om[j], lg2[1]]); uj = [qj * uj[0], qj * uj[1]]; u.push(uj); norm += uj[0] * uj[0] + uj[1] * uj[1]; ov[0] += qj * uj[0]; ov[1] += qj * uj[1]; q2 += qj * qj; }
      for (j = 0; j < M; j++) { var mag = Math.sqrt(Om[j]) * Math.hypot(u[j][0], u[j][1]); if (mag > top) { top = mag; at = j; } }
      var ref = Math.atan2(u[at][1], u[at][0]);
      for (j = 0; j < M; j++) { amp[r * M + j] = Math.sqrt(Om[j]) * Math.hypot(u[j][0], u[j][1]) / top; ph[r * M + j] = Math.atan2(u[j][1], u[j][0]) - ref; }
      modes.push({ f: Math.abs(lam[1]) < 1e-7 ? 0 : -lam[1], width: -2 * lam[0], bright: (ov[0] * ov[0] + ov[1] * ov[1]) / (q2 * norm) });
    });
    var data = { amp: amp, phase: ph };
    if (stable) {
      data.Saa = new Float32Array(HET[2]); data.hom0 = new Float32Array(HOM[2]); data.hom45 = new Float32Array(HOM[2]); data.hom90 = new Float32Array(HOM[2]);
      for (k = 0; k < HET[2]; k++) data.Saa[k] = spectraAt(HET[0] + k * (HET[1] - HET[0]) / (HET[2] - 1), Om)[0];
      var peak = 1;
      for (k = 0; k < HOM[2]; k++) { var sp = spectraAt(HOM[0] + k * (HOM[1] - HOM[0]) / (HOM[2] - 1), Om); data.hom0[k] = sp[1]; data.hom45[k] = sp[2]; data.hom90[k] = sp[3]; peak = Math.max(peak, sp[1], sp[3], 2 * sp[2]); }
      for (k = 0; k < HET[2]; k++) peak = Math.max(peak, 2 * data.Saa[k]);
      data.top = Math.log(peak) / Math.LN10 + 0.15;   // a comb with gaps can have sharper peaks than the full one: the axis grows to hold them
    }
    return { set: { bare_kHz: Om, modes: modes, stable: stable, index: index }, data: data };
  }

  function current() {
    var key = state.model + '/' + state.N, set = D.models[state.model][String(state.N)];
    if (lost.length) {
      key += '/' + lost.join(',');
      if (!cache[key]) { var keep = []; for (var p = 0; p < state.N; p++) if (lost.indexOf(p) < 0) keep.push(p); cache[key] = solve(set, keep); }
      var hit = cache[key];
      state.mode = Math.max(0, Math.min(hit.set.modes.length - 1, state.mode));
      return { set: hit.set, data: hit.data, M: hit.set.bare_kHz.length };
    }
    if (!cache[key]) {
      var c = { amp: GA.decode(set.amp), phase: GA.decode(set.phase) };
      if (set.stable) {
        c.Saa = GA.decode8(set.log10_Saa).map(function (v) { return Math.pow(10, v); });
        ['hom0', 'hom45', 'hom90'].forEach(function (name) { c[name] = GA.decode(set['log10_' + name]).map(function (v) { return Math.pow(10, v); }); });
      }
      cache[key] = c;
    }
    state.mode = Math.max(0, Math.min(set.modes.length - 1, state.mode));
    return { set: set, data: cache[key], M: set.bare_kHz.length };
  }
  function Saa(c, f) {   // S_aout,aout at ω/2π = f, flat (shot noise) beyond the exported window
    var u = (Math.max(HET[0], Math.min(HET[1], f)) - HET[0]) / (HET[1] - HET[0]) * (HET[2] - 1), i = Math.min(HET[2] - 2, Math.floor(u)), t = u - i;
    return c.Saa[i] * (1 - t) + c.Saa[i + 1] * t;
  }
  function label(index) { return (index % 2 ? 'y' : 'x') + String(Math.floor(index / 2) + 1).split('').map(function (d) { return String.fromCharCode(0x2080 + (+d)); }).join(''); }

  function draw(t, dt) {
    if (drawMap) drawMap();
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, cur = current(), set = cur.set, data = cur.data, M = cur.M, N = state.N, q, j;
    var mode = set.modes[state.mode], unstable = !set.stable, runaway = unstable && mode.width < 0;
    var amp = function (k) { return data.amp[state.mode * M + k]; }, ph = function (k) { return data.phase[state.mode * M + k]; };
    phase += dt * TWO_PI * mode.f / 300 * 1.05;
    growth = runaway ? (growth + dt / 2.6) % 1 : 0;
    var swell = runaway ? 0.12 * Math.exp(2.2 * growth) : 1;          // a runaway mode grows, then the picture starts again
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);

    // --- the cavity from above -------------------------------------------------------------------
    var mL = 0.07 * w, mR = 0.84 * w, y0 = 0.37 * w, band = 0.15 * w, L = mR - mL;
    var light = runaway ? Math.min(1, swell * swell * 0.9) : mode.bright * (0.5 + 0.5 * Math.cos(2 * phase));
    var fringes = 2 * (N + 1), cols = Math.round(L / (1.5 * px));
    for (q = 0; q < cols; q++) {
      var xf = (q + 0.5) / cols, sq = Math.sin(Math.PI * fringes * xf); sq *= sq;
      var grd = ctx.createLinearGradient(0, y0 - band, 0, y0 + band), alpha = sq * (0.07 + 0.8 * light);
      grd.addColorStop(0, GA.css(GA.colours.electric, 0)); grd.addColorStop(0.5, GA.css(GA.colours.electric, alpha)); grd.addColorStop(1, GA.css(GA.colours.electric, 0));
      ctx.fillStyle = grd; ctx.fillRect(mL + xf * L - 0.5 * L / cols, y0 - band, L / cols + 0.6, 2 * band);
    }
    [mL, mR].forEach(function (mx, side) {
      var sgn = side ? 1 : -1;
      ctx.beginPath(); ctx.moveTo(mx, y0 - 1.25 * band); ctx.quadraticCurveTo(mx + sgn * 0.035 * w, y0, mx, y0 + 1.25 * band);
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.92); ctx.lineWidth = 3 * px; ctx.lineCap = 'round'; ctx.stroke();
    });

    // light leaking through the right mirror towards the detector
    var emit = dt > 0 ? 190 * dt * light : 0;
    while (emit > 0) { if (emit >= 1 || rng() < emit) photons.push({ x: mR + 0.02 * w, y: y0 + (rng() - 0.5) * 0.5 * band, v: 0.16 + 0.03 * rng() }); emit -= 1; }
    ctx.fillStyle = GA.css(GA.colours.electric, 0.9);
    for (q = photons.length - 1; q >= 0; q--) {
      var p = photons[q]; p.x += p.v * w * dt;
      if (p.x > w + 4) { photons.splice(q, 1); continue; }
      ctx.fillRect(p.x - 3 * px, p.y - 0.6 * px, 6 * px, 1.4 * px);
    }
    GA.label(ctx, 'detector', w - 6 * px, y0 + 0.72 * band, px, { align: 'right', size: 10, colour: GA.css(GA.colours.dim) });

    // the particles: each moves by x_j along one diagonal and y_j along the other
    var spacing = L / (N + 1), A = Math.min(0.42 * spacing, 0.075 * w), dot = (N > 10 ? 3.1 : 4.4) * px, glow = Math.min(0.05 * w, 0.62 * spacing);
    var seat = 0;
    for (j = 0; j < N; j++) {
      var bx = mL + (j + 1) * spacing;
      if (lost.indexOf(j) >= 0) {                        // an empty site: the particle that was here has been lost
        ctx.beginPath(); ctx.arc(bx, y0, 1.6 * dot, 0, TWO_PI); ctx.strokeStyle = GA.css(GA.colours.ink, 0.45); ctx.lineWidth = 1 * px; ctx.setLineDash([2 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]);
        continue;
      }
      var ax = amp(2 * seat), ay = amp(2 * seat + 1), pxj = ph(2 * seat), pyj = ph(2 * seat + 1); seat++;
      var halo = ctx.createRadialGradient(bx, y0, 0, bx, y0, glow);
      halo.addColorStop(0, GA.css(GA.colours.magnetic, 0.32)); halo.addColorStop(1, GA.css(GA.colours.magnetic, 0));
      ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(bx, y0, glow, 0, TWO_PI); ctx.fill();
      var xn, yn;
      if (runaway) {
        xn = ax * Math.cos(pxj) * swell; yn = ay * Math.cos(pyj) * swell;
        ctx.beginPath(); ctx.moveTo(bx, y0); ctx.lineTo(bx + A * S2 * (xn + yn), y0 - A * S2 * (xn - yn)); ctx.strokeStyle = GA.css(GA.colours.ink, 0.4); ctx.lineWidth = 1 * px; ctx.stroke();
      } else {
        ctx.beginPath();
        for (q = 0; q <= 40; q++) {
          var a = q / 40 * TWO_PI, xs = ax * Math.cos(a + pxj), ys = ay * Math.cos(a + pyj), sx = bx + A * S2 * (xs + ys), sy = y0 - A * S2 * (xs - ys);
          if (q) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
        }
        ctx.strokeStyle = GA.css(GA.colours.ink, 0.35); ctx.lineWidth = 1 * px; ctx.stroke();
        xn = ax * Math.cos(phase + pxj); yn = ay * Math.cos(phase + pyj);
      }
      GA.trail(ctx, 'p' + j, bx + A * S2 * (xn + yn), y0 - A * S2 * (xn - yn), px, { max: 18, alpha: 0.5 });
      GA.bead(ctx, bx + A * S2 * (xn + yn), y0 - A * S2 * (xn - yn), 1.25 * dot, px);
    }
    // the two directions of motion, drawn once at the left
    var kx = 0.05 * w, ky = 0.585 * w, arm = 0.03 * w;
    [[1, 1, 'x'], [1, -1, 'y']].forEach(function (dir) {
      ctx.beginPath(); ctx.moveTo(kx, ky); ctx.lineTo(kx + arm * dir[0], ky - arm * dir[1]); ctx.strokeStyle = GA.css(GA.colours.dim); ctx.lineWidth = 1.2 * px; ctx.stroke();
      GA.label(ctx, dir[2], kx + (arm + 5 * px) * dir[0], ky - (arm + 5 * px) * dir[1] + 4 * px, px, { size: 10.5, colour: GA.css(GA.colours.dim) });
    });
    GA.label(ctx, 'cavity axis →  ' + D.cavity_length_mm + ' mm long · not to scale', kx + 0.11 * w, ky + 4 * px, px, { size: 10.5, colour: GA.css(GA.colours.dim) });
    // the third axis, at the corner where x and y meet: the tweezers travel along z, out of the page
    ctx.beginPath(); ctx.arc(kx, ky, 4.6 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fill(); ctx.strokeStyle = GA.css(GA.colours.dim); ctx.lineWidth = 1.2 * px; ctx.stroke(); ctx.beginPath(); ctx.arc(kx, ky, 1.5 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.dim); ctx.fill();
    GA.label(ctx, 'z', kx - 9 * px, ky + 4 * px, px, { align: 'center', size: 10.5, colour: GA.css(GA.colours.dim) });

    var bright = state.mode === 0 || mode.bright > 0.5;
    GA.label(ctx, runaway ? 'No steady state' : bright ? 'The collective bright mode' : 'A nearly dark mode', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, runaway ? 'the light’s pull has beaten the traps: the array slides apart' : bright ? 'every particle swings along the cavity axis, and the light follows' : 'the motions cancel in the direction the light can see', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    var numbers = runaway ? 'growth rate/2π ' + (-mode.width / 2).toFixed(1) + ' kHz' : 'Ω/2π ' + mode.f.toFixed(1) + ' kHz  ·  Γ/2π ' + (Math.abs(mode.width) < 10 ? mode.width.toFixed(2) : mode.width.toFixed(1)) + ' kHz';
    GA.label(ctx, 'N = ' + N + (lost.length ? ' − ' + lost.length + ' lost' : '') + '  ·  ' + numbers + '  ·  ' + (100 * mode.bright).toFixed(mode.bright < 0.1 ? 1 : 0) + '% along q' + (unstable && !runaway ? '  ·  array unstable' : ''), 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });

    // --- the mode shape: the component of the mode along each motion --------------------------------
    var left = 14 * px, right = w - 14 * px, sTop = 0.69 * w, sMid = sTop + 0.07 * w, sAmp = 0.06 * w, slot = (right - left) / M;
    ctx.beginPath(); ctx.moveTo(left, sMid); ctx.lineTo(right, sMid); ctx.strokeStyle = GA.css(GA.colours.ink, 0.25); ctx.lineWidth = 1 * px; ctx.stroke();
    for (q = 0; q < M; q++) {
      var val = amp(q) * Math.cos(ph(q)), bw = Math.min(0.6 * slot, 16 * px), cxq = left + (q + 0.5) * slot;
      ctx.fillStyle = GA.css(val >= 0 ? GA.colours.electric : GA.colours.magnetic, 0.9);
      ctx.fillRect(cxq - bw / 2, sMid - Math.max(0, val) * sAmp, bw, Math.abs(val) * sAmp);
      if (M <= 16) GA.label(ctx, label(set.index ? set.index[q] : q), cxq, sMid + sAmp + 9 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) });
    }
    GA.label(ctx, 'mode shape: how far each motion swings, and which way', left, sTop - 6 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });

    // --- the spectrum of the light leaving the cavity ----------------------------------------------
    var pTop = 0.915 * w, pBot = h - 26 * px, het = state.detect === 'het', axis = het ? HET_AXIS : [HOM[0], HOM[1]];
    function xOf(f) { return left + (f - axis[0]) / (axis[1] - axis[0]) * (right - left); }
    var yHi = Math.max(Y_HI, data.top || 0);
    function yOf(v) { return pBot - (Math.max(Y_LO, Math.min(yHi, v)) - Y_LO) / (yHi - Y_LO) * (pBot - pTop - 14 * px); }
    // where a mechanical frequency f shows up on this axis: both sidebands of a heterodyne record, or f itself
    function places(f) { return het ? [Math.abs(state.het - f), state.het + f] : [f]; }
    set.bare_kHz.forEach(function (f) {
      places(f).forEach(function (g) { if (g < axis[0] || g > axis[1]) return; ctx.beginPath(); ctx.moveTo(xOf(g), pTop); ctx.lineTo(xOf(g), pTop + 9 * px); ctx.strokeStyle = GA.css(GA.colours.magnetic, 0.95); ctx.lineWidth = (M > 20 ? 1 : 1.6) * px; ctx.stroke(); });
    });
    if (lost.length) lost.forEach(function (p0) { [2 * p0, 2 * p0 + 1].forEach(function (k0) { places(D.models[state.model][String(N)].bare_kHz[k0]).forEach(function (g) { if (g < axis[0] || g > axis[1]) return; ctx.beginPath(); ctx.moveTo(xOf(g), pTop); ctx.lineTo(xOf(g), pTop + 9 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.4); ctx.lineWidth = 1 * px; ctx.setLineDash([2 * px, 2 * px]); ctx.stroke(); ctx.setLineDash([]); }); }); });
    if (set.stable) {
      var n = 1201, xs2 = new Float32Array(n), ys2 = new Float32Array(n), th = state.hom * Math.PI / 180, cth = Math.cos(th), sth = Math.sin(th);
      for (q = 0; q < n; q++) {
        var f = axis[0] + q / (n - 1) * (axis[1] - axis[0]), S;
        if (het) S = Saa(data, state.het - f) + Saa(data, state.het + f) - 1;
        else { var u = (f - HOM[0]) / (HOM[1] - HOM[0]) * (HOM[2] - 1), i0 = Math.min(HOM[2] - 2, Math.floor(u)), tt = u - i0, pick = function (arr) { return arr[i0] * (1 - tt) + arr[i0 + 1] * tt; }, s0 = pick(data.hom0), s45 = pick(data.hom45), s90 = pick(data.hom90); S = s0 * cth * cth + s90 * sth * sth + (2 * s45 - s0 - s90) * sth * cth; }
        var lg = Math.log(Math.max(1e-3, S)) / Math.LN10;
        if (window.GA_AUDIT && (lg > yHi || lg < Y_LO)) window.GA_AUDIT['array-spectrum'] = Math.max(window.GA_AUDIT['array-spectrum'] || 0, lg > yHi ? lg - yHi : Y_LO - lg);
        xs2[q] = xOf(f); ys2[q] = yOf(lg);
      }
      ctx.beginPath(); ctx.moveTo(xs2[0], pBot); for (q = 0; q < n; q++) ctx.lineTo(xs2[q], ys2[q]); ctx.lineTo(xs2[n - 1], pBot); ctx.closePath(); ctx.fillStyle = GA.css(GA.colours.electric, 0.22); ctx.fill();
      ctx.beginPath(); for (q = 0; q < n; q++) { if (q) ctx.lineTo(xs2[q], ys2[q]); else ctx.moveTo(xs2[q], ys2[q]); }
      ctx.strokeStyle = GA.css(GA.colours.electric); ctx.lineWidth = 1.4 * px; ctx.lineJoin = 'round'; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(left, yOf(0)); ctx.lineTo(right, yOf(0)); ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 4 * px]); ctx.stroke(); ctx.setLineDash([]);
      GA.label(ctx, 'shot noise', (left + right) / 2, yOf(0) - 4 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) });
    } else {
      GA.label(ctx, 'no stationary spectrum: this array is unstable', (left + right) / 2, (pTop + pBot) / 2 + 6 * px, px, { align: 'center', size: 11, colour: GA.css(GA.colours.ink, 0.75) });
    }
    set.modes.forEach(function (m, index) {
      places(m.f).forEach(function (g) {
        if (g < axis[0] || g > axis[1]) { if (window.GA_AUDIT && set.stable && !het) window.GA_AUDIT['array-mode-off-axis'] = Math.max(window.GA_AUDIT['array-mode-off-axis'] || 0, g < axis[0] ? axis[0] - g : g - axis[1]); return; }
        ctx.beginPath(); ctx.arc(xOf(g), pBot, (index === state.mode ? 4.6 : M > 20 ? 1.9 : 2.6) * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink, index === state.mode ? 1 : 0.6); ctx.fill();
      });
    });
    places(mode.f).forEach(function (g) { if (g < axis[0] || g > axis[1]) return; ctx.beginPath(); ctx.moveTo(xOf(g), pTop + 12 * px); ctx.lineTo(xOf(g), pBot); ctx.strokeStyle = GA.css(GA.colours.ink, 0.95); ctx.lineWidth = 1.3 * px; ctx.stroke(); });
    var ticks = het ? [0, 200, 400, 800] : [0, 100, 200, 400];
    ticks.forEach(function (f, index) { GA.label(ctx, index === ticks.length - 1 ? 'ω/2π = ' + f + ' kHz' : String(f), xOf(f), h - 8 * px, px, { align: index === 0 ? 'left' : index === ticks.length - 1 ? 'right' : 'center', size: 10, colour: GA.css(GA.colours.dim) }); });
    GA.label(ctx, (het ? 'heterodyne spectrum, Ωhet/2π = ' + state.het.toFixed(0) + ' kHz' : 'homodyne spectrum, θhom = ' + state.hom.toFixed(0) + '°') + ' (log scale)', left, pTop - 6 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
    scene.places = function (f) { return places(f); }; scene.axis = axis;
  }

  var scene = { canvas: canvas, state: state, draw: draw };
  var mIn = document.getElementById('array-mode'), hetRow = document.getElementById('array-het-row'), homRow = document.getElementById('array-hom-row');
  // the map: is there a steady state, and is the mode on show the one the light sees?
  var mapCanvas = document.getElementById('array-map'), drawMap = mapCanvas && GA.workingPoint(mapCanvas, { mapDirty: true }, { nx: 64, ny: 48, key: function () { return state.model; },
    axes: GA.sliderAxes('array-bright-mode', {
      'array-n': { key: 'N', label: 'number of particles, N', ticks: [[1, '1'], [4, '4'], [8, '8'], [12, '12'], [16, '16']] },
      'array-mode': { key: 'mode', label: 'mode shown, lowest first', ticks: [[0, '1st'], [5, '6th'], [10, '11th'], [15, '16th']] },
      'array-het': { key: 'het', label: 'heterodyne frequency', ticks: [] }, 'array-hom': { key: 'hom', label: 'homodyne angle', ticks: [] } }),
    classes: [{ colour: 'electric', alpha: 0.6, name: 'the bright mode: the light sees it' }, { colour: 'dim', alpha: 0.45, name: 'a nearly dark mode' }, { colour: 'magnetic', alpha: 0.55, name: 'no steady state: the array gives way' }, { colour: 'ground', alpha: 0, name: 'no such mode (fewer than that many)' }],
    verdict: function (o) {
      var N = Math.max(1, Math.min(16, Math.round(o.N !== undefined ? o.N : state.N))), set = D.models[state.model][String(N)], k = Math.round(o.mode !== undefined ? o.mode : state.mode);
      if (!set.stable) return 2; if (k >= set.modes.length) return 3;
      return set.modes[k].bright > 0.5 ? 0 : 1;
    } });
  var showN = GA.bind('array-n', function (v) { state.N = v; lost = []; clearPreset(); sync(); });
  var showMode = GA.bind('array-mode', function (v) { state.mode = v; clearPreset(); sync(); });
  var showHet = GA.bind('array-het', function (v) { state.het = v; sync(); });
  var showHom = GA.bind('array-hom', function (v) { state.hom = v; sync(); });
  var clearPreset = GA.presets('array-presets', 'array-preset-note', function (d) { state.N = +d.n; state.mode = +d.mode; state.model = 'equal'; lost = []; selectModel('equal'); sync(); });
  var selectModel = GA.segmented(document.getElementById('array-model'), function (v) { state.model = v; lost = []; clearPreset(); sync(); });
  var selectDetect = GA.segmented(document.getElementById('array-detect'), function (v) { state.detect = v; sync(); });
  var loseBtn = document.getElementById('array-lose'), backBtn = document.getElementById('array-reinstate'), lossNote = document.getElementById('array-loss-note');
  // up to half of the particles (rounded down) can be lost; each keeps its place empty and the others keep their frequencies
  if (loseBtn) loseBtn.addEventListener('click', function () {
    var present = []; for (var p = 0; p < state.N; p++) if (lost.indexOf(p) < 0) present.push(p);
    if (lost.length >= Math.floor(state.N / 2)) return;
    lost.push(present[Math.floor(pick() * present.length)]); clearPreset(); sync();
  });
  if (backBtn) backBtn.addEventListener('click', function () { lost.pop(); clearPreset(); sync(); });
  function sync() {
    var cur = current(), most = Math.floor(state.N / 2);
    GA.warn('array-warning', cur.set.stable ? '' : 'With ' + (state.N - lost.length) + ' particles at this coupling the light pulls the bright mode harder than the traps hold it: its static stiffness is negative, one root of the secular equation is real and positive, and the array has no steady state. Fewer particles restore it' + (lost.length ? '.' : ': try losing some.'));
    if (loseBtn) loseBtn.disabled = lost.length >= most;
    if (backBtn) backBtn.hidden = !lost.length;
    if (lossNote) lossNote.textContent = most === 0 ? 'needs at least two particles' : lost.length ? 'lost ' + lost.map(function (p) { return p + 1; }).join(', ') + ' (' + lost.length + ' of at most ' + most + '); the rest keep their frequencies' : 'up to ' + most + ' of ' + state.N + ' can be lost';
    if (mIn) mIn.max = cur.set.modes.length - 1;
    showN(state.N, String(state.N));
    showMode(state.mode, state.mode === 0 ? (cur.set.stable ? 'bright' : 'runaway') : 'mode ' + (state.mode + 1));
    showHet(state.het, state.het.toFixed(0) + ' kHz'); showHom(state.hom, state.hom.toFixed(0) + '°');
    if (hetRow) hetRow.hidden = state.detect !== 'het';
    if (homRow) homRow.hidden = state.detect !== 'hom';
    scene.dirty = true;
  }
  // tap the spectrum to pick the mode nearest that frequency
  canvas.addEventListener('pointerdown', function (ev) {
    var box = canvas.getBoundingClientRect(), x = ev.clientX - box.left, y = ev.clientY - box.top;
    if (y < 0.86 * box.width || !scene.axis) return;
    var f = scene.axis[0] + (x - 14) / (box.width - 28) * (scene.axis[1] - scene.axis[0]), set = current().set, best = 0, gap = Infinity;
    set.modes.forEach(function (m, index) { scene.places(m.f).forEach(function (g) { if (Math.abs(g - f) < gap) { gap = Math.abs(g - f); best = index; } }); });
    state.mode = best; clearPreset(); sync();
  });
  scene.tour = function (t) {
    var N = 8, mode = 0, het = 400, detect = 'het', hom = 45;
    if (t >= 4 && t < 8.5) mode = 1 + Math.min(14, Math.floor((t - 4) / (4.5 / 15)));
    else if (t >= 8.5 && t < 12.5) het = 400 - 400 * GA.ease((t - 8.5) / 1.8) + 400 * GA.ease((t - 10.5) / 1.8);
    else if (t >= 12.5 && t < 16) { detect = 'hom'; hom = 180 * GA.ease((t - 12.6) / 3.2); }
    else if (t >= 16) N = Math.min(13, 8 + Math.floor((t - 16) / 0.75));
    if (N !== state.N || mode !== state.mode || het !== state.het || detect !== state.detect || hom !== state.hom) {
      state.N = N; state.mode = mode; state.het = het; state.hom = hom; lost = [];
      if (detect !== state.detect) { state.detect = detect; selectDetect(detect); }
      sync();
    }
  };
  scene.duration = 22;
  // check: solving the full comb of eight here must give levisim's exported modes and spectrum
  (function () {
    var full = D.models.equal['8'], keep = [0, 1, 2, 3, 4, 5, 6, 7], mine = solve(full, keep), worst = mine.set.modes.length === full.modes.length ? 0 : 1;
    mine.set.modes.forEach(function (m, k) { if (full.modes[k]) worst = Math.max(worst, Math.abs(m.f - full.modes[k].f) / 300, Math.abs(m.width - full.modes[k].width) / 300); });
    var ref = GA.decode8(full.log10_Saa); for (var k = 0; k < HET[2]; k += 7) worst = Math.max(worst, Math.abs(Math.log(mine.data.Saa[k]) / Math.LN10 - ref[k]) / 20);
    canvas.dataset.check = worst < 2e-3 ? 'ok' : 'differs by ' + worst.toExponential(2);
  })();
  scene.reset = function () { lost = []; phase = 0; growth = 0; photons.length = 0; sync(); };
  scene.solve = solve; scene.lose = function (list) { lost = list.slice(); sync(); };
  selectModel(state.model); selectDetect(state.detect); sync();
  scene.clocks = function () { return [['An oscillation at 300 kHz', 1 / 3e5, 1 / 1.05, 'motion']]; };
  scene.clockNote = 'Every motion of the array is slowed by the same factor, so their frequencies keep their true ratios.';
  GA.register('array', scene);
})();
