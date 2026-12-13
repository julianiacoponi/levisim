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
  var phase = 0, growth = 0, rng = GA.random(88), photons = [], cache = {};

  function current() {
    var key = state.model + '/' + state.N, set = D.models[state.model][String(state.N)];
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
    for (j = 0; j < N; j++) {
      var bx = mL + (j + 1) * spacing, ax = amp(2 * j), ay = amp(2 * j + 1), pxj = ph(2 * j), pyj = ph(2 * j + 1);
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
      ctx.beginPath(); ctx.arc(bx + A * S2 * (xn + yn), y0 - A * S2 * (xn - yn), dot, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink); ctx.fill();
    }
    // the two directions of motion, drawn once at the left
    var kx = 0.05 * w, ky = 0.585 * w, arm = 0.03 * w;
    [[1, 1, 'x'], [1, -1, 'y']].forEach(function (dir) {
      ctx.beginPath(); ctx.moveTo(kx, ky); ctx.lineTo(kx + arm * dir[0], ky - arm * dir[1]); ctx.strokeStyle = GA.css(GA.colours.dim); ctx.lineWidth = 1.2 * px; ctx.stroke();
      GA.label(ctx, dir[2], kx + (arm + 5 * px) * dir[0], ky - (arm + 5 * px) * dir[1] + 4 * px, px, { size: 10.5, colour: GA.css(GA.colours.dim) });
    });
    GA.label(ctx, 'cavity axis →', kx + 0.11 * w, ky + 4 * px, px, { size: 10.5, colour: GA.css(GA.colours.dim) });

    var bright = state.mode === 0 || mode.bright > 0.5;
    GA.label(ctx, runaway ? 'No steady state' : bright ? 'The collective bright mode' : 'A nearly dark mode', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, runaway ? 'the light’s pull has beaten the traps: the array slides apart' : bright ? 'every particle swings along the cavity axis, and the light follows' : 'the motions cancel in the direction the light can see', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    var numbers = runaway ? 'growth rate/2π ' + (-mode.width / 2).toFixed(1) + ' kHz' : 'Ω/2π ' + mode.f.toFixed(1) + ' kHz  ·  Γ/2π ' + (Math.abs(mode.width) < 10 ? mode.width.toFixed(2) : mode.width.toFixed(1)) + ' kHz';
    GA.label(ctx, 'N = ' + N + '  ·  ' + numbers + '  ·  ' + (100 * mode.bright).toFixed(mode.bright < 0.1 ? 1 : 0) + '% along q' + (unstable && !runaway ? '  ·  array unstable' : ''), 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });

    // --- the mode shape: the component of the mode along each motion --------------------------------
    var left = 14 * px, right = w - 14 * px, sTop = 0.69 * w, sMid = sTop + 0.07 * w, sAmp = 0.06 * w, slot = (right - left) / M;
    ctx.beginPath(); ctx.moveTo(left, sMid); ctx.lineTo(right, sMid); ctx.strokeStyle = GA.css(GA.colours.ink, 0.25); ctx.lineWidth = 1 * px; ctx.stroke();
    for (q = 0; q < M; q++) {
      var val = amp(q) * Math.cos(ph(q)), bw = Math.min(0.6 * slot, 16 * px), cxq = left + (q + 0.5) * slot;
      ctx.fillStyle = GA.css(val >= 0 ? GA.colours.electric : GA.colours.magnetic, 0.9);
      ctx.fillRect(cxq - bw / 2, sMid - Math.max(0, val) * sAmp, bw, Math.abs(val) * sAmp);
      if (M <= 16) GA.label(ctx, label(q), cxq, sMid + sAmp + 9 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.dim) });
    }
    GA.label(ctx, 'mode shape: how far each motion swings, and which way', left, sTop - 6 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });

    // --- the spectrum of the light leaving the cavity ----------------------------------------------
    var pTop = 0.915 * w, pBot = h - 26 * px, het = state.detect === 'het', axis = het ? HET_AXIS : [HOM[0], HOM[1]];
    function xOf(f) { return left + (f - axis[0]) / (axis[1] - axis[0]) * (right - left); }
    function yOf(v) { return pBot - (Math.max(Y_LO, Math.min(Y_HI, v)) - Y_LO) / (Y_HI - Y_LO) * (pBot - pTop - 14 * px); }
    // where a mechanical frequency f shows up on this axis: both sidebands of a heterodyne record, or f itself
    function places(f) { return het ? [Math.abs(state.het - f), state.het + f] : [f]; }
    set.bare_kHz.forEach(function (f) {
      places(f).forEach(function (g) { if (g < axis[0] || g > axis[1]) return; ctx.beginPath(); ctx.moveTo(xOf(g), pTop); ctx.lineTo(xOf(g), pTop + 9 * px); ctx.strokeStyle = GA.css(GA.colours.magnetic, 0.95); ctx.lineWidth = (M > 20 ? 1 : 1.6) * px; ctx.stroke(); });
    });
    if (set.stable) {
      var n = 1201, xs2 = new Float32Array(n), ys2 = new Float32Array(n), th = state.hom * Math.PI / 180, cth = Math.cos(th), sth = Math.sin(th);
      for (q = 0; q < n; q++) {
        var f = axis[0] + q / (n - 1) * (axis[1] - axis[0]), S;
        if (het) S = Saa(data, state.het - f) + Saa(data, -f - state.het) - 1;
        else { var u = (f - HOM[0]) / (HOM[1] - HOM[0]) * (HOM[2] - 1), i0 = Math.min(HOM[2] - 2, Math.floor(u)), tt = u - i0, pick = function (arr) { return arr[i0] * (1 - tt) + arr[i0 + 1] * tt; }, s0 = pick(data.hom0), s45 = pick(data.hom45), s90 = pick(data.hom90); S = s0 * cth * cth + s90 * sth * sth + (2 * s45 - s0 - s90) * sth * cth; }
        var lg = Math.log(Math.max(1e-3, S)) / Math.LN10;
        if (window.GA_AUDIT && (lg > Y_HI || lg < Y_LO)) window.GA_AUDIT['array-spectrum'] = Math.max(window.GA_AUDIT['array-spectrum'] || 0, lg > Y_HI ? lg - Y_HI : Y_LO - lg);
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
    var ticks = het ? [0, 200, 400, 800] : [0, 100, 200, 300, 400];
    ticks.forEach(function (f, index) { GA.label(ctx, index === ticks.length - 1 ? 'ω/2π = ' + f + ' kHz' : String(f), xOf(f), h - 8 * px, px, { align: index === 0 ? 'left' : index === ticks.length - 1 ? 'right' : 'center', size: 10, colour: GA.css(GA.colours.dim) }); });
    GA.label(ctx, (het ? 'heterodyne spectrum, Ωhet/2π = ' + state.het.toFixed(0) + ' kHz' : 'homodyne spectrum, θhom = ' + state.hom.toFixed(0) + '°') + ' (log scale)', left, pTop - 6 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
    scene.places = function (f) { return places(f); }; scene.axis = axis;
  }

  var scene = { canvas: canvas, state: state, draw: draw };
  var mIn = document.getElementById('array-mode'), hetRow = document.getElementById('array-het-row'), homRow = document.getElementById('array-hom-row');
  var showN = GA.bind('array-n', function (v) { state.N = v; clearPreset(); sync(); });
  var showMode = GA.bind('array-mode', function (v) { state.mode = v; clearPreset(); sync(); });
  var showHet = GA.bind('array-het', function (v) { state.het = v; sync(); });
  var showHom = GA.bind('array-hom', function (v) { state.hom = v; sync(); });
  var clearPreset = GA.presets('array-presets', 'array-preset-note', function (d) { state.N = +d.n; state.mode = +d.mode; state.model = 'equal'; selectModel('equal'); sync(); });
  var selectModel = GA.segmented(document.getElementById('array-model'), function (v) { state.model = v; clearPreset(); sync(); });
  var selectDetect = GA.segmented(document.getElementById('array-detect'), function (v) { state.detect = v; sync(); });
  function sync() {
    var cur = current();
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
      state.N = N; state.mode = mode; state.het = het; state.hom = hom;
      if (detect !== state.detect) { state.detect = detect; selectDetect(detect); }
      sync();
    }
  };
  scene.duration = 22;
  selectModel(state.model); selectDetect(state.detect); sync();
  GA.register('array', scene);
})();
