// Scene 2: coherent scattering. The bead is a dipole p (along y) driven by the tweezer, which
// comes out of the page; the cavity mode is a standing wave along d = (sin θ, cos θ). In this
// plane both fields are F = (E_x, E_y) + Z H_z e_xy. The dipole phasors come from
// levisim.ga.coherent_scattering.dipole_field (numga); the standing wave is the closed form that
// the export script checks against levisim.ga.coherent_scattering.standing_wave.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_SCATTER, canvas = document.getElementById('scatter-canvas');
  if (!canvas || !D) return;
  var SCALE = 2, B = (D.n - 1) * SCALE + 1, N = B * B, HALF = D.half_wavelengths, TWO_PI = 2 * Math.PI;
  var raster = new GA.Raster(B, B), flow = new GA.Flow(300, 5);
  var state = { theta: D.theta_default_deg, phi: 0.0, layer: 'field', tracers: true , delta: -450, radius: 60.1 };
  var PERIOD = 1.9, GAIN = 3.4, MODE = 0.85;

  // undo the flattening (kr)³/(1 + (kr)²) applied for storage, giving the dipole's true phasors
  var dip = {};
  ['Ex', 'Ey', 'Hz'].forEach(function (name) {
    dip[name + 'r'] = GA.upsample(GA.decode(D[name].re), D.n, D.n, B, B);
    dip[name + 'i'] = GA.upsample(GA.decode(D[name].im), D.n, D.n, B, B);
  });
  var X = new Float32Array(N), Y = new Float32Array(N), k;
  for (var j = 0; j < B; j++) for (var i = 0; i < B; i++) {
    k = j * B + i; X[k] = (i / (B - 1) * 2 - 1) * HALF; Y[k] = (1 - j / (B - 1) * 2) * HALF;
    var kr = TWO_PI * Math.max(0.02, Math.sqrt(X[k] * X[k] + Y[k] * Y[k])), unflatten = GAIN * (1 + kr * kr) / (kr * kr * kr);
    dip.Exr[k] *= unflatten; dip.Exi[k] *= unflatten; dip.Eyr[k] *= unflatten; dip.Eyi[k] *= unflatten; dip.Hzr[k] *= unflatten; dip.Hzi[k] *= unflatten;
  }
  var cosU = new Float32Array(N), sinU = new Float32Array(N), key = '';
  var energy = { W: B, H: B, Sx: new Float32Array(N), Sy: new Float32Array(N), scale: 1 };
  function standing() {
    var id = state.theta.toFixed(3) + '/' + state.phi.toFixed(4);
    if (id === key) return; key = id;
    var th = state.theta * Math.PI / 180, dx = Math.sin(th), dy = Math.cos(th), ecx = -dy, ecy = dx, a = MODE * dx * Math.cos(state.phi);
    for (var q = 0; q < N; q++) {
      var u = TWO_PI * (dx * X[q] + dy * Y[q]) + state.phi; cosU[q] = Math.cos(u); sinU[q] = Math.sin(u);
      // cycle-averaged energy flow of the whole field, S = ½ Re(E × ZH*), with ZH out of the page
      var exr = dip.Exr[q] + a * ecx * cosU[q], eyr = dip.Eyr[q] + a * ecy * cosU[q], hr = dip.Hzr[q], hi = dip.Hzi[q] + a * sinU[q];
      energy.Sx[q] = 0.5 * (eyr * hr + dip.Eyi[q] * hi); energy.Sy[q] = -0.5 * (exr * hr + dip.Exi[q] * hi);
    }
  }
  function squash(v) { return v / Math.sqrt(1 + v * v); }
  function sample(a, x, y) {
    var i = Math.max(0, Math.min(B - 2, Math.floor(x))), jj = Math.max(0, Math.min(B - 2, Math.floor(y))), fx = x - i, fy = y - jj, q = jj * B + i;
    return (a[q] * (1 - fx) + a[q + 1] * fx) * (1 - fy) + (a[q + B] * (1 - fx) + a[q + B + 1] * fx) * fy;
  }

  var CAPTIONS = {
    field: ['Dipole radiation meets the cavity mode', 'colour: Z H out of the page · strokes: the electric vector'],
    balance: ['Electric and magnetic fringes', 'scalar part of ½ F F*: the bead couples to the warm fringes']
  };

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, P = raster.pixels;
    standing();
    var th = state.theta * Math.PI / 180, dx = Math.sin(th), dy = Math.cos(th), ecx = -Math.cos(th), ecy = Math.sin(th);
    var drive = Math.sin(th) * Math.cos(state.phi), coupling = Math.sin(th) * Math.sin(state.phi), a = MODE * drive;
    var phase = TWO_PI * t / PERIOD, cs = Math.cos(phase), sn = Math.sin(phase), q, v;
    if (state.layer === 'field') {
      for (q = 0; q < N; q++) {
        v = squash(dip.Hzr[q] * cs + (dip.Hzi[q] + a * sinU[q]) * sn);
        P[q] = GA.diverging[(255.5 + 255.5 * v) | 0];
      }
    } else {
      for (q = 0; q < N; q++) {
        var exr = dip.Exr[q] + a * ecx * cosU[q], eyr = dip.Eyr[q] + a * ecy * cosU[q], hi = dip.Hzi[q] + a * sinU[q];
        v = 0.5 * (exr * exr + dip.Exi[q] * dip.Exi[q] + eyr * eyr + dip.Eyi[q] * dip.Eyi[q] - dip.Hzr[q] * dip.Hzr[q] - hi * hi);
        P[q] = GA.diverging[(255.5 + 255.5 * squash(2.2 * v)) | 0];
      }
    }
    ctx.clearRect(0, 0, w, h);
    raster.paint(ctx, 0, 0, w, h);
    var s = w / (B - 1);

    if (state.layer === 'field') {
      var n = 15, reach = 0.4 * w / n;
      for (var b = 0; b < n; b++) for (var g = 0; g < n; g++) {
        var gx = (g + 0.5) / n * (B - 1), gy = (b + 0.5) / n * (B - 1);
        var ex = sample(dip.Exr, gx, gy) * cs + sample(dip.Exi, gx, gy) * sn + a * ecx * sample(cosU, gx, gy) * cs;
        var ey = sample(dip.Eyr, gx, gy) * cs + sample(dip.Eyi, gx, gy) * sn + a * ecy * sample(cosU, gx, gy) * cs;
        var amp = Math.sqrt(ex * ex + ey * ey);
        if (amp < 0.04) continue;
        var len = reach * squash(1.3 * amp) / amp;
        ctx.beginPath(); ctx.moveTo(gx * s - ex * len, gy * s + ey * len); ctx.lineTo(gx * s + ex * len, gy * s - ey * len);
        ctx.strokeStyle = GA.css(GA.colours.ink, 0.5 * (0.16 + 0.55 * squash(1.3 * amp))); ctx.lineWidth = 1.2 * px; ctx.lineCap = 'round'; ctx.stroke();
      }
    }

    // where the energy goes: tracers follow the cycle-averaged flow S of the whole field
    if (state.tracers) {
      flow.draw(ctx, w, h, px, dt, energy, { alpha: 0.85, speed: 0.75, spawn: function () {
        var r = flow.rng, rad = (0.05 + 0.5 * r() * r()) * (B - 1), ang = TWO_PI * r();
        return [(B - 1) / 2 + rad * Math.cos(ang), (B - 1) / 2 + rad * Math.sin(ang)];
      } });
    }

    // the cavity axis with its two mirrors, drawn at the edge of the view (they are millimetres away)
    var cx = w / 2, cy = h / 2, R = 0.46 * w;
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.28); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 5 * px]);
    ctx.beginPath(); ctx.moveTo(cx - dx * R, cy + dy * R); ctx.lineTo(cx + dx * R, cy - dy * R); ctx.stroke(); ctx.setLineDash([]);
    [1, -1].forEach(function (sign) {
      var mx = cx + sign * dx * R, my = cy - sign * dy * R, half = 0.085 * w;
      ctx.beginPath(); ctx.moveTo(mx - dy * half, my - dx * half); ctx.quadraticCurveTo(mx + sign * dx * 0.022 * w, my - sign * dy * 0.022 * w, mx + dy * half, my + dx * half);
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2.4 * px; ctx.lineCap = 'round'; ctx.stroke();
    });

    // the bead and its dipole moment (along the tweezer polarisation, y)
    GA.bead(ctx, cx, cy, 5.5 * px, px);
    var swing = 13 * px * Math.cos(phase);
    ctx.beginPath(); ctx.moveTo(cx, cy - swing); ctx.lineTo(cx, cy + swing); ctx.strokeStyle = GA.css(GA.colours.ink, 1); ctx.lineWidth = 2 * px; ctx.stroke();

    // captions and gauges sit top-left: the cavity axis never passes there for 0 ≤ θ ≤ 90°
    GA.axes(ctx, 26 * px, h - 26 * px, px, { right: 'x', up: 'y', third: 'z', sense: 'out' });   // the tweezer travels along z, out of the page
    GA.scrim(ctx, w, 150 * px);
    GA.label(ctx, CAPTIONS[state.layer][0], 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, CAPTIONS[state.layer][1], 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, '\u03b8 = ' + state.theta.toFixed(0) + '\u00b0   \u03a6 = ' + (state.phi / Math.PI).toFixed(2) + '\u03c0', 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
    var gx0 = 12 * px, gw = 0.36 * w;
    function gauge(y, value, text) {
      ctx.fillStyle = GA.css(GA.colours.ink, 0.2); ctx.fillRect(gx0, y, gw, 4 * px);
      ctx.fillStyle = GA.css(GA.colours.ink, 0.95); ctx.fillRect(gx0, y, gw * Math.abs(value), 4 * px);
      GA.label(ctx, text, gx0, y - 5 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.88) });
    }
    gauge(84 * px, drive, 'light scattered into the mode  \u221d sin\u03b8 cos\u03a6');
    gauge(114 * px, coupling, 'coupling to motion along the axis  \u221d sin\u03b8 sin\u03a6');
    var bar = w / (2 * HALF);
    ctx.beginPath(); ctx.moveTo(w - 12 * px - bar, h - 18 * px); ctx.lineTo(w - 12 * px, h - 18 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2 * px; ctx.lineCap = 'butt'; ctx.stroke();
    GA.label(ctx, 'λ = 1064 nm', w - 12 * px - bar / 2, h - 24 * px, px, { align: 'center', size: 10.5 });
  }

  // three charts that follow the sliders: levisim's couplings against Φ and against θ, and the PRR 5 mode rotation
  var charts = { rotation: document.getElementById('scatter-prr5'), phi: document.getElementById('scatter-gphi'), theta: document.getElementById('scatter-gtheta') };
  var AXES = [['x', GA.colours.electric], ['y', GA.colours.magnetic], ['z', GA.colours.ink]], G = D.couplings;
  function table(axis, a, b) {   // bilinear in (θ index a, Φ index b), both fractional
    var T = G.g_kHz[axis], a0 = Math.min(T.length - 2, Math.floor(a)), b0 = Math.min(T[0].length - 2, Math.floor(b)), fa = a - a0, fb = b - b0;
    return (T[a0][b0] * (1 - fb) + T[a0][b0 + 1] * fb) * (1 - fa) + (T[a0 + 1][b0] * (1 - fb) + T[a0 + 1][b0 + 1] * fb) * fa;
  }
  // levisim's couplings at another radius, as a ratio to those of the 60.1 nm sphere: trilinear in (radius, θ, Φ) on the exported grid
  var RS = D.radius;
  function place(list, v) { var n = list.length, k = 0; while (k < n - 2 && v > list[k + 1]) k++; return [k, Math.max(0, Math.min(1, (v - list[k]) / (list[k + 1] - list[k])))]; }
  function sized(axis, radius, theta, phiOverPi) {
    var a = place(RS.radius_nm, radius), b = place(RS.theta_deg, theta), c = place(RS.phi_over_pi, phiOverPi), T = RS.ratio[axis], out = 0;
    for (var i = 0; i < 2; i++) for (var j = 0; j < 2; j++) for (var k = 0; k < 2; k++) out += (i ? a[1] : 1 - a[1]) * (j ? b[1] : 1 - b[1]) * (k ? c[1] : 1 - c[1]) * T[a[0] + i][b[0] + j][c[0] + k];
    return out;
  }
  function drawCharts() {
    var p = Math.min(0.5, Math.max(0, state.phi / Math.PI)), ia = state.theta / 90 * (G.theta_deg.length - 1), ib = p / 0.5 * (G.phi_over_pi.length - 1);
    var gTicks = [[0, '0'], [40, '40'], [80, '80']], big = function (ax, th, ph) { return sized(ax, state.radius, th, ph); }, top = 88;
    AXES.forEach(function (ax) { G.theta_deg.forEach(function (th, q) { G.phi_over_pi.forEach(function (ph, r) { top = Math.max(top, 1.08 * G.g_kHz[ax[0]][q][r] * big(ax[0], th, ph)); }); }); });
    if (top > 88) { top = Math.ceil(top / 40) * 40; gTicks = [[0, '0'], [top / 2, String(top / 2)], [top, String(top)]]; }
    if (charts.phi) GA.chart(charts.phi, { x: [0, 0.5], y: [0, top], yLabel: '|g| / 2\u03c0  (kHz)', yTicks: gTicks, xTicks: [[0, 'antinode, \u03a6 = 0'], [0.25, '\u03c0/4'], [0.5, 'node, \u03c0/2']], mark: p,
      series: AXES.map(function (ax) { return { x: G.phi_over_pi, y: G.phi_over_pi.map(function (v, q) { return table(ax[0], ia, q) * big(ax[0], state.theta, v); }), colour: ax[1] }; }),
      markDots: AXES.map(function (ax) { return [table(ax[0], ia, ib) * big(ax[0], state.theta, p), ax[1]]; }) });
    if (charts.theta) GA.chart(charts.theta, { x: [0, 90], y: [0, top], yLabel: '|g| / 2\u03c0  (kHz)', yTicks: gTicks, xTicks: [[0, '\u03b8 = 0\u00b0'], [45, '45\u00b0'], [90, '90\u00b0']], mark: state.theta,
      series: AXES.map(function (ax) { return { x: G.theta_deg, y: G.theta_deg.map(function (v, q) { return table(ax[0], q, ib) * big(ax[0], v, p); }), colour: ax[1] }; }),
      markDots: AXES.map(function (ax) { return [table(ax[0], ia, ib) * big(ax[0], state.theta, p), ax[1]]; }) });
    if (charts.rotation) {
      var R = D.prr5;
      GA.chart(charts.rotation, { x: [0, 0.5], y: [-8, 8], yLabel: 'rotation of the x mode', yTicks: [[-8, '\u22128\u00b0'], [0, '0\u00b0'], [8, '+8\u00b0']], xTicks: [[0, 'antinode, \u03a6 = 0'], [0.25, '\u03c0/4'], [0.5, 'node, \u03c0/2']], mark: p,
        series: [['-450', GA.colours.electric], ['-150', GA.colours.magnetic]].map(function (sr) {
          var zero = R.rotation_deg[sr[0] + '_zero_over_pi'];
          return { x: R.phi_over_pi, y: R.rotation_deg[sr[0]], colour: sr[1], dots: zero === null ? [] : [[zero, 0]] };
        }).concat([{ x: R.map.phi_over_pi, y: R.map.phi_over_pi.map(function (f) { return rotationAt(f, state.delta); }), colour: GA.colours.ink }]),
        markDots: [[rotationAt(p, state.delta), GA.colours.ink]] });
    }
    if (drawMap) drawMap();
    var zeroOut = document.getElementById('scatter-zero-out'), zero = cancellation(state.delta);
    if (zeroOut) zeroOut.textContent = 'at Δ/2π = ' + state.delta.toFixed(0) + ' kHz the rotation vanishes at Φ = ' + (zero === null ? 'no point' : zero.toFixed(3) + 'π') + '; here it is ' + rotationAt(p, state.delta).toFixed(1) + '°';
    var out = document.getElementById('scatter-g-out');
    if (out) out.textContent = 'g/2\u03c0:  x ' + (table('x', ia, ib) * big('x', state.theta, p)).toFixed(1) + '   y ' + (table('y', ia, ib) * big('y', state.theta, p)).toFixed(1) + '   z ' + (table('z', ia, ib) * big('z', state.theta, p)).toFixed(1) + ' kHz  (' + state.radius.toFixed(0) + ' nm sphere)';
  }

  // PRR 5 over the plane of trap position and detuning (levisim, exported): the rotation of the x mode, bilinear between grid points
  var MAP = D.prr5.map;
  function rotationAt(phiOverPi, delta) {
    var a = Math.max(0, Math.min(MAP.phi_over_pi.length - 1.0001, phiOverPi / 0.5 * (MAP.phi_over_pi.length - 1))), n = MAP.delta_kHz.length;
    var b = Math.max(0, Math.min(n - 1.0001, (delta - MAP.delta_kHz[0]) / (MAP.delta_kHz[n - 1] - MAP.delta_kHz[0]) * (n - 1))), a0 = Math.floor(a), b0 = Math.floor(b), fa = a - a0, fb = b - b0, T = MAP.rotation_deg;
    return (T[b0][a0] * (1 - fa) + T[b0][a0 + 1] * fa) * (1 - fb) + (T[b0 + 1][a0] * (1 - fa) + T[b0 + 1][a0 + 1] * fa) * fb;
  }
  function cancellation(delta) {     // the position, in units of π, at which the rotation changes sign at this detuning
    var prev = rotationAt(0, delta);
    for (var f = 0.002; f <= 0.5; f += 0.002) { var now = rotationAt(f, delta); if (prev * now <= 0) return f - 0.002 + 0.002 * prev / (prev - now); prev = now; }
    return null;
  }
  var mapCanvas = document.getElementById('scatter-map'), drawMap = null;
  var scene = { canvas: canvas, state: state, draw: draw,
    // the charts follow the sliders even while the main canvas is off screen
    always: function () { if (scene.chartDirty) { scene.chartDirty = false; drawCharts(); } } };
  var showTheta = GA.bind('scatter-theta', function (v) { state.theta = v; clearPreset(); sync(); });
  var showRadius = GA.bind('scatter-radius', function (v) { state.radius = v; sync(); });
  var showDelta = GA.bind('scatter-delta', function (v) { state.delta = v; sync(); });
  var showPhi = GA.bind('scatter-phi', function (v) { state.phi = v * Math.PI; clearPreset(); sync(); });
  var clearPreset = GA.presets('scatter-presets', 'scatter-preset-note', function (d) { state.theta = +d.theta; state.phi = +d.phi * Math.PI; sync(); });
  function sync() {
    showTheta(state.theta, state.theta.toFixed(0) + '\u00b0');
    showPhi(state.phi / Math.PI, (state.phi / Math.PI).toFixed(3).replace(/0$/, '') + '\u03c0');
    showDelta(state.delta, state.delta.toFixed(0) + ' kHz'); showRadius(state.radius, state.radius.toFixed(0) + ' nm');
    scene.chartDirty = true; scene.dirty = true;
  }
  // The map offers the four sliders. levisim computed the rotation over position and detuning at θ = 45° for a 60 nm sphere;
  // along the other two the map is drawn unchanged (in levisim the line moves by under 0.01π between 40 and 90 nm, and by
  // up to 0.03π between θ = 20° and 70°).
  if (mapCanvas) drawMap = GA.workingPoint(mapCanvas, { set mapDirty(v) { if (v) scene.chartDirty = true; } }, { nx: 51, ny: 51, key: function () { return 'scatter'; },
    axes: [
      { key: 'phi', bind: 'scatter-phi', min: 0, max: 0.5, label: 'bead position, Φ', ticks: [[0, 'antinode'], [0.25, 'π/4'], [0.5, 'node']] },
      { key: 'delta', bind: 'scatter-delta', min: -600, max: -100, label: 'detuning, Δ/2π (kHz)', ticks: [[-600, '−600'], [-450, '−450'], [-300, '−300'], [-150, '−150']] },
      { key: 'theta', bind: 'scatter-theta', min: 0, max: 90, label: 'cavity axis from the polarisation, θ', ticks: [[0, '0°'], [45, '45°'], [90, '90°']] },
      { key: 'radius', bind: 'scatter-radius', min: 30, max: 120, label: 'radius of the bead (nm)', ticks: [[30, '30'], [60, '60'], [90, '90'], [120, '120']] }
    ],
    classes: [{ colour: 'electric', alpha: 0.55, name: 'x mode turned one way (+)' }, { colour: 'ink', alpha: 0.75, name: 'no rotation: the couplings cancel' }, { colour: 'magnetic', alpha: 0.55, name: 'turned the other way (−)' }],
    verdict: function (o) { var r = rotationAt(o.phi !== undefined ? o.phi : state.phi / Math.PI, o.delta !== undefined ? o.delta : state.delta); return r > 0.25 ? 0 : r < -0.25 ? 2 : 1; } });
  var selectLayer = GA.segmented(document.getElementById('scatter-layer'), function (v) { state.layer = v; scene.dirty = true; });
  if ('ResizeObserver' in window) Object.keys(charts).forEach(function (name) { if (charts[name]) new ResizeObserver(function () { scene.chartDirty = true; scene.dirty = true; }).observe(charts[name]); });
  var tracers = document.getElementById('scatter-tracers');
  scene.reset = function () { if (!state.tracers && tracers) tracers.click(); };
  if (tracers) tracers.addEventListener('click', function () { state.tracers = !state.tracers; tracers.setAttribute('aria-pressed', state.tracers ? 'true' : 'false'); flow.clear(); scene.dirty = true; });
  scene.tour = function (t) {
    var layer = (t >= 13.3) ? 'balance' : 'field';
    if (t < 7.6) { state.theta = 45; state.phi = 0.5 * Math.PI * (t < 3.8 ? GA.ease(t / 3.8) : 1 - GA.ease((t - 3.8) / 3.8)); }
    else if (t < 13.3) { var s = (t - 7.6) / 5.7; state.phi = 0; state.theta = s < 0.5 ? 45 - 45 * GA.ease(s / 0.5) : 90 * GA.ease((s - 0.5) / 0.5); }
    else { var q = (t - 13.3) / 5.7; state.theta = 90 - 45 * GA.ease(q / 0.25); state.phi = 0.5 * Math.PI * (q < 0.5 ? GA.ease((q - 0.1) / 0.4) : 1 - GA.ease((q - 0.5) / 0.4)); }
    if (layer !== state.layer) { state.layer = layer; selectLayer(layer); }
    sync();
  };
  scene.duration = 19.0;    // 10 optical cycles of 1.9 s
  selectLayer(state.layer); sync();
  scene.clocks = function () { return [['One cycle of the light', 1064e-9 / 299792458, PERIOD, 'light']]; };
  scene.clockNote = 'The bead is drawn at rest: its motion is far slower than the light and belongs to the plots.';
  GA.register('scatter', scene);
})();
