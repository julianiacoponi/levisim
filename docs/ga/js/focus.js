// Scene 1: the focus of a tweezer in the plane that holds the optical axis and the polarisation.
// There the Faraday bivector is F = (E_x, E_z) + Z H_y e_zx: a vector in the plane and a multiple
// of the plane itself. The page evaluates the Richards-Wolf integrals I00, I01, I02 of levisim's
// FocussingOptics itself, so that the numerical aperture can be a slider, checks them on load
// against levisim.ga.tweezer_focus (numga) at three apertures, and then forms the same bilinear
// products of F that levisim.ga.algebra does.
(function () {
  'use strict';
  var GA = window.GA, D = window.GA_FOCUS, canvas = document.getElementById('focus-canvas');
  if (!canvas || !D) return;
  var NX = 65, NZ = 97, SCALE = 3, W = (NX - 1) * SCALE + 1, H = (NZ - 1) * SCALE + 1, N = W * H;
  var HX = D.half_x_um, HZ = D.half_z_um, K = 2 * Math.PI * D.n_medium / (D.wavelength_nm / 1000);
  var raster = new GA.Raster(W, H), flow = new GA.Flow(460, 7);
  var state = { NA: D.NA_default, layer: 'field', tracers: true, axis: 0, logP: Math.log(D.trap.power_W) / Math.LN10 };
  // the bead's own motion in the trap this focus makes: levisim.ga.tweezer_focus.trap_frequencies,
  // exported against the aperture, with the thermal spread of a 100 nm silica bead at 300 K
  var TRAP = D.trap, SLOW = 2 * Math.PI * 1.15, SHOWN = 4, mote = new GA.Mote([SLOW, SLOW * 1.19, SLOW * 0.31], 17), side = document.getElementById('focus-side'), AXES = ['x', 'y', 'z'], cool = { method: 'none', G: 0 }, gas = { shown: 40 };
  function trap(NA, logP) {
    if (NA === undefined) NA = state.NA; if (logP === undefined) logP = state.logP;
    var u = (NA - TRAP.NA[0]) / (TRAP.NA[TRAP.NA.length - 1] - TRAP.NA[0]) * (TRAP.NA.length - 1), i = Math.max(0, Math.min(TRAP.NA.length - 2, Math.floor(u))), t = u - i;
    var mix = function (table, k) { return table[i][k] * (1 - t) + table[i + 1][k] * t; };
    var rel = Math.sqrt(Math.pow(10, logP) / TRAP.power_W);     // the frequencies go as the square root of the power, the thermal spread as its inverse
    return { f: [mix(TRAP.f_kHz, 0) * rel, mix(TRAP.f_kHz, 1) * rel, mix(TRAP.f_kHz, 2) * rel], sigma: [mix(TRAP.sigma_nm, 0) / rel, mix(TRAP.sigma_nm, 1) / rel, mix(TRAP.sigma_nm, 2) / rel] };
  }
  // stability of the trap for this bead: the well must be many kT deep, and on the axis the gradient force must beat the
  // push of the scattered light (levisim.ga.tweezer_focus.trap_depth and axial_force_ratio, exported against the aperture)
  function hold(NA, logP) {
    var u = (NA - TRAP.NA[0]) / (TRAP.NA[TRAP.NA.length - 1] - TRAP.NA[0]) * (TRAP.NA.length - 1), i = Math.max(0, Math.min(TRAP.NA.length - 2, Math.floor(u))), t = u - i;
    var depth = (TRAP.depth_K[i] * (1 - t) + TRAP.depth_K[i + 1] * t) * Math.pow(10, logP) / TRAP.power_W / TRAP.temperature_K, ratio = TRAP.axial_ratio[i] * (1 - t) + TRAP.axial_ratio[i + 1] * t;
    return { depth: depth, ratio: ratio, verdict: ratio <= 1 ? 2 : depth < 10 ? 1 : 0 };
  }
  var lostFor = 0;
  var PERIOD = 1.7, BEAD_UM = 0.1, GL = GA.gaussLegendre(64);

  // I0n(ρ, z) on radii rho[] and heights z[]: returns {re, im}[n][iz * nr + ir]
  function integrals(NA, rho, zs) {
    var tmax = Math.asin(NA / D.n_medium), f0 = D.w0_over_f / Math.sin(tmax), nr = rho.length, nz = zs.length, nt = GL.x.length;
    var out = [0, 1, 2].map(function () { return { re: new Float64Array(nr * nz), im: new Float64Array(nr * nz) }; });
    var cosT = new Float64Array(nt), weight = [new Float64Array(nt), new Float64Array(nt), new Float64Array(nt)], J = [[], [], []], t, n, ir, iz;
    for (t = 0; t < nt; t++) {
      var th = 0.5 * tmax * (GL.x[t] + 1), s = Math.sin(th), c = Math.cos(th);
      var common = 0.5 * tmax * GL.w[t] * Math.exp(-(s * s) / (f0 * f0 * Math.sin(tmax) * Math.sin(tmax))) * Math.sqrt(c);
      cosT[t] = c; weight[0][t] = common * s * (1 + c); weight[1][t] = common * s * s; weight[2][t] = common * s * (1 - c);
      for (n = 0; n < 3; n++) { J[n][t] = new Float64Array(nr); for (ir = 0; ir < nr; ir++) J[n][t][ir] = GA.besselJ(n, K * rho[ir] * s); }
    }
    for (iz = 0; iz < nz; iz++) for (t = 0; t < nt; t++) {
      var ph = K * zs[iz] * cosT[t], cr = Math.cos(ph), ci = Math.sin(ph);
      for (n = 0; n < 3; n++) {
        var wr = weight[n][t] * cr, wi = weight[n][t] * ci, Jn = J[n][t], re = out[n].re, im = out[n].im, base = iz * nr;
        for (ir = 0; ir < nr; ir++) { re[base + ir] += Jn[ir] * wr; im[base + ir] += Jn[ir] * wi; }
      }
    }
    return out;
  }

  // the phasors E_x, E_z, Z H_y on the [NZ, NX] grid of the plane y = 0 (row 0 at the bottom), E at the focus = 1
  function phasors(NA) {
    var nr = (NX + 1) / 2, nzh = (NZ + 1) / 2, rho = [], zs = [], i, j;
    for (i = 0; i < nr; i++) rho.push(i / (nr - 1) * HX);
    for (j = 0; j < nzh; j++) zs.push(j / (nzh - 1) * HZ);
    var I = integrals(NA, rho, zs), norm = I[0].re[0], g = {};   // I00(0, 0) is real
    ['Exr', 'Exi', 'Ezr', 'Ezi', 'Hyr', 'Hyi'].forEach(function (name) { g[name] = new Float32Array(NX * NZ); });
    for (j = 0; j < NZ; j++) for (i = 0; i < NX; i++) {
      var ir = Math.abs(i - (nr - 1)), jz = Math.abs(j - (nzh - 1)), sgnz = j >= nzh - 1 ? 1 : -1, sgnx = i >= nr - 1 ? 1 : -1, a = jz * nr + ir, k = j * NX + i;
      var r0 = I[0].re[a] / norm, i0 = sgnz * I[0].im[a] / norm, r1 = I[1].re[a] / norm, i1 = sgnz * I[1].im[a] / norm, r2 = I[2].re[a] / norm, i2 = sgnz * I[2].im[a] / norm;
      g.Exr[k] = r0 + r2; g.Exi[k] = i0 + i2;                 // E_x = I00 + I02 cos 2φ
      g.Ezr[k] = 2 * i1 * sgnx; g.Ezi[k] = -2 * r1 * sgnx;    // E_z = -2i I01 cos φ
      g.Hyr[k] = r0 - r2; g.Hyi[k] = i0 - i2;                 // Z H_y = I00 - I02 cos 2φ
    }
    return g;
  }

  // check the browser's integrals against the values exported by levisim.ga (numga)
  (function () {
    var worst = 0;
    Object.keys(D.check.NA).forEach(function (key) {
      var g = phasors(+key), ref = D.check.NA[key], q = 0;
      for (var b = 0; b < 13; b++) for (var a = 0; a < 9; a++, q++) {
        var k = (b * 8) * NX + a * 8;
        worst = Math.max(worst, Math.abs(g.Exr[k] - ref.Ex_re[q]), Math.abs(g.Exi[k] - ref.Ex_im[q]), Math.abs(g.Ezr[k] - ref.Ez_re[q]), Math.abs(g.Ezi[k] - ref.Ez_im[q]), Math.abs(g.Hyr[k] - ref.Hy_re[q]), Math.abs(g.Hyi[k] - ref.Hy_im[q]));
        worst = Math.max(worst, Math.abs(0.5 * (g.Exr[k] * g.Hyr[k] + g.Exi[k] * g.Hyi[k]) - ref.Sz[q]), Math.abs(2 * (g.Ezr[k] * g.Exi[k] - g.Ezi[k] * g.Exr[k]) - ref.spin[q]));
      }
    });
    canvas.dataset.check = worst < 2e-5 ? 'ok' : 'differs by ' + worst.toExponential(2);
    if (worst >= 2e-5 && window.console) console.warn('levisim.ga check failed', worst);
  })();

  var f = null, key = '';
  function fields() {
    var id = state.NA.toFixed(3) + '/' + GA.themeVersion;
    if (f && key === id) return f; key = id;
    var g = phasors(state.NA), k;
    f = { W: W, H: H };
    Object.keys(g).forEach(function (name) { f[name] = GA.upsample(g[name], NX, NZ, W, H); });
    f.u = new Float32Array(N); f.Sx = new Float32Array(N); f.Sy = new Float32Array(N); f.balance = new Float32Array(N); f.spin = new Float32Array(N);
    var umax = 0, bmax = 0, smax = 0, ezmax = 0;
    for (k = 0; k < N; k++) {
      var E2 = f.Exr[k] * f.Exr[k] + f.Exi[k] * f.Exi[k] + f.Ezr[k] * f.Ezr[k] + f.Ezi[k] * f.Ezi[k], H2 = f.Hyr[k] * f.Hyr[k] + f.Hyi[k] * f.Hyi[k];
      f.u[k] = 0.25 * (E2 + H2);                                   // ¼ Re(F e_t F*), time part
      f.Sy[k] = 0.5 * (f.Exr[k] * f.Hyr[k] + f.Exi[k] * f.Hyi[k]); // ½ Re(E × ZH*) along the beam
      f.Sx[k] = -0.5 * (f.Ezr[k] * f.Hyr[k] + f.Ezi[k] * f.Hyi[k]);
      f.balance[k] = 0.5 * (E2 - H2);                              // ½ Re(F F*), scalar part
      f.spin[k] = 2 * (f.Ezr[k] * f.Exi[k] - f.Ezi[k] * f.Exr[k]); // Im(E* ∧ E) on the zx plane
      umax = Math.max(umax, f.u[k]); bmax = Math.max(bmax, Math.abs(f.balance[k])); smax = Math.max(smax, Math.abs(f.spin[k]));
      ezmax = Math.max(ezmax, Math.sqrt(f.Ezr[k] * f.Ezr[k] + f.Ezi[k] * f.Ezi[k]));
    }
    f.umax = umax; f.scale = umax; f.bmax = bmax; f.smax = smax; f.ezmax = ezmax;

    // focal plane: |E|² from the radial integrals at z = 0, its widths, and the Gouy phase on the axis
    var nr = 161, rho = [], q; for (q = 0; q < nr; q++) rho.push(q / (nr - 1) * HX);
    var R = integrals(state.NA, rho, [0]), n0 = R[0].re[0];
    function along(q, cos2, cosp2) { var a = R[0].re[q] / n0, b = R[2].re[q] / n0, c1 = R[1].re[q] / n0; return (a + b * cos2) * (a + b * cos2) + (1 - cos2 * cos2) * b * b + 4 * c1 * c1 * cosp2; }
    function fwhm(cos2, cosp2) { for (var q = 1; q < nr; q++) { var v0 = along(q - 1, cos2, cosp2), v1 = along(q, cos2, cosp2); if (v1 < 0.5) return 2000 * (rho[q - 1] + (v0 - 0.5) / (v0 - v1) * (rho[1] - rho[0])); } return NaN; }
    f.fwhmX = fwhm(1, 1); f.fwhmY = fwhm(-1, 0);
    var M = 49; f.focal = new GA.Raster(M, M);
    for (var b = 0; b < M; b++) for (var a = 0; a < M; a++) {
      var x = (a / (M - 1) * 2 - 1) * HX, y = (b / (M - 1) * 2 - 1) * HX, r = Math.sqrt(x * x + y * y), phi = Math.atan2(y, x), qi = Math.min(nr - 1, Math.round(r / HX * (nr - 1)));
      var v = r > HX ? 0 : along(qi, Math.cos(2 * phi), Math.cos(phi) * Math.cos(phi));
      f.focal.pixels[b * M + a] = GA.sequential[Math.min(511, (Math.pow(Math.min(1, v), 0.8) * 511) | 0)];
    }
    var mid = (NX - 1) / 2, raw = [], prev = 0;
    for (q = 0; q < NZ; q++) { var z = (q / (NZ - 1) * 2 - 1) * HZ, p = Math.atan2(g.Exi[q * NX + mid], g.Exr[q * NX + mid]) - K * z; raw.push(p); }
    f.gouy = raw.slice(); var centre = (NZ - 1) / 2;
    for (q = centre + 1; q < NZ; q++) { while (f.gouy[q] - f.gouy[q - 1] > Math.PI) f.gouy[q] -= 2 * Math.PI; while (f.gouy[q] - f.gouy[q - 1] < -Math.PI) f.gouy[q] += 2 * Math.PI; }
    for (q = centre - 1; q >= 0; q--) { while (f.gouy[q] - f.gouy[q + 1] > Math.PI) f.gouy[q] -= 2 * Math.PI; while (f.gouy[q] - f.gouy[q + 1] < -Math.PI) f.gouy[q] += 2 * Math.PI; }
    var g0 = f.gouy[centre]; for (q = 0; q < NZ; q++) f.gouy[q] -= g0;
    f.thetaMax = Math.asin(state.NA / D.n_medium) * 180 / Math.PI;
    return f;
  }

  function sample(a, x, y) {
    var i = Math.max(0, Math.min(W - 2, Math.floor(x))), j = Math.max(0, Math.min(H - 2, Math.floor(y))), fx = x - i, fy = y - j, k = j * W + i;
    return (a[k] * (1 - fx) + a[k + 1] * fx) * (1 - fy) + (a[k + W] * (1 - fx) + a[k + W + 1] * fx) * fy;
  }
  function glyphGrid(cb) {
    var nx = 9, nz = 13;
    for (var b = 0; b < nz; b++) for (var a = 0; a < nx; a++) cb((a + 0.5) / nx * (W - 1), (b + 0.5) / nz * (H - 1));
  }

  var CAPTIONS = {
    field: ['The field through one optical cycle', 'colour: E along the polarisation · strokes: the electric vector'],
    flow: ['Energy density and its flow', 'glow: u · tracers follow S, both from ½ F eₜ F*'],
    balance: ['Where the light is not null', 'scalar part of ½ F F*: electric (warm) against magnetic (cool)'],
    spin: ['The electric vector cartwheels', 'bivector E* ∧ E in this plane · dots trace E through the cycle']
  };

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px, fl = fields();
    var phase = 2 * Math.PI * t / PERIOD, cs = Math.cos(phase), sn = Math.sin(phase), k, v;
    var P = raster.pixels, layer = state.layer;
    if (layer === 'field') {
      for (k = 0; k < N; k++) { v = fl.Exr[k] * cs + fl.Exi[k] * sn; v = v < 0 ? -Math.pow(-v, 0.75) : Math.pow(v, 0.75); P[k] = GA.diverging[Math.max(0, Math.min(511, (255.5 + 255.5 * v) | 0))]; }
    } else if (layer === 'flow') {
      for (k = 0; k < N; k++) P[k] = GA.sequential[Math.min(511, (Math.pow(fl.u[k] / fl.umax, 0.55) * 511) | 0)];
    } else if (layer === 'balance') {
      for (k = 0; k < N; k++) { v = fl.balance[k] / fl.bmax; v = v < 0 ? -Math.pow(-v, 0.6) : Math.pow(v, 0.6); P[k] = GA.diverging[Math.max(0, Math.min(511, (255.5 + 255.5 * v) | 0))]; }
    } else {
      for (k = 0; k < N; k++) { v = fl.spin[k] / fl.smax; v = v < 0 ? -Math.pow(-v, 0.7) : Math.pow(v, 0.7); P[k] = GA.diverging[Math.max(0, Math.min(511, (255.5 + 255.5 * v) | 0))]; }
    }
    ctx.clearRect(0, 0, w, h);
    raster.paint(ctx, 0, 0, w, h);
    var sx = w / (W - 1), sy = h / (H - 1);

    // energy flowing through the focus: tracers that follow S, in every view
    if (state.tracers) {
      flow.draw(ctx, w, h, px, dt, fl, { alpha: layer === 'flow' ? 1 : 0.5, spawn: function () { var r = flow.rng; return [r() * (W - 1), H - 1 - r() * r() * (H - 1)]; } });
    }

    if (layer === 'field' || layer === 'spin') {
      // the in-plane electric vector at a grid of points: its ellipse over the cycle, and where it is now
      var reach = 0.42 * w / 9;
      glyphGrid(function (gx, gy) {
        var exr = sample(fl.Exr, gx, gy), exi = sample(fl.Exi, gx, gy), ezr = sample(fl.Ezr, gx, gy), ezi = sample(fl.Ezi, gx, gy);
        var amp = Math.sqrt(exr * exr + exi * exi + ezr * ezr + ezi * ezi), X = gx * sx, Y = gy * sy;
        if (amp < 0.03 || Y < 64 * px || (X < 0.33 * w && Y > h - 0.33 * w - 34 * px)) return;   // keep captions and inset clear
        if (Math.abs(X - w / 2) < 0.06 * w && Math.abs(Y - h / 2) < 0.06 * w) return;            // and the bead
        var len = reach * Math.pow(Math.min(1, amp), 0.45) / amp, ex = exr * cs + exi * sn, ez = ezr * cs + ezi * sn;
        if (layer === 'spin') {
          ctx.beginPath();
          for (var q = 0; q <= 32; q++) {
            var a = q / 32 * 2 * Math.PI, ca = Math.cos(a), sa = Math.sin(a), qx = X + (exr * ca + exi * sa) * len, qy = Y - (ezr * ca + ezi * sa) * len;
            if (q) ctx.lineTo(qx, qy); else ctx.moveTo(qx, qy);
          }
          ctx.strokeStyle = GA.css(GA.colours.ink, 0.5); ctx.lineWidth = 1 * px; ctx.stroke();
          ctx.beginPath(); ctx.arc(X + ex * len, Y - ez * len, 2.1 * px, 0, 2 * Math.PI); ctx.fillStyle = GA.css(GA.colours.ink, 0.95); ctx.fill();
        } else {
          ctx.beginPath(); ctx.moveTo(X - ex * len, Y + ez * len); ctx.lineTo(X + ex * len, Y - ez * len);
          ctx.strokeStyle = GA.css(GA.colours.ink, 0.2 + 0.6 * Math.min(1, amp)); ctx.lineWidth = 1.3 * px; ctx.lineCap = 'round'; ctx.stroke();
        }
      });
    }
    GA.scrim(ctx, w, 86 * px);

    // the bead, to scale: a glass sphere of 100 nm radius
    var tr = trap(), holds = hold(state.NA, state.logP); mote.rates[1] = SLOW * tr.f[1] / tr.f[0]; mote.rates[2] = SLOW * tr.f[2] / tr.f[0]; mote.Q = gas.shown; mote.step(dt, cool.method, cool.G);
    // where the bead is: its thermal motion along x (fast) and along the beam (slow), drawn SHOWN times larger
    var beadR = BEAD_UM / (2 * HX) * w, cx = w / 2 + SHOWN * tr.sigma[0] / 1000 * mote.x[0] / (2 * HX) * w, cy = h / 2 - SHOWN * tr.sigma[2] / 1000 * mote.x[2] / (2 * HX) * w;
    // a trap that does not hold: the bead leaves, along the beam if the light pushes it out, sideways if the well is too shallow, and is put back
    lostFor = holds.verdict ? (lostFor + dt) % 2.6 : 0;
    if (holds.verdict === 2) cy -= 0.42 * h * Math.pow(lostFor / 2.6, 2); else if (holds.verdict === 1) { cx += 0.4 * w * Math.pow(lostFor / 2.6, 1.5); cy -= 0.2 * h * Math.pow(lostFor / 2.6, 2); }
    GA.trail(ctx, 'bead', cx, cy, px, { max: 80 });
    var glass = ctx.createRadialGradient(cx - 0.35 * beadR, cy - 0.4 * beadR, 0.05 * beadR, cx, cy, beadR);
    glass.addColorStop(0, 'rgba(255,255,255,0.95)'); glass.addColorStop(0.35, GA.css(GA.colours.ink, 0.42)); glass.addColorStop(1, GA.css(GA.colours.ink, 0.16));
    ctx.beginPath(); ctx.arc(cx, cy, beadR + 2.2 * px, 0, 2 * Math.PI); ctx.strokeStyle = GA.css(GA.colours.ground, 0.9); ctx.lineWidth = 2.4 * px; ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, beadR, 0, 2 * Math.PI); ctx.fillStyle = glass; ctx.fill();
    ctx.strokeStyle = GA.css(GA.colours.ink, 1); ctx.lineWidth = 1.8 * px; ctx.stroke();
    GA.label(ctx, 'bead, 100 nm radius · motion ×' + SHOWN, Math.max(80 * px, Math.min(w - 80 * px, cx)), cy + beadR + 17 * px, px, { align: 'center', size: 10.5, colour: GA.css(GA.colours.ink, 0.92) });

    // Gouy phase of the on-axis field (its lag behind a plane wave e^{ikz}), against the same z axis;
    // the two faint lines mark -π/2 and +π/2
    var g = fl.gouy, gx0 = w - 34 * px, gw = 11 * px, started = false;
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.22); ctx.lineWidth = 1 * px;
    ctx.beginPath(); ctx.moveTo(gx0 - gw, 0.2 * h); ctx.lineTo(gx0 - gw, 0.86 * h); ctx.moveTo(gx0 + gw, 0.2 * h); ctx.lineTo(gx0 + gw, 0.86 * h); ctx.stroke();
    ctx.beginPath();
    for (k = 0; k < g.length; k++) {
      var zy = h - k / (g.length - 1) * h;
      if (zy < 0.2 * h || zy > 0.86 * h) continue;
      var gxv = gx0 + Math.max(-2, Math.min(2, g[k] / (Math.PI / 2))) * gw;
      if (started) ctx.lineTo(gxv, zy); else { ctx.moveTo(gxv, zy); started = true; }
    }
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.85); ctx.lineWidth = 1.4 * px; ctx.stroke();
    GA.label(ctx, 'Gouy phase', w - 12 * px, 0.2 * h - 19 * px, px, { align: 'right', size: 10.5, colour: GA.css(GA.colours.ink, 0.8) });
    GA.label(ctx, '−π/2   +π/2', gx0, 0.2 * h - 5 * px, px, { align: 'center', size: 9.5, colour: GA.css(GA.colours.ink, 0.6) });

    GA.axes(ctx, 26 * px, h - 26 * px, px, { right: 'x', up: 'z', third: 'y', sense: 'in' });
    if (holds.verdict) GA.banner(ctx, w, h - 58 * px, px, holds.verdict === 2 ? 'UNSTABLE: the light pushes the bead out along the beam' : 'TOO SHALLOW: the well is only ' + holds.depth.toPrecision(2) + ' kT deep');
    // beside the animation: the focal plane with the bead moving in it, and the well along one axis
    if (side) {
      var sc = GA.fit(side), sx = sc.ctx, sw = sc.w, sh = sc.h, m = 10 * px, fp = sh - 2 * m - 16 * px, ax = state.axis;
      sx.clearRect(0, 0, sw, sh); sx.fillStyle = GA.css(GA.colours.ground); sx.fillRect(0, 0, sw, sh);
      sx.save(); sx.beginPath(); sx.rect(m, m, fp, fp); sx.clip(); fl.focal.paint(sx, m, m, fp, fp);
      var gx = m + fp / 2 + SHOWN * tr.sigma[0] / 1000 * mote.x[0] / (2 * HX) * fp, gy = m + fp / 2 - SHOWN * tr.sigma[1] / 1000 * mote.x[1] / (2 * HX) * fp, gr = BEAD_UM / (2 * HX) * fp;
      GA.trail(sx, 'bead', gx, gy, px, { max: 80 });
      var shine = sx.createRadialGradient(gx - 0.35 * gr, gy - 0.4 * gr, 0.05 * gr, gx, gy, gr); shine.addColorStop(0, 'rgba(255, 255, 255, 0.98)'); shine.addColorStop(0.4, 'rgba(200, 212, 232, 0.92)'); shine.addColorStop(1, 'rgba(70, 86, 120, 0.95)');
      sx.beginPath(); sx.arc(gx, gy, gr, 0, 2 * Math.PI); sx.fillStyle = shine; sx.fill(); sx.strokeStyle = GA.css(GA.colours.ground, 0.9); sx.lineWidth = 1.6 * px; sx.stroke();
      sx.restore();
      sx.strokeStyle = GA.css(GA.colours.ink, 0.35); sx.lineWidth = 1 * px; sx.strokeRect(m, m, fp, fp);
      GA.axes(sx, m + 16 * px, m + fp - 16 * px, px, { right: 'x', up: 'y', third: 'z', sense: 'out', length: 18 });
      GA.label(sx, 'focal plane, |E|²: the trap is this, upside down', m, sh - 8 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.75) });
      GA.well(sx, { x: 2 * m + fp, y: m, w: sw - fp - 3 * m, h: fp }, px, { x: mote.x[ax], mod: mote.mod[ax], push: mote.push[ax], method: cool.method, G: cool.G, title: 'the well along ' + AXES[ax] + ', Ω/2π = ' + tr.f[ax].toFixed(0) + ' kHz' });
    }

    // scale bar (500 nm) and captions
    var bar = 0.5 / (2 * HX) * w;
    ctx.beginPath(); ctx.moveTo(w - 46 * px - bar, h - 20 * px); ctx.lineTo(w - 46 * px, h - 20 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.9); ctx.lineWidth = 2 * px; ctx.lineCap = 'butt'; ctx.stroke();
    GA.label(ctx, '500 nm', w - 46 * px - bar / 2, h - 26 * px, px, { align: 'center', size: 10.5 });
    GA.label(ctx, CAPTIONS[layer][0], 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, CAPTIONS[layer][1], 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, 'NA ' + state.NA.toFixed(2) + '  ·  beam travels up, polarised left–right', 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.6) });
  }

  function readout() {
    var fl = fields(), el = document.getElementById('focus-readout');
    if (!el) return;
    el.innerHTML =
      '<div><dt>Lens half-angle</dt><dd>' + fl.thetaMax.toFixed(1) + '°</dd></div>' +
      '<div><dt>Width of |E|² (FWHM)</dt><dd>' + Math.round(fl.fwhmX) + ' × ' + Math.round(fl.fwhmY) + ' nm</dd></div>' +
      '<div><dt>Largest longitudinal field</dt><dd>' + (100 * fl.ezmax).toFixed(0) + '% of E at focus</dd></div>' +
      (function () { var tr = trap(); return '<div><dt>Trap frequencies x, y, z</dt><dd>' + tr.f.map(function (v) { return v.toFixed(0); }).join(', ') + ' kHz</dd></div>' +
        '<div><dt>Thermal spread x, z at 300 K</dt><dd>' + tr.sigma[0].toFixed(0) + ', ' + tr.sigma[2].toFixed(0) + ' nm</dd></div>' +
        '<div><dt>Energy of the motion</dt><dd>' + GA.cooledText(cool.method, cool.G) + '</dd></div>' +
        (function () { var hd = hold(state.NA, state.logP); return '<div><dt>Depth of the well</dt><dd>' + (hd.depth >= 100 ? Math.round(hd.depth) : hd.depth.toPrecision(2)) + ' kT at 300 K</dd></div><div><dt>Gradient ÷ scattering force, on the axis</dt><dd>' + hd.ratio.toFixed(2) + '</dd></div>'; })(); })();
    var hd2 = hold(state.NA, state.logP);
    GA.warn('focus-warning', hd2.verdict === 2 ? 'At this aperture the push of the scattered light on a 100 nm bead exceeds the strongest gradient force on the axis (ratio ' + hd2.ratio.toFixed(2) + '): there is no point of rest along the beam, and the bead is driven out downstream. A higher aperture, a smaller bead or a second, counter-propagating beam is needed. More power does not help: both forces grow with it.' : hd2.verdict === 1 ? 'The well is ' + hd2.depth.toPrecision(2) + ' kT deep. Thermal motion carries a bead out of a well of a few kT; about 10 kT is the least that holds it. Raise the power or the aperture.' : '');
  }

  var scene = { canvas: canvas, state: state, draw: draw };
  var selectLayer = GA.segmented(document.getElementById('focus-layer'), function (v) { state.layer = v; flow.clear(); scene.dirty = true; });
  var tracers = document.getElementById('focus-tracers');
  var showNA = GA.bind('focus-na', function (v) { state.NA = v; clearPreset(); sync(); });
  var showPower = GA.bind('focus-power', function (v) { state.logP = v; sync(); });
  // the working-point chooser and the two conditions against the aperture
  var mapCanvas = document.getElementById('focus-map'), critCanvas = document.getElementById('focus-criterion'), drawMap = null;
  function drawCriterion() {
    if (!critCanvas) return;
    var xs = [], deep = [], axial = [], lo = 0, hi = 0;
    for (var NA = 0.3; NA <= 0.9501; NA += 0.01) { var hd = hold(NA, state.logP); xs.push(NA); deep.push(Math.log(hd.depth / 10) / Math.LN10); axial.push(Math.log(hd.ratio) / Math.LN10); }
    deep.concat(axial).forEach(function (v) { lo = Math.min(lo, v); hi = Math.max(hi, v); }); lo = Math.floor(lo - 0.15); hi = Math.ceil(hi + 0.15);
    var ticks = []; for (var d = lo; d <= hi; d++) ticks.push([d, d === 0 ? 'limit' : '×10' + String(d).replace('-', '⁻').replace(/\d/g, function (c) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]; })]);
    GA.chart(critCanvas, { x: [0.3, 0.95], y: [lo, hi], yLabel: 'margin (above the limit holds)', yTicks: ticks, xTicks: [[0.3, 'NA = 0.3'], [0.5, '0.5'], [0.7, '0.7'], [0.95, '0.95']], mark: state.NA,
      series: [{ x: [0.3, 0.95], y: [0, 0], colour: GA.colours.dim }, { x: xs, y: deep, colour: GA.colours.electric }, { x: xs, y: axial, colour: GA.colours.magnetic }],
      markDots: [[Math.log(hold(state.NA, state.logP).depth / 10) / Math.LN10, GA.colours.electric], [Math.log(hold(state.NA, state.logP).ratio) / Math.LN10, GA.colours.magnetic]] });
  }
  var clearPreset = GA.presets('focus-presets', 'focus-preset-note', function (d) { state.NA = +d.na; sync(); });
  function sync() { showNA(state.NA, state.NA.toFixed(2)); var watts = Math.pow(10, state.logP); showPower(state.logP, watts >= 0.1 ? watts.toFixed(2) + ' W' : (1e3 * watts).toPrecision(2) + ' mW'); scene.mapDirty = true; readout(); if (gas.update) gas.update(); scene.dirty = true; }
  if (tracers) tracers.addEventListener('click', function () { state.tracers = !state.tracers; tracers.setAttribute('aria-pressed', state.tracers ? 'true' : 'false'); flow.clear(); scene.dirty = true; });
  scene.tour = function (t) {
    var layer = t < 3.4 ? 'field' : t < 7.0 ? 'flow' : t < 9.4 ? 'balance' : t < 12.0 ? 'spin' : 'flow';
    if (layer !== state.layer) { state.layer = layer; selectLayer(layer); flow.clear(); }
    var method = t >= 3.4 && t < 7.0 ? 'parametric' : t >= 7.0 && t < 9.4 ? 'cold' : t >= 9.4 && t < 12.0 ? 'cavity' : 'none';   // each way of cooling in turn
    if (method !== cool.method) cool.set(method, 0.75);
    // the last part sweeps the numerical aperture down and back
    var NA = D.NA_default;
    if (t >= 12.0) { var s = (t - 12.0) / 6.7; NA = s < 0.5 ? D.NA_default - (D.NA_default - 0.35) * GA.ease(s / 0.45) : 0.35 + (0.95 - 0.35) * GA.ease((s - 0.5) / 0.3) - (0.95 - D.NA_default) * GA.ease((s - 0.82) / 0.18); }
    if (Math.abs(NA - state.NA) > 1e-4) { state.NA = NA; sync(); }
  };
  scene.duration = 18.7;   // 11 optical cycles, so the film loops
  selectLayer(state.layer); sync();
  gas = GA.pressureControl('focus', scene, { rho: D.gas.bead_density, radius: 1e-7, what: 'this 100 nm silica bead' }, function () { return 1e3 * trap().f[0]; }, 0.7, 40, function () { scene.mapDirty = true; });
  if (side) scene.also = [side];
  // the map offers the four sliders of the panel. Whether the bead is held depends on the aperture and the power; whether
  // it then rings or creeps depends on the gas and on the feedback as well.
  function ringing(NA, logP, logGas, gainS) { return 1e3 * trap(NA, logP).f[0] / (GA.gasRate(Math.pow(10, logGas), D.gas.bead_density, 1e-7) * (1 + GA.gain(gainS))); }
  if (mapCanvas) drawMap = GA.workingPoint(mapCanvas, scene, { nx: 90, ny: 60, key: function () { return 'focus'; },
    axes: [
      { key: 'NA', bind: 'focus-na', min: 0.3, max: 0.95, label: 'numerical aperture', ticks: [[0.3, '0.3'], [0.5, '0.5'], [0.7, '0.7'], [0.95, '0.95']] },
      { key: 'logP', bind: 'focus-power', min: -3, max: 0, label: 'laser power', ticks: [[-3, '1 mW'], [-2, '10 mW'], [-1, '0.1 W'], [0, '1 W']] },
      { key: 'gain', slider: 'focus-gain', get: function () { return cool.method === 'none' ? 0 : cool.s; }, set: function (v) { cool.set(cool.method === 'none' ? 'cold' : cool.method, v); }, min: 0, max: 1, label: 'feedback gain', ticks: [[0, 'off'], [0.5, '×9'], [1, '×99']] },
      { key: 'gas', bind: 'focus-pressure', min: -9, max: 1, label: 'gas pressure (mbar)', ticks: [[-9, '10⁻⁹'], [-6, '10⁻⁶'], [-3, '10⁻³'], [0, '1']] }
    ],
    classes: [{ colour: 'electric', alpha: 0.6, name: 'held, and it rings' }, { colour: 'electric', alpha: 0.22, name: 'held, but overdamped' }, { colour: 'dim', alpha: 0.5, name: 'well under 10 kT: it leaks out' }, { colour: 'magnetic', alpha: 0.55, name: 'pushed out along the beam' }],
    verdict: function (o) {
      var NA = o.NA !== undefined ? o.NA : state.NA, logP = o.logP !== undefined ? o.logP : state.logP, v = hold(NA, logP).verdict;
      if (v) return v + 1;
      return ringing(NA, logP, o.gas !== undefined ? o.gas : gas.logP, o.gain !== undefined ? o.gain : (cool.method === 'none' ? -1 : cool.s)) >= 0.5 ? 0 : 1;
    } });
  scene.mapDirty = true;
  scene.always = function () { if (scene.mapDirty) { scene.mapDirty = false; if (drawMap) drawMap(); drawCriterion(); } };
  scene.onTheme = function () { scene.mapDirty = true; };
  var axisRoot = document.getElementById('focus-axis'), selectAxis = axisRoot ? GA.segmented(axisRoot, function (v) { state.axis = +v; scene.dirty = true; }) : null; if (selectAxis) selectAxis('0');
  cool = GA.coolingControls('focus', scene, ['none', 'parametric', 'cold', 'cavity'], function () { readout(); scene.mapDirty = true; });
  scene.reset = function () { if (!state.tracers && tracers) tracers.click(); };
  // the light and the bead run on separate clocks: an optical cycle is 10⁸ times shorter than an oscillation of the bead
  scene.clocks = function () { return [['One cycle of the light', D.wavelength_nm * 1e-9 / 299792458, PERIOD, 'light'], ['One oscillation of the bead along x', 1e-3 / trap().f[0], 2 * Math.PI / SLOW, 'bead']]; };
  scene.clockNote = 'The two are slowed by different amounts, so the picture does not show how many cycles of light pass in one swing of the bead.';
  GA.register('focus', scene);
})();
