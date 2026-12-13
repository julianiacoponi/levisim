// Scene 8: four traps, one grammar. Each tile draws a trap's energy along one line with the same
// rules, and a particle moving in it; the strip below places levisim's frequencies for each on one
// logarithmic axis. The profiles are the closed forms of the other scenes.
(function () {
  'use strict';
  var GA = window.GA, M = window.GA_MORE, canvas = document.getElementById('traps-canvas');
  if (!canvas || !M) return;
  var D = M.four, state = { energy: 0.35 }, rng = GA.random(3), TWO_PI = 2 * Math.PI;
  var w0 = M.dark.w0_um;
  function darkProfile(x) { var xi2 = x * x / (w0 * w0), l = 1 - 2 * xi2; return Math.exp(-2 * xi2) * 0.5 * (1 + l * l - 2 * l); }   // θ = π, equal weights
  var darkPeak = 0; for (var s = 0; s < 3; s += 0.01) darkPeak = Math.max(darkPeak, darkProfile(s));
  var TILES = [
    { name: 'Optical tweezer', note: 'bright focus, drawn to its light', f: D.tweezer_kHz.map(function (v) { return v * 1e3; }), span: 1.6, unit: 'μm',
      U: function (x) { return 1 - Math.exp(-2 * x * x / (0.93 * 0.93)); }, freq: 1.0 },
    { name: 'Dark focus', note: 'bottle beam, pushed from its light', f: [D.dark_report.fc_x_Hz, D.dark_report.fc_z_Hz], span: 1.4, unit: 'μm',
      U: function (x) { return darkProfile(x) / darkPeak; }, freq: 0.45, overdamped: true },
    { name: 'Paul trap', note: 'rf saddle, held on average', f: D.paul_kHz.map(function (v) { return v * 1e3; }), span: 1.0, unit: 'r₀',
      U: function (x, t) { return 0.42 * x * x + 0.5 * x * x * Math.cos(TWO_PI * t / 0.55) + 0.06; }, freq: 0.5, micromotion: true },
    { name: 'Diamagnetic trap', note: 'field zero, hanging under gravity', f: D.magnetic_Hz, span: 3.2, unit: 'sag',
      U: function (y) { return 0.5 * ((y + 1) * (y + 1) / 4.84); }, freq: 0.7, rest: -1 }
  ];
  var phases = TILES.map(function () { return rng() * TWO_PI; }), walk = [0, 0, 0, 0];

  function draw(t, dt) {
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);
    var top = 64 * px, stripH = 0.2 * w, gridH = h - top - stripH - 10 * px, tw = w / 2, th = gridH / 2;
    GA.label(ctx, 'Four ways to hold a particle', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'each curve: energy along one line through the trap, same rules in every tile', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    TILES.forEach(function (tile, index) {
      var x0 = (index % 2) * tw + 12 * px, y0 = top + Math.floor(index / 2) * th + 8 * px, ww = tw - 24 * px, hh = th - 20 * px, base = y0 + hh - 30 * px, height = hh - 74 * px;
      var X = function (x) { return x0 + ww / 2 + x / tile.span * ww / 2; }, Y = function (u) { return base - Math.min(1.08, u) * height; };
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.16); ctx.lineWidth = 1 * px; ctx.strokeRect(x0 - 6 * px, y0, ww + 12 * px, hh);
      GA.label(ctx, tile.name, x0, y0 + 18 * px, px, { weight: 600, size: 12 });
      GA.label(ctx, tile.note, x0, y0 + 33 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
      // the energy curve, filled beneath
      var q, n = 80;
      ctx.beginPath(); ctx.moveTo(X(-tile.span), base);
      for (q = 0; q <= n; q++) { var x = (q / n * 2 - 1) * tile.span; ctx.lineTo(X(x), Y(tile.U(x, t))); }
      ctx.lineTo(X(tile.span), base); ctx.closePath(); ctx.fillStyle = GA.css(index === 1 ? GA.colours.magnetic : GA.colours.electric, 0.2); ctx.fill();
      ctx.beginPath(); for (q = 0; q <= n; q++) { var xx = (q / n * 2 - 1) * tile.span; if (q) ctx.lineTo(X(xx), Y(tile.U(xx, t))); else ctx.moveTo(X(xx), Y(tile.U(xx, t))); }
      ctx.strokeStyle = GA.css(index === 1 ? GA.colours.magnetic : GA.colours.electric); ctx.lineWidth = 1.8 * px; ctx.stroke();
      if (tile.micromotion) {   // the time-averaged (pseudo)potential
        ctx.beginPath(); for (q = 0; q <= n; q++) { var xp = (q / n * 2 - 1) * tile.span; if (q) ctx.lineTo(X(xp), Y(0.42 * xp * xp + 0.06)); else ctx.moveTo(X(xp), Y(0.42 * xp * xp + 0.06)); }
        ctx.strokeStyle = GA.css(GA.colours.ink, 0.5); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]);
      }
      // the particle
      var amp = 0.55 * tile.span * Math.sqrt(state.energy), centre = tile.rest || 0, pos;
      if (tile.overdamped) { walk[index] += dt * (-2.5 * Math.pow(walk[index], 3) / Math.max(0.05, state.energy)) + Math.sqrt(dt) * 0.55 * rng.normal(); walk[index] = Math.max(-0.8, Math.min(0.8, walk[index])); pos = walk[index] * 0.55 * tile.span * Math.sqrt(0.3 + state.energy); }
      else { phases[index] += dt * TWO_PI * tile.freq; pos = centre + amp * Math.cos(phases[index]) * (tile.micromotion ? 1 + 0.22 * Math.cos(TWO_PI * t / 0.55) : 1); }
      pos = Math.max(-0.96 * tile.span, Math.min(0.96 * tile.span, pos));
      ctx.beginPath(); ctx.arc(X(pos), Y(tile.U(pos, t)) - 5.5 * px, 5 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours.ink); ctx.fill();
      var f = tile.f, text = f.map(function (v) { return v >= 1000 ? (v / 1000).toPrecision(3) : v.toPrecision(3); }).join(', ') + (f[0] >= 1000 ? ' kHz' : ' Hz');
      GA.label(ctx, (tile.overdamped ? 'corner frequency ' : 'Ω/2π = ') + text, x0, y0 + hh - 9 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.85) });
    });
    // one logarithmic axis for all of levisim's frequencies
    var left = 20 * px, right = w - 20 * px, y = h - stripH * 0.42, lo = 0.5, hi = 5.7, X2 = function (f) { return left + (Math.log(f) / Math.LN10 - lo) / (hi - lo) * (right - left); };
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.35); ctx.lineWidth = 1 * px; ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    [[10, '10 Hz'], [1e3, '1 kHz'], [1e5, '100 kHz']].forEach(function (tick) { ctx.beginPath(); ctx.moveTo(X2(tick[0]), y - 4 * px); ctx.lineTo(X2(tick[0]), y + 4 * px); ctx.stroke(); GA.label(ctx, tick[1], X2(tick[0]), y + 18 * px, px, { align: 'center', size: 10, colour: GA.css(GA.colours.dim) }); });
    TILES.forEach(function (tile, index) {
      tile.f.forEach(function (f) { ctx.beginPath(); ctx.arc(X2(f), y, 4.2 * px, 0, TWO_PI); ctx.fillStyle = GA.css(index === 1 ? GA.colours.magnetic : index === 3 ? GA.colours.dim : index === 2 ? GA.colours.ink : GA.colours.electric); ctx.fill(); });
      var mid = Math.exp(tile.f.reduce(function (a, v) { return a + Math.log(v); }, 0) / tile.f.length);
      GA.label(ctx, tile.name.replace(' trap', '').replace('Optical ', ''), X2(mid), y - 12 * px - (index === 3 ? 13 * px : 0), px, { align: 'center', size: 10, colour: GA.css(GA.colours.ink, 0.85) });
    });
    GA.label(ctx, 'where each trap’s frequencies fall, Ω/2π on a logarithmic axis', left, h - stripH + 2 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
  }
  var scene = { canvas: canvas, state: state, draw: draw };
  var showEnergy = GA.bind('traps-energy', function (v) { state.energy = v; sync(); });
  function sync() { showEnergy(state.energy, (100 * state.energy).toFixed(0) + '%'); scene.dirty = true; }
  scene.tour = function (t) { state.energy = 0.45 + 0.4 * Math.sin(TWO_PI * t / 12); sync(); };
  scene.duration = 12;
  sync();
  GA.register('traps', scene);
})();
