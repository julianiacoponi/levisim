// Scene 8: four traps, one grammar. Each tile draws a trap's energy along one line with the same
// rules, and a particle moving in it; the strip below places levisim's frequencies for each on one
// logarithmic axis. The profiles are the closed forms of the other scenes.
(function () {
  'use strict';
  var GA = window.GA, M = window.GA_MORE, canvas = document.getElementById('traps-canvas');
  if (!canvas || !M) return;
  var D = M.four, state = { energy: 0.35, strength: 0, gas: -6 }, rng = GA.random(3), TWO_PI = 2 * Math.PI;
  // the dark focus at θ = π and equal weights: its light in the focal plane, averaged over the volume of the sphere, every 5 nm from the axis
  var darkLight = [], ball = M.dark.sphere;
  for (var s = 0; s <= 300; s++) darkLight.push(ball.w.reduce(function (sum, share, q) {
    var x = 0.005 * s + ball.x[q], zeta = ball.z[q] / M.dark.zR_um, spread = 1 / (1 + zeta * zeta), l = 1 - 2 * (x * x + ball.y[q] * ball.y[q]) * spread / (M.dark.w0_um * M.dark.w0_um);
    return sum + share * spread * Math.exp(l - 1) * 0.5 * (1 + l * l - 2 * l * (1 - zeta * zeta) * spread);
  }, 0));
  var darkPeak = Math.max.apply(null, darkLight);
  function darkProfile(x) { var at = Math.min(299.9, Math.abs(x) / 0.005), k = Math.floor(at); return darkLight[k] + (at - k) * (darkLight[k + 1] - darkLight[k]) - darkLight[0]; }
  var TILES = [
    { tint: 'electric', dot: 'electric', bead: 'glass', axis: 'x →', rule: function (k) { return [1, '1 μm']; }, name: 'Optical tweezer', note: 'bright focus, drawn to its light', f: D.tweezer_kHz.map(function (v) { return v * 1e3; }), span: 1.6, unit: 'μm',
      U: function (x) { return 1 - Math.exp(-2 * x * x / (0.93 * 0.93)); }, freq: 1.0, cools: { parametric: 'by the laser power, at 2Ω', cold: 'by an electric force on its charge', cavity: 'by light scattered into a cavity' } },
    { tint: 'electric', dot: 'ink', bead: 'glass', axis: 'x →', rule: function (k) { return [0.5, '0.5 r₀ = 0.5 mm']; }, name: 'Paul trap', note: 'rf saddle, held on average', f: D.paul_kHz.map(function (v) { return v * 1e3; }), span: 1.0, unit: 'r₀',
      U: function (x, t) { return 0.42 * x * x + 0.5 * x * x * Math.cos(TWO_PI * t / 0.55) + 0.06; }, freq: 0.5, micromotion: true, cools: { cold: 'by a voltage on the electrodes', cavity: 'by a cavity around the trap' }, why: 'not usual for this trap' },
    { tint: 'electric', dot: 'dim', bead: 'graphite', axis: 'y ↑', raise: true, hangs: true, rule: function (k) { return [1, 'sag = ' + (M.magnetic.materials.graphite.sag_um_at_380 / k).toPrecision(3) + ' μm']; }, name: 'Diamagnetic trap', note: 'field zero, hanging under gravity', f: D.magnetic_Hz, span: 3.2, unit: 'sag',
      U: function (y) { return 0.5 * ((y + 1) * (y + 1) / 4.84); }, freq: 0.7, rest: -1, cools: { cold: 'by a feedback force' }, why: 'not usual for this trap' },
    { tint: 'magnetic', dot: 'magnetic', bead: 'glass', axis: 'x →', rule: function (k) { return [1, '1 μm']; }, name: 'Dark focus', note: 'bottle beam, pushed from its light', f: [D.dark_report.fc_x_Hz, D.dark_report.fc_z_Hz], span: 1.4, unit: 'μm',
      U: function (x) { return darkProfile(x) / (darkPeak - darkLight[0]); }, freq: 0.45, overdamped: true, cools: {}, why: 'in oil: the liquid is the bath' }
  ];
  function scaleFreq(tile, f0, K) { return f0 * (tile.overdamped ? K : Math.sqrt(K)); }      // a corner frequency k/(2πγ) goes as the stiffness, an oscillation frequency as its square root
  var phases = TILES.map(function () { return rng() * TWO_PI; }), walk = [0, 0, 0, 0], shrink = [1, 1, 1, 1], share = [1, 1, 1, 1], cool = { method: 'none', G: 0, s: 0.5 };

  function draw(t, dt) {
    if (drawMap) drawMap();
    var c = GA.fit(canvas), ctx = c.ctx, w = c.w, h = c.h, px = c.px;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = GA.css(GA.colours.ground); ctx.fillRect(0, 0, w, h);
    var top = 64 * px, stripH = 0.2 * w, gridH = h - top - stripH - 10 * px, tw = w / 2, th = gridH / 2;
    GA.label(ctx, 'Four ways to hold a particle', 12 * px, 22 * px, px, { weight: 600, size: 13 });
    GA.label(ctx, 'each curve: energy along one line through the trap, same rules in every tile', 12 * px, 39 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.72) });
    GA.label(ctx, cool.method === 'none' ? 'no cooling: every particle keeps the energy set above' : GA.COOLING[cool.method].name + ': ' + GA.COOLING[cool.method].does, 12 * px, 55 * px, px, { size: 10.5, colour: GA.css(cool.method === 'none' ? GA.colours.dim : GA.colours.electric) });
    var K = Math.pow(10, state.strength), RATE = 0.02 * Math.pow(10, 0.22 * (state.gas + 9));      // RATE: how fast, on screen, the gas changes a particle's energy (0.02 to 3 per second)
    TILES.forEach(function (tile, index) {
      var x0 = (index % 2) * tw + 12 * px, y0 = top + Math.floor(index / 2) * th + 8 * px, ww = tw - 24 * px, hh = th - 20 * px, base = y0 + hh - 44 * px, height = hh - 88 * px;
      var X = function (x) { return x0 + ww / 2 + x / tile.span * ww / 2; }, Y = function (u) { return base - u * height; };
      ctx.strokeStyle = GA.css(GA.colours.ink, 0.16); ctx.lineWidth = 1 * px; ctx.strokeRect(x0 - 6 * px, y0, ww + 12 * px, hh);
      GA.label(ctx, tile.name, x0, y0 + 18 * px, px, { weight: 600, size: 12 });

      // what the chosen cooling does to this well, if it is used with this trap: stiffen and loosen it (parametric),
      // tilt it against the velocity (cold damping), or let it lag behind the particle (cavity)
      var how = cool.method !== 'none' && tile.cools[cool.method], depth = how ? 0.25 + 0.5 * cool.s : 0, ph0 = phases[index], xn = Math.cos(ph0), vn = -Math.sin(ph0), c0 = tile.rest || 0, floor = tile.U(c0, t);
      var target = how ? Math.sqrt(GA.cooled(cool.method, cool.G)) : 1; shrink[index] += (target - shrink[index]) * Math.min(1, dt * (target < shrink[index] ? 1.6 : 0.4));
      var plain = tile.U, bare = tile.hangs || K === 1 ? plain : function (x, tt) { return floor + K * (plain(x, tt) - floor); }, live = !how ? bare : cool.method === 'parametric' ? function (x, tt) { return floor + (1 + depth * 2 * xn * vn) * (bare(x, tt) - floor); } :
        cool.method === 'cold' ? function (x, tt) { return bare(x, tt) + 0.3 * depth * vn * (x - c0) / tile.span; } : function (x, tt) { return bare(x + 0.3 * depth * vn * tile.span, tt); };
      // second line of the tile: what the trap is, or how this cooling reaches it; the energy it leaves at the top right
      GA.label(ctx, cool.method === 'none' ? tile.note : how || tile.why, x0, y0 + 33 * px, px, { size: 10, colour: GA.css(how ? GA.colours.electric : GA.colours.ink, how ? 1 : 0.7) });
      if (how) GA.label(ctx, GA.cooledText(cool.method, cool.G), x0 + ww, y0 + 18 * px, px, { align: 'right', size: 10, colour: GA.css(GA.colours.electric) });
      ctx.save(); ctx.beginPath(); ctx.rect(x0 - 5 * px, y0 + 40 * px, ww + 10 * px, base - y0 - 40 * px + 1 * px); ctx.clip();   // the curves leave through the top of the plot; they are never flattened to fit
      var q, n = Math.max(160, Math.round(ww / px)); ctx.lineJoin = 'round';   // one sample per pixel: sharp walls stay smooth
      if (how) { ctx.beginPath(); for (q = 0; q <= n; q++) { var xg = (q / n * 2 - 1) * tile.span; if (q) ctx.lineTo(X(xg), Y(bare(xg, t))); else ctx.moveTo(X(xg), Y(bare(xg, t))); } ctx.strokeStyle = GA.css(GA.colours.ink, 0.3); ctx.lineWidth = 1 * px; ctx.setLineDash([2 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]); }
      ctx.beginPath(); ctx.moveTo(X(-tile.span), base);
      for (q = 0; q <= n; q++) { var x = (q / n * 2 - 1) * tile.span; ctx.lineTo(X(x), Y(live(x, t))); }
      ctx.lineTo(X(tile.span), base); ctx.closePath(); ctx.fillStyle = GA.css(GA.colours[tile.tint], 0.2); ctx.fill();
      ctx.beginPath(); for (q = 0; q <= n; q++) { var xx = (q / n * 2 - 1) * tile.span; if (q) ctx.lineTo(X(xx), Y(live(xx, t))); else ctx.moveTo(X(xx), Y(live(xx, t))); }
      ctx.strokeStyle = GA.css(GA.colours[tile.tint]); ctx.lineWidth = 1.8 * px; ctx.stroke();
      if (tile.micromotion) {   // the time-averaged (pseudo)potential
        ctx.beginPath(); for (q = 0; q <= n; q++) { var xp = (q / n * 2 - 1) * tile.span; if (q) ctx.lineTo(X(xp), Y(K * 0.42 * xp * xp + 0.06)); else ctx.moveTo(X(xp), Y(K * 0.42 * xp * xp + 0.06)); }
        ctx.strokeStyle = GA.css(GA.colours.ink, 0.5); ctx.lineWidth = 1 * px; ctx.setLineDash([3 * px, 3 * px]); ctx.stroke(); ctx.setLineDash([]);
      }
      // the particle
      // the gas exchanges energy with the particle at RATE, so its energy wanders about the mean (a thermal oscillator's energy is exponentially distributed)
      share[index] += RATE * (1 - share[index]) * dt + Math.sqrt(2 * RATE * Math.max(0.02, share[index]) * dt) * rng.normal(); share[index] = Math.max(0.03, Math.min(2.6, share[index]));
      var tight = tile.hangs ? Math.sqrt(K) : 1 / Math.sqrt(K), amp = 0.55 * tile.span * Math.sqrt(state.energy * share[index]) * shrink[index] * tight, centre = tile.rest || 0, pos;
      if (tile.overdamped) { walk[index] += dt * (-1.2 * K * walk[index] / Math.max(0.05, state.energy)) + Math.sqrt(dt) * 0.55 * rng.normal(); walk[index] = Math.max(-0.8, Math.min(0.8, walk[index])); pos = walk[index] * 0.55 * tile.span * Math.sqrt(0.3 + state.energy); }
      else { phases[index] += dt * TWO_PI * tile.freq * Math.sqrt(K); pos = centre + amp * Math.cos(phases[index]) * (tile.micromotion ? 1 + 0.22 * Math.cos(TWO_PI * t / 0.55) : 1); }
      pos = Math.max(-0.96 * tile.span, Math.min(0.96 * tile.span, pos));
      GA.trail(ctx, 'tile' + index, X(pos), Y(live(pos, t)) - 5.5 * px, px, { max: 34 });
      GA.bead(ctx, X(pos), Y(live(pos, t)) - 5.5 * px, 5 * px, px, tile.bead);
      ctx.restore();
      GA.label(ctx, tile.axis, x0 + ww, base + 12 * px, px, { align: 'right', size: 9.5, colour: GA.css(GA.colours.dim) });
      // a length scale for this tile
      var rule = tile.rule(K), rl = rule[0] / tile.span * ww / 2;
      ctx.beginPath(); ctx.moveTo(x0, base + 8 * px); ctx.lineTo(x0 + rl, base + 8 * px); ctx.strokeStyle = GA.css(GA.colours.ink, 0.8); ctx.lineWidth = 1.6 * px; ctx.stroke();
      GA.label(ctx, rule[1], x0 + rl + 5 * px, base + 12 * px, px, { size: 9.5, colour: GA.css(GA.colours.dim) });
      var f = tile.f.map(function (v) { return scaleFreq(tile, v, K); }), text = f.map(function (v) { return v >= 1000 ? (v / 1000).toPrecision(3) : v.toPrecision(3); }).join(', ') + (f[0] >= 1000 ? ' kHz' : ' Hz');
      GA.label(ctx, (tile.overdamped ? 'corner frequency ' : 'Ω/2π = ') + text, x0, y0 + hh - 9 * px, px, { size: 10.5, colour: GA.css(GA.colours.ink, 0.85) });
    });
    // one logarithmic axis for all of levisim's frequencies
    var left = 20 * px, right = w - 20 * px, y = h - stripH * 0.42, lo = 0.5, hi = 5.7, X2 = function (f) { return left + (Math.log(f) / Math.LN10 - lo) / (hi - lo) * (right - left); };
    ctx.strokeStyle = GA.css(GA.colours.ink, 0.35); ctx.lineWidth = 1 * px; ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    [[10, '10 Hz'], [1e3, '1 kHz'], [1e5, '100 kHz']].forEach(function (tick) { ctx.beginPath(); ctx.moveTo(X2(tick[0]), y - 4 * px); ctx.lineTo(X2(tick[0]), y + 4 * px); ctx.stroke(); GA.label(ctx, tick[1], X2(tick[0]), y + 18 * px, px, { align: 'center', size: 10, colour: GA.css(GA.colours.dim) }); });
    TILES.forEach(function (tile, index) {
      tile.f.forEach(function (f0) { var f = scaleFreq(tile, f0, K); ctx.beginPath(); ctx.arc(X2(f), y - (tile.raise ? 5 * px : 0), 4.2 * px, 0, TWO_PI); ctx.fillStyle = GA.css(GA.colours[tile.dot]); ctx.fill(); });   // raised: its frequencies fall on those of another trap
      var mid = Math.exp(tile.f.reduce(function (a, v) { return a + Math.log(scaleFreq(tile, v, K)); }, 0) / tile.f.length);
      GA.label(ctx, tile.name.replace(' trap', '').replace('Optical ', ''), X2(mid), y - 12 * px - (tile.raise ? 13 * px : 0), px, { align: 'center', size: 10, colour: GA.css(GA.colours.ink, 0.85) });
    });
    GA.label(ctx, 'where each trap’s frequencies fall, Ω/2π on a logarithmic axis', left, h - stripH + 2 * px, px, { size: 10, colour: GA.css(GA.colours.ink, 0.7) });
  }
  var scene = { canvas: canvas, state: state, draw: draw };
  var showEnergy = GA.bind('traps-energy', function (v) { state.energy = v; sync(); });
  // the map: how far up its well does each particle swing? Its energy, as the cooling leaves it, against the strength of the traps.
  var mapCanvas = document.getElementById('traps-map'), drawMap = mapCanvas && GA.workingPoint(mapCanvas, { mapDirty: true }, { nx: 80, ny: 60, key: function () { return cool.method; },
    axes: GA.sliderAxes('four-traps', {
      'traps-energy': { key: 'energy', label: 'energy of the particle', ticks: [[0.02, '2%'], [0.5, '50%'], [1, '100%']] },
      'traps-strength': { key: 'strength', label: 'strength of every trap', ticks: [[-0.6, '×0.25'], [0, '×1'], [0.6, '×4']] },
      'traps-pressure': { key: 'gas', label: 'gas pressure (mbar)', ticks: [[-9, '10⁻⁹'], [-6, '10⁻⁶'], [-3, '10⁻³'], [0, '1']] },
      'traps-gain': { key: 'gain', get: function () { return cool.method === 'none' ? 0 : cool.s; }, set: function (v) { cool.set(cool.method === 'none' ? 'cold' : cool.method, v); }, label: 'feedback gain', ticks: [[0, 'off'], [0.5, '×9'], [1, '×99']] } }),
    classes: [{ colour: 'electric', alpha: 0.6, name: 'stays near the floor of its well' }, { colour: 'dim', alpha: 0.45, name: 'swings over much of the well' }, { colour: 'magnetic', alpha: 0.55, name: 'reaches the rim' }],
    verdict: function (o) {
      var method = cool.method === 'none' && o.gain !== undefined ? 'cold' : cool.method, G = o.gain !== undefined ? GA.gain(o.gain) : cool.G;
      var reach = Math.sqrt((o.energy !== undefined ? o.energy : state.energy) * GA.cooled(method, G) / Math.pow(10, o.strength !== undefined ? o.strength : state.strength));
      return reach < 0.45 ? 0 : reach < 0.9 ? 1 : 2;
    } });
  var showStrength = GA.bind('traps-strength', function (v) { state.strength = v; sync(); });
  var showGas = GA.bind('traps-pressure', function (v) { state.gas = v; sync(); });
  function sync() { showEnergy(state.energy, (100 * state.energy).toFixed(0) + '%'); showStrength(state.strength, '× ' + (+Math.pow(10, state.strength).toPrecision(2))); showGas(state.gas, GA.pressureText(Math.pow(10, state.gas))); scene.dirty = true; }
  scene.tour = function (t) {
    state.energy = 0.6; sync();
    var method = t < 3 ? 'none' : t < 6 ? 'parametric' : t < 9 ? 'cold' : 'cavity';
    if (method !== cool.method) cool.set(method, 0.7);
  };
  scene.duration = 12;
  cool = GA.coolingControls('traps', scene, ['none', 'parametric', 'cold', 'cavity']);
  sync();
  scene.clockBrief = 'each tile slowed by its own factor';
  scene.clockNote = 'Each of the four tiles is slowed by its own factor so that all four move at a watchable pace: their true frequencies, from hertz to hundreds of kilohertz, are on the axis beneath.';
  GA.register('traps', scene);
})();
