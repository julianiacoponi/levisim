/**
 * Live In-Game RF Spectrum Analyzer Monitor (Three.js benchtop instrument rig +
 * 1024x640 CanvasTexture + synced 2D pop-out overlay) supporting:
 *   - 3 themes: 'rf' (Keysight/R&S default), 'xmgrace' (levisim publication), 'glass' (Quantum OLED)
 *   - Monitor Power On/Off toggle (physically powers down the 3D screen & LED)
 *   - One to four log/linear plots per screen, bare-Ω dotted reference lines, simulated FFT dots,
 *     detection floor lines and shaded half-planes (drift-eigenvalue stability maps).
 *   - Axes ranged from the data (plot_axes.js), so that no curve is cut off by the frame.
 *   - A tab strip along the top of the screen; the tabs are managed by plot_workspace.js and can
 *     be clicked on the 3D screen itself.
 */
import * as THREE from 'three';
import { LEVIBOT_CARDS, drawBotBadge, drawBotLabel } from './levibots_brand.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { addJack } from './cables.js';
import { MAX_PANELS_PER_SCREEN, formatTick, linearTicks, resolvePanelAxes } from './plot_axes.js';
import { enableRichText } from './rich_text.js';

/** Logical size of the screen drawing; pop-out canvases are scaled to it. */
export const SCREEN_W = 1024;
export const SCREEN_H = 640;
export { MAX_PANELS_PER_SCREEN };

export const MONITOR_THEMES = {
  rf: {
    name: 'RF Analyzer',
    bg: '#091017',
    headerBg: '#101a26',
    grid: 'rgba(56, 189, 248, 0.16)',
    axis: 'rgba(148, 163, 184, 0.65)',
    text: '#94a3b8',
    label: '#e2e8f0',
    ref: 'rgba(250, 204, 21, 0.55)',
    refText: '#fde68a',
    series: ['#38bdf8', '#fb923c', '#34d399', '#c084fc', '#f43f5e'],
    fill: 'rgba(56, 189, 248, 0.16)',
    floor: 'rgba(148, 163, 184, 0.55)',
    font: 'ui-monospace, SFMono-Regular, Menlo, monospace',
    chassisColor: 0x161c26,
    chassisColorLight: 0xe9edf2,
    emissiveIntensity: 0.90,
    emissiveIntensityLight: 0.62,
    light: false,
  },
  xmgrace: {
    name: 'levisim xmgrace',
    bg: '#ffffff',
    headerBg: '#edf2f7',
    grid: 'rgba(15, 23, 42, 0.10)',
    axis: '#0f172a',
    text: '#334155',
    label: '#0f172a',
    ref: 'rgba(71, 85, 105, 0.72)',
    refText: '#1e293b',
    series: ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e'],
    fill: 'rgba(31, 119, 180, 0.06)',
    floor: 'rgba(100, 116, 139, 0.75)',
    font: 'Arial, Helvetica, sans-serif',
    chassisColor: 0x262f3d,
    chassisColorLight: 0xf1f3f6,
    emissiveIntensity: 0.62,
    emissiveIntensityLight: 0.34,
    light: true,
  },
  glass: {
    name: 'Quantum OLED',
    bg: '#06080f',
    headerBg: '#0c101d',
    grid: 'rgba(148, 163, 184, 0.12)',
    axis: 'rgba(203, 213, 225, 0.42)',
    text: '#94a3b8',
    label: '#f8fafc',
    ref: 'rgba(248, 250, 252, 0.35)',
    refText: '#e2e8f0',
    series: ['#22d3ee', '#f472b6', '#a78bfa', '#34d399', '#fbbf24'],
    fill: 'rgba(34, 211, 238, 0.20)',
    floor: 'rgba(148, 163, 184, 0.45)',
    font: 'system-ui, -apple-system, BlinkMacSystemFont, sans-serif',
    chassisColor: 0x0e1118,
    chassisColorLight: 0xdfe3e9,
    emissiveIntensity: 0.95,
    emissiveIntensityLight: 0.66,
    light: false,
  },
};

const LIGHT_STATUS_COLORS = {
  '#10b981': '#047857',
  '#fbbf24': '#b45309',
  '#fb923c': '#c2410c',
  '#c084fc': '#7e22ce',
  '#ef4444': '#b91c1c',
  '#34d399': '#047857',
};

export class SpectrumMonitor {
  constructor(mats, {
    position = new THREE.Vector3(3.1, 2.38, -2.85),
    rotationY = -0.28,
    width = 4.65,
    height = 3.0,
    theme = 'rf',
    inputs = 1,
    firstInput = 0,
  } = {}) {
    this.width = 1024;
    this.height = 640;
    this.themeKey = theme;
    this.powerOn = true;
    this.lastPayload = null;
    this.roomMode = 'dark';
    /** Clickable regions of the tab strip on the 3D screen, in SCREEN_W × SCREEN_H pixels. */
    this.tabRegions = [];
    this.onTabClick = null;
    this.onScreenClick = null;   // set by the plot workspace: opens the plots in a window

    // Rolling 2D Spectrogram (Time x Frequency density heatmap)
    this.spectrogramEnabled = false;
    this.spectrogramHistory = [];
    this.maxSpectrogramSlices = 84;
    this.spectrogramBins = 160;
    this.spectrogramResetKey = '';
    this.spectrogramRange = { xMin: 0, xMax: 1, yMin: 0, yMax: 1, logY: true, xLabel: 'ω / 2π (kHz)', title: '' };

    // Offscreen 2D canvas feeding the 3D monitor CanvasTexture
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    this.ctx = enableRichText(this.canvas.getContext('2d'));

    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 16;

    // Build photorealistic Keysight/R&S-inspired benchtop instrument rig
    this.group = new THREE.Group();
    this.group.position.copy(position);
    this.group.rotation.y = rotationY;

    this.chassisMat = new THREE.MeshStandardMaterial({
      color: MONITOR_THEMES[theme].chassisColor,
      metalness: 0.58,
      roughness: 0.36,
    });
    const body = new THREE.Mesh(new RoundedBoxGeometry(width, height, 0.36, 4, 0.05), this.chassisMat);
    body.castShadow = true;
    body.receiveShadow = true;
    this.group.add(body);

    // levisim stickers on the back panel, like a laptop lid's: seen only from behind (the decal
    // faces backwards and is culled from the front, where the chassis hides it anyway)
    this.backStickers = createBackStickers(width, height, 0.18);
    this.group.add(this.backStickers);

    // Subtle recessed metallic inner bezel frame around screen
    const screenW = width - 0.56;
    const screenH = height - 0.34;
    const bezelFrame = new THREE.Mesh(
      new RoundedBoxGeometry(screenW + 0.08, screenH + 0.08, 0.06, 2, 0.02),
      mats.anodizedRing
    );
    bezelFrame.position.set(-0.14, 0.02, 0.17);
    this.group.add(bezelFrame);

    // Anti-glare monitor screen plane
    this.screenMat = new THREE.MeshStandardMaterial({
      map: this.texture,
      emissiveMap: this.texture,
      emissive: new THREE.Color(0xffffff),
      emissiveIntensity: MONITOR_THEMES[theme].emissiveIntensity,
      roughness: 0.72,
      metalness: 0.04,
    });
    this.screenMesh = new THREE.Mesh(new THREE.PlaneGeometry(screenW, screenH), this.screenMat);
    this.screenMesh.position.set(-0.14, 0.02, 0.204);
    this.group.add(this.screenMesh);

    // Right bezel tactile soft-key buttons + rotary encoder knob (authentic RF analyzer look!)
    for (let i = 0; i < 6; i++) {
      const btn = new THREE.Mesh(new RoundedBoxGeometry(0.18, 0.14, 0.06, 2, 0.015), mats.anodizedRing);
      btn.position.set(width / 2 - 0.19, height / 2 - 0.44 - i * 0.32, 0.19);
      this.group.add(btn);
    }
    const encKnob = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.12, 0.12, 24), mats.stainless);
    encKnob.rotation.x = Math.PI / 2;
    encKnob.position.set(width / 2 - 0.19, -height / 2 + 0.62, 0.22);
    this.group.add(encKnob);

    // Front power LED + RF BNC input jack
    this.powerLedMat = new THREE.MeshBasicMaterial({ color: 0x22c55e });
    const powerLed = new THREE.Mesh(new THREE.SphereGeometry(0.036, 12, 12), this.powerLedMat);
    powerLed.position.set(width / 2 - 0.19, -height / 2 + 0.24, 0.20);
    this.group.add(powerLed);

    // the BNC inputs along the bottom edge, from the right (from slot `firstInput` on): ports
    // monitor:in1, monitor:in2 ... at the jacks' tips, for the cables from the detectors
    this.inputs = [];
    for (let i = 0; i < inputs; i++) {
      this.inputs.push(addJack(this.group, mats.stainless, `monitor:in${i + 1}`,
        [width / 2 - 0.62 - (firstInput + i) * 0.34, -height / 2 + 0.12, 0.13], [0, 0, 1], { length: 0.14, radius: 0.055, segments: 16 }));
    }

    // Heavy machined stand resting on optical breadboard
    const standH = Math.max(0.3, position.y - height / 2);
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.24, standH + 0.4, 24), mats.anodized);
    neck.position.set(0, -height / 2 - standH / 2 + 0.15, -0.14);
    neck.castShadow = true;
    this.group.add(neck);

    const foot = new THREE.Mesh(new RoundedBoxGeometry(2.0, 0.12, 1.2, 3, 0.03), mats.anodizedRing);
    foot.position.set(0, -position.y + 0.06, 0.02);
    foot.castShadow = true;
    foot.receiveShadow = true;
    this.group.add(foot);
  }

  _applyChassis() {
    const th = MONITOR_THEMES[this.themeKey];
    const light = this.roomMode === 'light';
    this.chassisMat.color.setHex(light ? th.chassisColorLight : th.chassisColor);
    this.chassisMat.metalness = light ? 0.30 : 0.58;
    this.chassisMat.roughness = light ? 0.46 : 0.36;
    // a lit room needs far less glow from the screen before it reads as washed out
    const glow = light ? th.emissiveIntensityLight : th.emissiveIntensity;
    this.screenMat.emissiveIntensity = this.powerOn ? glow : (light ? 0.02 : 0.08);
  }

  setTheme(themeKey) {
    if (!MONITOR_THEMES[themeKey]) return;
    this.themeKey = themeKey;
    this._applyChassis();
    if (this.lastPayload) this.render(this.lastPayload, { skipSpectrogramPush: true });
  }

  /** 'light' gives the instrument a pale chassis and a dimmer screen for the cleanroom scene. */
  setRoomMode(mode) {
    this.roomMode = mode === 'light' ? 'light' : 'dark';
    this._applyChassis();
  }

  setPower(on) {
    this.powerOn = Boolean(on);
    this.powerLedMat.color.setHex(this.powerOn ? 0x22c55e : 0xf59e0b);
    this._applyChassis();
    if (this.lastPayload) {
      this.render(this.lastPayload, { skipSpectrogramPush: true });
    } else {
      this._drawStandby(this.ctx, this.width, this.height);
      this.texture.needsUpdate = true;
    }
  }

  setSpectrogram(on) {
    this.spectrogramEnabled = Boolean(on);
    if (this.spectrogramEnabled && this.lastPayload && this.spectrogramHistory.length === 0) {
      this._captureSpectrogramSlice(this.lastPayload);
    }
    if (this.lastPayload) this.render(this.lastPayload, { skipSpectrogramPush: true });
  }

  resetSpectrogram() {
    this.spectrogramHistory = [];
    if (this.lastPayload) this.render(this.lastPayload, { skipSpectrogramPush: true });
  }

  _captureSpectrogramSlice(payload) {
    const panels = ((payload && payload.panels) || []).filter(p => p && p.kind !== 'spectrogram');
    if (panels.length === 0) return;
    const panel = panels[0];
    const s0 = (panel.series || []).find(s => s && !s.hidden && s.ys && s.ys.length >= 2);
    const xs = (s0 && s0.xs) || panel.xs;
    if (!xs || xs.length < 2 || !s0) return;

    const ys = s0.ys;
    const sxs = s0.xs || xs;
    const xLo = xs[0];
    const xHi = xs[xs.length - 1];
    if (!Number.isFinite(xLo) || !Number.isFinite(xHi) || !(xHi > xLo)) return;

    const xLabel = panel.xLabel || 'ω / 2π (kHz)';
    const resetKey = payload.spectrogramResetKey !== undefined
      ? String(payload.spectrogramResetKey)
      : `${panel.title || ''}|${panel.logY ? 1 : 0}`;
    const prev = this.spectrogramRange;
    const xSpan = Math.max(1e-12, Math.abs(xHi - xLo));
    const rangeChanged = this.spectrogramHistory.length > 0 && (
      Math.abs(xLo - prev.xMin) > 1e-6 * xSpan
      || Math.abs(xHi - prev.xMax) > 1e-6 * xSpan
      || xLabel !== prev.xLabel
      || Boolean(panel.logY) !== Boolean(prev.logY)
    );
    if (resetKey !== this.spectrogramResetKey || rangeChanged) {
      this.spectrogramHistory = [];
      this.spectrogramResetKey = resetKey;
    }

    const bins = this.spectrogramBins;
    const row = new Float32Array(bins);
    const axes = resolvePanelAxes(panel);
    const yMin = axes.yMin;
    const yMax = axes.yMax;
    // each column shows the largest value that falls inside it, so a line narrower than a column
    // is kept, and a grid that is denser around the resonances does not distort the frequency axis
    const best = new Float64Array(bins).fill(NaN);
    for (let i = 0; i < ys.length; i++) {
      const xi = sxs[i];
      const yi = ys[i];
      if (!Number.isFinite(xi) || !Number.isFinite(yi)) continue;
      const b = Math.min(bins - 1, Math.max(0, Math.floor(((xi - xLo) / (xHi - xLo)) * bins)));
      if (Number.isNaN(best[b]) || yi > best[b]) best[b] = yi;
    }
    let last = NaN;
    for (let b = 0; b < bins; b++) {
      if (Number.isNaN(best[b])) best[b] = last; else last = best[b];
    }
    for (let b = bins - 1, next = NaN; b >= 0; b--) {
      if (Number.isNaN(best[b])) best[b] = next; else next = best[b];
    }
    // Store unnormalized values (in log10 or linear space) so _drawSpectrogramPanel normalizes
    // globally across all buffered slices rather than rescaling each row independently.
    for (let b = 0; b < bins; b++) {
      const raw = best[b];
      if (!Number.isFinite(raw)) {
        row[b] = NaN;
      } else if (panel.logY) {
        row[b] = raw > 0 ? Math.log10(raw) : NaN;
      } else {
        row[b] = raw;
      }
    }

    this.spectrogramRange = {
      xMin: xLo,
      xMax: xHi,
      yMin,
      yMax,
      logY: Boolean(panel.logY),
      xLabel,
      title: s0.label || 'Primary Spectrum',
    };
    this.spectrogramHistory.push(row);
    if (this.spectrogramHistory.length > this.maxSpectrogramSlices) {
      this.spectrogramHistory.shift();
    }
  }

  _drawStandby(ctx, W, H) {
    ctx.fillStyle = '#070a0f';
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 24, W - 48, H - 48);
    ctx.fillStyle = 'rgba(148,163,184,0.45)';
    ctx.font = '600 24px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('MONITOR STANDBY — POWER OFF', W / 2, H / 2 - 8);
    ctx.font = '16px ui-monospace, Menlo, monospace';
    ctx.fillStyle = 'rgba(148,163,184,0.32)';
    ctx.fillText('Toggle "Monitor" in the top bar to resume; pop-out windows keep running', W / 2, H / 2 + 26);
  }

  /**
   * Renders a structured payload onto the 3D in-game monitor CanvasTexture.
   *
   * Payload shape:
   * {
   *   title: string,
   *   statusText: string,
   *   statusColor: '#10b981' | '#ef4444' | '#38bdf8',
   *   footer: string,
   *   tabs?: [{ id, name, active, poppedOut }],      // tab strip (drawn on the 3D screen only)
   *   panels: [                                       // one to MAX_PANELS_PER_SCREEN plots
   *     {
   *       title, xLabel, yLabel, logY, zeroLine, symmetricY,
   *       yMin?, yMax?, xMin?, xMax?,                 // a minimum window; the data always widen it
   *       xs: number[],
   *       refs: [{ x, label }],
   *       floorValue?: number,
   *       shadeX?: { from, to?, color?, label? },     // shaded band of x (e.g. the unstable half-plane)
   *       hoverUnit?: string,
   *       series: [{ ys, xs?, label, colorIndex, color?, dashed?, fill?, dots?, lineWidth?, hidden? }],
   *     },
   *     { kind: 'spectrogram' },                      // rolling heat map of the first plot
   *   ],
   * }
   */
  render(payload, opts = {}) {
    this.lastPayload = payload;
    if (payload.spectrogramResetKey !== undefined && String(payload.spectrogramResetKey) !== this.spectrogramResetKey) {
      this.spectrogramHistory = [];
      this.spectrogramResetKey = String(payload.spectrogramResetKey);
    }
    const wantsSpectrogram = this.spectrogramEnabled
      || (payload.panels || []).some(p => p && p.kind === 'spectrogram');
    if (wantsSpectrogram && !opts.skipSpectrogramPush) {
      this._captureSpectrogramSlice(payload);
    }
    if (!this.powerOn) {
      this._drawStandby(this.ctx, this.width, this.height);
    } else {
      this._drawScreen(this.ctx, this.width, this.height, payload, null, true);
    }
    this.texture.needsUpdate = true;
  }

  /**
   * Draws a payload on any 2D canvas (a pop-out window). The drawing keeps the proportions of the
   * 3D screen at small sizes and gains room, rather than larger type, as the window grows.
   * `hover` is the pointer position in CSS pixels relative to the canvas, or null.
   */
  drawTo(canvas, payload, hover = null, { textScale = 1, cssWidth = null, cssHeight = null } = {}) {
    if (!canvas || !payload) return;
    const ctx = enableRichText(canvas.getContext('2d'));
    const cssW = cssWidth || canvas.clientWidth || canvas.width;
    const cssH = cssHeight || canvas.clientHeight || canvas.height;
    const nPanels = ((payload.panels || []).filter(Boolean)).slice(0, MAX_PANELS_PER_SCREEN).length;
    const rows = nPanels >= 2 ? 2 : 1;
    const cols = nPanels >= 3 ? 2 : 1;
    const baseW = Math.max(820, cssW * 1.35);
    const aspect = canvas.width > 0 ? canvas.height / canvas.width : 0.625;
    const baseH = baseW * aspect;
    // Cap effective textScale so every cell keeps at least 150 logical px tall and 240 wide.
    const minLogicalH = 90 + rows * 150;
    const minLogicalW = cols * 240;
    const maxScale = Math.max(0.5, Math.min(baseH / minLogicalH, baseW / minLogicalW));
    const effScale = Math.max(0.5, Math.min(textScale, maxScale));
    // the plots are laid out on a logical canvas this wide; a larger text scale lays them out on a
    // narrower one, so that the text (and the lines) come out larger in the same window
    const logicalW = baseW / effScale;
    const scale = canvas.width / logicalW;
    const logicalH = canvas.height / scale;
    ctx.save();
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    const h = hover ? { x: hover.x * (logicalW / cssW), y: hover.y * (logicalH / cssH) } : null;
    this._drawScreen(ctx, logicalW, logicalH, payload, h, false);
    ctx.restore();
  }

  /**
   * Handles a click on the 3D instrument. A click on a tab of the screen's tab strip switches to
   * that tab (through `onTabClick`); any other click on the instrument opens the plots in a window
   * (through `onScreenClick`). Returns true when it did either; otherwise false, and the caller
   * does its usual thing (fly the camera to the monitor).
   */
  handleClick(hit) {
    if (hit && hit.object === this.screenMesh && hit.uv && this.powerOn && this.onTabClick) {
      const id = this.tabAtUV(hit.uv.x, hit.uv.y);
      if (id !== null) {
        this.onTabClick(id);
        return true;
      }
    }
    if (this.onScreenClick) {
      this.onScreenClick();
      return true;
    }
    return false;
  }

  /** Tab under a point of the 3D screen given as texture coordinates (u, v), or null. */
  tabAtUV(u, v) {
    const px = u * this.width;
    const py = (1 - v) * this.height;
    for (const r of this.tabRegions) {
      if (px >= r.x0 && px <= r.x1 && py >= r.y0 && py <= r.y1) return r.id;
    }
    return null;
  }

  _layoutCells(n, r) {
    if (n <= 1) return [r];
    if (n === 2) {
      const h = r.h / 2;
      return [{ x: r.x, y: r.y, w: r.w, h }, { x: r.x, y: r.y + h, w: r.w, h }];
    }
    const hw = r.w / 2;
    const hh = r.h / 2;
    if (n === 3) {
      return [
        { x: r.x, y: r.y, w: hw, h: hh },
        { x: r.x + hw, y: r.y, w: hw, h: hh },
        { x: r.x, y: r.y + hh, w: r.w, h: hh },
      ];
    }
    return [
      { x: r.x, y: r.y, w: hw, h: hh },
      { x: r.x + hw, y: r.y, w: hw, h: hh },
      { x: r.x, y: r.y + hh, w: hw, h: hh },
      { x: r.x + hw, y: r.y + hh, w: hw, h: hh },
    ];
  }

  _drawScreen(ctx, W, H, payload, hover, onScreen) {
    const th = MONITOR_THEMES[this.themeKey];
    const isLight = th.light;
    const metaFont = isLight ? th.font : 'ui-monospace, Menlo, monospace';

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = th.bg;
    ctx.fillRect(0, 0, W, H);

    // Header strip
    const headerH = 52;
    ctx.fillStyle = th.headerBg;
    ctx.fillRect(0, 0, W, headerH);

    // Status pill (right)
    let statusW = 0;
    if (payload.statusText) {
      const col = payload.statusColor || '#10b981';
      const displayCol = isLight ? (LIGHT_STATUS_COLORS[String(col).toLowerCase()] || col) : col;
      ctx.font = `700 17px ${metaFont}`;
      const tw = ctx.measureText(payload.statusText).width;
      statusW = tw + 58;
      ctx.fillStyle = displayCol;
      ctx.beginPath();
      ctx.arc(W - tw - 40, 27, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = displayCol;
      ctx.textAlign = 'right';
      ctx.fillText(payload.statusText, W - 22, 33);
    }
    ctx.fillStyle = th.label;
    ctx.font = `700 20px ${th.font}`;
    ctx.textAlign = 'left';
    ctx.fillText(this._fitText(ctx, payload.title || 'LEVISIM SPECTRUM ANALYZER', W - statusW - 40), 24, 33);

    // Tab strip (3D screen only: a pop-out window is one tab and carries its name in its own bar)
    let top = headerH;
    const tabs = onScreen ? (payload.tabs || []) : [];
    if (onScreen) this.tabRegions = [];
    if (tabs.length > 0) {
      const stripH = 32;
      ctx.fillStyle = th.headerBg;
      ctx.fillRect(0, top, W, stripH);
      ctx.strokeStyle = th.axis;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, top + stripH - 0.5);
      ctx.lineTo(W, top + stripH - 0.5);
      ctx.stroke();
      ctx.font = `600 15px ${th.font}`;
      const maxTabW = Math.max(70, (W - 32) / tabs.length - 6);
      let tx = 16;
      for (const tab of tabs) {
        const label = this._fitText(ctx, (tab.poppedOut ? '↗ ' : '') + (tab.name || 'Tab'), maxTabW - 26);
        const tw = Math.min(maxTabW, ctx.measureText(label).width + 26);
        if (tab.active) {
          ctx.fillStyle = th.bg;
          ctx.fillRect(tx, top + 3, tw, stripH - 3);
          ctx.fillStyle = th.series[0];
          ctx.fillRect(tx, top + 3, tw, 3);
          ctx.strokeStyle = th.axis;
          ctx.strokeRect(tx + 0.5, top + 3.5, tw - 1, stripH - 3);
          // the active tab opens onto the plots: erase its bottom edge
          ctx.fillStyle = th.bg;
          ctx.fillRect(tx + 1, top + stripH - 2, tw - 2, 3);
        }
        ctx.fillStyle = tab.active ? th.label : th.text;
        ctx.textAlign = 'left';
        ctx.fillText(label, tx + 13, top + 23);
        this.tabRegions.push({ id: tab.id, x0: tx, x1: tx + tw, y0: top, y1: top + stripH });
        tx += tw + 6;
      }
      top += stripH;
    }

    // Plots
    const footerH = 36;
    const panels = (payload.panels || []).filter(Boolean).slice(0, MAX_PANELS_PER_SCREEN);
    const area = { x: 0, y: top + 2, w: W, h: H - footerH - top - 2 };
    if (panels.length === 0) {
      ctx.fillStyle = th.text;
      ctx.font = `600 18px ${th.font}`;
      ctx.textAlign = 'center';
      ctx.fillText('No plots on this tab: open “Plots” in the top bar to choose some', W / 2, area.y + area.h / 2);
    } else {
      const cells = this._layoutCells(panels.length, area);
      const firstPlot = panels.find(p => p.kind !== 'spectrogram');
      panels.forEach((panel, i) => {
        if (panel.kind === 'spectrogram') this._drawSpectrogramPanel(ctx, th, cells[i], firstPlot);
        else this._drawPanel(ctx, th, cells[i], panel, hover);
      });
    }

    // Footer telemetry strip
    ctx.fillStyle = th.headerBg;
    ctx.fillRect(0, H - footerH, W, footerH);
    ctx.fillStyle = th.text;
    ctx.font = `16px ${metaFont}`;
    ctx.textAlign = 'left';
    ctx.fillText(this._fitText(ctx, payload.footer || '', W - 48), 24, H - 12);
  }

  /** Shortens a string with an ellipsis until it fits `maxWidth` in the current font. */
  _fitText(ctx, text, maxWidth) {
    let s = String(text);
    if (maxWidth <= 0) return '';
    if (ctx.measureText(s).width <= maxWidth) return s;
    while (s.length > 1 && ctx.measureText(s + '…').width > maxWidth) s = s.slice(0, -1);
    return ctx.measureText(s + '…').width <= maxWidth ? s + '…' : '';
  }

  /** Draws `base` followed by a raised exponent (10⁻¹², ×10³), honouring ctx.textAlign. */
  _drawPower(ctx, base, exponent, x, y, sizePx, fontFamily, weight = '') {
    const align = ctx.textAlign;
    const expText = String(exponent).replace('-', '−');
    ctx.font = `${weight} ${sizePx}px ${fontFamily}`.trim();
    const wBase = ctx.measureText(base).width;
    ctx.font = `${weight} ${Math.round(sizePx * 0.72)}px ${fontFamily}`.trim();
    const wExp = ctx.measureText(expText).width;
    let left = x;
    if (align === 'right') left = x - wBase - wExp;
    else if (align === 'center') left = x - (wBase + wExp) / 2;
    ctx.textAlign = 'left';
    ctx.fillText(expText, left + wBase + 1, y - sizePx * 0.38);
    ctx.font = `${weight} ${sizePx}px ${fontFamily}`.trim();
    ctx.fillText(base, left, y);
    ctx.textAlign = align;
    return wBase + wExp + 1;
  }

  _colormapRGB(t) {
    // Inferno-inspired perceptual heatmap ramp (deep navy -> violet -> amber -> bright yellow)
    if (!Number.isFinite(t)) return [8, 12, 36];
    const x = Math.max(0, Math.min(1, t));
    const stops = [
      [0.00, 8, 12, 36],
      [0.25, 68, 22, 118],
      [0.52, 184, 54, 88],
      [0.78, 245, 146, 28],
      [1.00, 252, 250, 178],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [t0, r0, g0, b0] = stops[i];
      const [t1, r1, g1, b1] = stops[i + 1];
      if (x <= t1) {
        const u = (x - t0) / Math.max(1e-6, t1 - t0);
        return [
          Math.round(r0 + u * (r1 - r0)),
          Math.round(g0 + u * (g1 - g0)),
          Math.round(b0 + u * (b1 - b0)),
        ];
      }
    }
    return [252, 250, 178];
  }

  _plotRect(cell) {
    const m = { l: 92, r: 26, t: 30, b: 48 };
    return { x0: cell.x + m.l, y0: cell.y + m.t, w: cell.w - m.l - m.r, h: cell.h - m.t - m.b };
  }

  _drawSpectrogramPanel(ctx, th, cell, sourcePanel) {
    const isLight = th.light;
    const { x0, y0, w, h } = this._plotRect(cell);
    if (w < 60 || h < 30) return;
    const cbW = 14;
    const cbLabelW = 48;
    const plotW = Math.max(40, w - cbW - 12 - cbLabelW);
    const hist = this.spectrogramHistory;
    const r = this.spectrogramRange;

    // Global intensity range across all buffered slices
    let gMin = Infinity;
    let gMax = -Infinity;
    for (let s = 0; s < hist.length; s++) {
      const row = hist[s];
      for (let b = 0; b < row.length; b++) {
        const v = row[b];
        if (Number.isFinite(v)) {
          if (v < gMin) gMin = v;
          if (v > gMax) gMax = v;
        }
      }
    }
    if (!Number.isFinite(gMin) || !Number.isFinite(gMax)) {
      gMin = Number.isFinite(r.yMin) ? r.yMin : 0;
      gMax = Number.isFinite(r.yMax) ? r.yMax : 1;
    }
    if (!(gMax > gMin)) gMax = gMin + 1;
    const gSpan = gMax - gMin;

    // Background
    ctx.fillStyle = isLight ? '#0f172a' : '#050812';
    ctx.fillRect(x0, y0, plotW, h);

    if (hist.length > 0) {
      const slices = this.maxSpectrogramSlices;
      const bins = this.spectrogramBins;
      const cellW = plotW / bins;
      const cellH = h / slices;
      for (let s = 0; s < hist.length; s++) {
        const row = hist[s];
        // Newest slice at top (y0), older slices scroll downward
        const sy = y0 + (hist.length - 1 - s) * cellH;
        for (let b = 0; b < bins; b++) {
          const v = row[b];
          const t = Number.isFinite(v) ? (v - gMin) / gSpan : NaN;
          const [rr, gg, bb] = this._colormapRGB(t);
          ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
          ctx.fillRect(x0 + b * cellW, sy, Math.ceil(cellW) + 0.5, Math.ceil(cellH) + 0.5);
        }
      }
    }

    ctx.strokeStyle = th.axis;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(x0, y0, plotW, h);

    // Title
    ctx.fillStyle = th.label;
    ctx.font = `700 16px ${th.font}`;
    ctx.textAlign = 'left';
    const name = sourcePanel ? (r.title || 'first plot') : 'add a plot to this tab';
    ctx.fillText(this._fitText(ctx, `LIVE SPECTROGRAM · ${name} (${hist.length}/${this.maxSpectrogramSlices} frames)`, w), x0, y0 - 9);

    // X-axis ticks
    ctx.fillStyle = th.text;
    ctx.font = `14px ${th.font}`;
    ctx.textAlign = 'center';
    if (Number.isFinite(r.xMin) && Number.isFinite(r.xMax) && r.xMax > r.xMin) {
      const xt = linearTicks(r.xMin, r.xMax, { target: plotW > 420 ? 6 : 3 });
      for (const val of xt.ticks) {
        ctx.fillText(formatTick(val, xt.step), x0 + ((val - r.xMin) / (r.xMax - r.xMin)) * plotW, y0 + h + 18);
      }
    }
    ctx.fillStyle = th.label;
    ctx.font = `600 15px ${th.font}`;
    ctx.fillText(r.xLabel || 'ω / 2π (kHz)', x0 + plotW / 2, y0 + h + 38);

    // Y-axis label (time history)
    ctx.save();
    ctx.translate(cell.x + 26, y0 + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('Time (newest ↑)', 0, 0);
    ctx.restore();

    ctx.fillStyle = th.text;
    ctx.font = `12px ${th.font}`;
    ctx.textAlign = 'right';
    ctx.fillText('Now', x0 - 8, y0 + 12);
    ctx.fillText(`−${this.maxSpectrogramSlices}`, x0 - 8, y0 + h - 4);

    // Right-hand colorbar with numeric tick labels
    const cbX = x0 + plotW + 10;
    for (let py = 0; py < h; py++) {
      const t = 1 - py / Math.max(1, h - 1);
      const [rr, gg, bb] = this._colormapRGB(t);
      ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
      ctx.fillRect(cbX, y0 + py, cbW, 1.5);
    }
    ctx.strokeStyle = th.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(cbX, y0, cbW, h);

    const drawCbTick = (val, ty) => {
      ctx.fillStyle = th.text;
      ctx.textAlign = 'left';
      if (r.logY) {
        const expStr = Math.abs(val - Math.round(val)) < 0.05 ? String(Math.round(val)) : val.toFixed(1);
        this._drawPower(ctx, '10', expStr, cbX + cbW + 4, ty, 11, th.font);
      } else {
        ctx.font = `11px ${th.font}`;
        const txt = (val !== 0 && (Math.abs(val) >= 1e3 || Math.abs(val) < 1e-2)) ? val.toExponential(1) : Number(val.toPrecision(3)).toString();
        ctx.fillText(this._fitText(ctx, txt, cbLabelW - 4), cbX + cbW + 4, ty);
      }
    };
    drawCbTick(gMax, y0 + 10);
    if (h >= 70) drawCbTick(0.5 * (gMin + gMax), y0 + h / 2 + 4);
    drawCbTick(gMin, y0 + h - 2);
  }

  _drawPanel(ctx, th, cell, panel, hover) {
    const isLight = th.light;
    const base = this._plotRect(cell);
    if (base.w < 60 || base.h < 30) return;

    const series = (panel.series || []).filter(s => s && !s.hidden && s.ys && s.ys.length);
    const seriesColor = (s) => (isLight && s.colorLight) ? s.colorLight : (s.color || th.series[(s.colorIndex || 0) % th.series.length]);

    // Legend: beside the title when it fits, otherwise on rows of its own between the title and
    // the frame. It is never drawn over the plot, where it could hide a peak.
    const entries = series.filter(s => s.label).map(s => ({
      text: (s.dots ? '• ' : '— ') + s.label,
      color: seriesColor(s),
    }));
    ctx.font = `600 15px ${th.font}`;
    for (const e of entries) e.width = ctx.measureText(e.text).width;
    const inlineW = entries.reduce((sum, e) => sum + e.width + 16, 0);
    ctx.font = `700 16px ${th.font}`;
    const titleFull = panel.title || '';
    const titleW = ctx.measureText(titleFull).width;
    const inline = entries.length === 0 || inlineW + Math.min(titleW, base.w * 0.5) + 24 <= base.w;
    const legendRows = [];
    if (!inline) {
      let row = [];
      let rowW = 0;
      for (const e of entries) {
        if (row.length && rowW + e.width + 16 > base.w) { legendRows.push(row); row = []; rowW = 0; }
        row.push(e);
        rowW += e.width + 16;
      }
      if (row.length) legendRows.push(row);
      const maxLegendH = Math.max(0, base.h - Math.max(40, base.h * 0.5));
      const maxRows = Math.max(1, Math.min(3, Math.floor((maxLegendH - 3) / 18)));
      if (legendRows.length > maxRows) {
        let hiddenCount = legendRows.slice(maxRows).reduce((n, r) => n + r.length, 0);
        legendRows.length = maxRows;
        const lastRow = legendRows[maxRows - 1];
        ctx.font = `600 15px ${th.font}`;
        const rowWidth = (r) => r.reduce((sum, item) => sum + item.width + 16, 0);
        let moreText = `+ ${hiddenCount} more`;
        let moreW = ctx.measureText(moreText).width;
        while (lastRow.length > 0 && rowWidth(lastRow) + moreW > base.w) {
          lastRow.pop();
          hiddenCount += 1;
          moreText = `+ ${hiddenCount} more`;
          moreW = ctx.measureText(moreText).width;
        }
        lastRow.push({ text: moreText, color: th.text, width: moreW });
      }
    }
    const legendH = legendRows.length ? legendRows.length * 18 + 3 : 0;
    const x0 = base.x0;
    const y0 = base.y0 + legendH;
    const w = base.w;
    const h = base.h - legendH;
    if (h < 30) return;
    const axes = resolvePanelAxes(panel);
    const { xMin, xMax, yMin, yMax } = axes;
    const logY = axes.logY;

    const mapX = v => x0 + ((v - xMin) / (xMax - xMin)) * w;
    const mapYAxis = v => y0 + h - ((v - yMin) / (yMax - yMin)) * h;
    // a non-positive value has no place on a logarithmic axis: it is pinned to the bottom edge
    const mapY = v => mapYAxis(logY ? (v > 0 ? Math.log10(v) : yMin) : v);

    // Shaded band of x (the unstable half-plane of an eigenvalue map)
    if (panel.shadeX) {
      const a = Math.max(xMin, panel.shadeX.from !== undefined ? panel.shadeX.from : xMin);
      const b = Math.min(xMax, panel.shadeX.to !== undefined ? panel.shadeX.to : xMax);
      if (b > a) {
        ctx.fillStyle = panel.shadeX.color || 'rgba(239, 68, 68, 0.14)';
        ctx.fillRect(mapX(a), y0, mapX(b) - mapX(a), h);
        if (panel.shadeX.label) {
          ctx.fillStyle = '#ef4444';
          ctx.font = `600 13px ${th.font}`;
          ctx.textAlign = 'right';
          ctx.fillText(panel.shadeX.label, mapX(b) - 8, y0 + h - 9);
        }
      }
    }

    // Grid lines at the ticks
    ctx.strokeStyle = th.grid;
    ctx.lineWidth = 1.25;
    for (const yv of axes.yTicks) {
      const gy = mapYAxis(yv);
      ctx.beginPath();
      ctx.moveTo(x0, gy);
      ctx.lineTo(x0 + w, gy);
      ctx.stroke();
    }
    for (const xv of axes.xTicks) {
      const gx = mapX(xv);
      ctx.beginPath();
      ctx.moveTo(gx, y0);
      ctx.lineTo(gx, y0 + h);
      ctx.stroke();
    }

    // Bare mechanical frequency dotted reference lines. A label sits at the top of its line unless
    // a curve reaches up there (the tip of a resonance), in which case it goes to the bottom.
    const refDraw = [];
    if (panel.refs && panel.refs.length) {
      ctx.save();
      ctx.strokeStyle = th.ref;
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 1.8;
      panel.refs.forEach((r) => {
        if (!(r.x >= xMin && r.x <= xMax)) return;
        const rx = mapX(r.x);
        ctx.beginPath();
        ctx.moveTo(rx, y0);
        ctx.lineTo(rx, y0 + h);
        ctx.stroke();
        if (!r.label) return;
        let highest = y0 + h;   // smallest pixel y of any curve within a few pixels of the line
        for (const s of series) {
          if (s.dots) continue;
          const sxs = s.xs || panel.xs || [];
          for (let i = 0; i < s.ys.length; i++) {
            if (Math.abs(mapX(sxs[i]) - rx) <= 26 && Number.isFinite(s.ys[i])) highest = Math.min(highest, mapY(s.ys[i]));
          }
        }
        refDraw.push({ label: r.label, rx, atTop: highest > y0 + 44 });
      });
      ctx.restore();
      // neighbouring labels are stacked on up to three rows instead of printed over each other
      ctx.font = `600 15px ${th.font}`;
      const rowEnd = { top: [-Infinity, -Infinity, -Infinity], bottom: [-Infinity, -Infinity, -Infinity] };
      refDraw.sort((p, q) => p.rx - q.rx);
      for (const r of refDraw) {
        const half = ctx.measureText(r.label).width / 2 + 4;
        const ends = r.atTop ? rowEnd.top : rowEnd.bottom;
        let row = ends.findIndex(end => end < r.rx - half - 2);
        if (row < 0) row = 0;
        ends[row] = r.rx + half;
        r.y = r.atTop ? y0 + 18 + row * 17 : y0 + h - 10 - row * 17;
      }
    }

    // Optional zero line for bipolar cross-spectra
    if (panel.zeroLine && !logY && yMin < 0 && yMax > 0) {
      const zy = mapYAxis(0);
      ctx.strokeStyle = th.axis;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x0, zy);
      ctx.lineTo(x0 + w, zy);
      ctx.stroke();
    }

    // Optional horizontal detection / shot-noise floor line
    if (panel.floorValue !== undefined && panel.floorValue !== null && (!logY || panel.floorValue > 0)) {
      const fy = mapY(panel.floorValue);
      if (fy >= y0 && fy <= y0 + h) {
        ctx.save();
        ctx.strokeStyle = th.floor;
        ctx.setLineDash([8, 6]);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(x0, fy);
        ctx.lineTo(x0 + w, fy);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Curves (the clip only trims line caps and markers at the frame: the axes contain all the data)
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0 - 1, y0 - 1, w + 2, h + 2);
    ctx.clip();

    for (const s of series) {
      const col = seriesColor(s);
      const sxs = s.xs || panel.xs || [];
      if (s.dots) {
        // Scatter dots (e.g., simulated Langevin periodogram points, eigenvalues, operating points)
        ctx.fillStyle = col;
        const step = Math.max(1, Math.floor(s.ys.length / 180));
        const radius = s.markerSize || (s.ys.length <= 24 ? 4.6 : 2.7);
        for (let i = 0; i < s.ys.length; i += step) {
          if (!Number.isFinite(sxs[i]) || !Number.isFinite(s.ys[i]) || (logY && !(s.ys[i] > 0))) continue;
          ctx.beginPath();
          ctx.arc(mapX(sxs[i]), mapY(s.ys[i]), radius, 0, Math.PI * 2);
          ctx.fill();
        }
        continue;
      }

      ctx.save();
      if (s.dashed) ctx.setLineDash([7, 5]);
      ctx.beginPath();
      let started = false;
      let firstX = null;
      let lastX = null;
      for (let i = 0; i < s.ys.length; i++) {
        if (!Number.isFinite(sxs[i]) || !Number.isFinite(s.ys[i])) { started = false; continue; }
        const px = mapX(sxs[i]);
        const py = mapY(s.ys[i]);
        if (!started) { ctx.moveTo(px, py); started = true; if (firstX === null) firstX = px; }
        else ctx.lineTo(px, py);
        lastX = px;
      }
      ctx.strokeStyle = col;
      ctx.lineWidth = s.lineWidth || (isLight ? 2.4 : 3.0);
      ctx.lineJoin = 'round';
      ctx.stroke();

      if (s.fill && !isLight && firstX !== null) {
        ctx.lineTo(lastX, y0 + h);
        ctx.lineTo(firstX, y0 + h);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, y0, 0, y0 + h);
        grad.addColorStop(0, th.fill);
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = grad;
        ctx.fill();
      }
      ctx.restore();
    }
    ctx.restore();

    ctx.font = `600 15px ${th.font}`;
    ctx.textAlign = 'center';
    for (const r of refDraw) {
      const half = ctx.measureText(r.label).width / 2 + 4;
      const cx = Math.max(x0 + half, Math.min(x0 + w - half, r.rx));
      ctx.save();
      ctx.globalAlpha = 0.8;
      ctx.fillStyle = th.bg;
      ctx.fillRect(cx - half, r.y - 14, 2 * half, 18);
      ctx.restore();
      ctx.fillStyle = th.refText;
      ctx.fillText(r.label, cx, r.y);
    }

    if (series.length === 0) {
      ctx.fillStyle = th.text;
      ctx.font = `600 15px ${th.font}`;
      ctx.textAlign = 'center';
      ctx.fillText(panel.emptyText || 'no data for this plot at the current settings', x0 + w / 2, y0 + h / 2);
    }

    // Frame border + inward ticks (xmgrace style)
    ctx.strokeStyle = th.axis;
    ctx.lineWidth = isLight ? 2.4 : 1.8;
    ctx.strokeRect(x0, y0, w, h);

    // X ticks & labels (thinned if they would touch)
    ctx.fillStyle = th.text;
    ctx.font = `15px ${th.font}`;
    ctx.textAlign = 'center';
    const xLabels = axes.xTicks.map(v => formatTick(v, axes.xStep));
    const widest = Math.max(1, ...xLabels.map(t => ctx.measureText(t).width));
    const pitch = axes.xTicks.length > 1 ? Math.abs(mapX(axes.xTicks[1]) - mapX(axes.xTicks[0])) : w;
    const xSkip = Math.max(1, Math.ceil((widest + 10) / Math.max(1, pitch)));
    axes.xTicks.forEach((xv, i) => {
      const gx = mapX(xv);
      ctx.beginPath();
      ctx.moveTo(gx, y0 + h);
      ctx.lineTo(gx, y0 + h - 7);
      ctx.moveTo(gx, y0);
      ctx.lineTo(gx, y0 + 7);
      ctx.stroke();
      if (i % xSkip === 0) ctx.fillText(xLabels[i], gx, y0 + h + 19);
    });
    if (panel.xLabel) {
      ctx.fillStyle = th.label;
      ctx.font = `600 16px ${th.font}`;
      ctx.fillText(this._fitText(ctx, panel.xLabel, w + 60), x0 + w / 2, y0 + h + 39);
    }

    // Y ticks & labels. A linear axis of very large or small numbers shares one power of ten,
    // shown beside the axis title.
    let yPower = 0;
    if (!logY) {
      const maxAbs = Math.max(Math.abs(yMin), Math.abs(yMax));
      if (maxAbs > 0 && (maxAbs >= 1e4 || maxAbs < 1e-2)) yPower = Math.floor(Math.log10(maxAbs));
    }
    const yScale = Math.pow(10, yPower);
    ctx.fillStyle = th.text;
    ctx.textAlign = 'right';
    const ySkip = Math.max(1, Math.ceil(22 / Math.max(1, h / Math.max(1, axes.yTicks.length - 1))));
    axes.yTicks.forEach((yv, i) => {
      const gy = mapYAxis(yv);
      ctx.beginPath();
      ctx.moveTo(x0, gy);
      ctx.lineTo(x0 + 7, gy);
      ctx.moveTo(x0 + w, gy);
      ctx.lineTo(x0 + w - 7, gy);
      ctx.stroke();
      if (i % ySkip !== 0) return;
      if (logY) {
        this._drawPower(ctx, '10', Math.round(yv), x0 - 10, gy + 5, 15, th.font);
      } else {
        ctx.font = `15px ${th.font}`;
        ctx.fillText(formatTick(yv / yScale, axes.yStep / yScale), x0 - 10, gy + 5);
      }
    });

    // Rotated Y-axis title
    if (panel.yLabel || yPower !== 0) {
      ctx.save();
      ctx.translate(cell.x + 24, y0 + h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = th.label;
      ctx.textAlign = 'center';
      ctx.font = `600 16px ${th.font}`;
      const base = this._fitText(ctx, panel.yLabel || '', h + 40 - (yPower !== 0 ? 56 : 0));
      if (yPower !== 0) {
        const wLabel = ctx.measureText(base + '  ').width;
        ctx.font = `600 16px ${th.font}`;
        const wPow = ctx.measureText('×10').width + ctx.measureText(String(yPower)).width * 0.72 + 1;
        const left = -(wLabel + wPow) / 2;
        ctx.textAlign = 'left';
        ctx.fillText(base, left, 0);
        this._drawPower(ctx, '×10', yPower, left + wLabel, 0, 16, th.font, '600');
      } else {
        ctx.fillText(base, 0, 0);
      }
      ctx.restore();
    }

    // Panel title, then the legend (laid out at the top of this method)
    ctx.font = `700 16px ${th.font}`;
    ctx.textAlign = 'left';
    ctx.fillStyle = th.label;
    if (titleFull) ctx.fillText(this._fitText(ctx, titleFull, inline ? w - inlineW - 14 : w - 4), x0 + 4, base.y0 - 9);

    ctx.font = `600 15px ${th.font}`;
    if (inline) {
      let lx = x0 + w;
      ctx.textAlign = 'right';
      for (let i = entries.length - 1; i >= 0; i--) {
        ctx.fillStyle = entries[i].color;
        ctx.fillText(entries[i].text, lx, base.y0 - 9);
        lx -= entries[i].width + 16;
      }
    } else {
      ctx.textAlign = 'left';
      legendRows.forEach((row, i) => {
        let lx = x0 + 4;
        for (const e of row) {
          const avail = Math.max(0, x0 + w - lx);
          ctx.fillStyle = e.color;
          ctx.fillText(this._fitText(ctx, e.text, avail), lx, base.y0 + 9 + i * 18);
          lx += e.width + 16;
        }
      });
    }

    // Interactive cursor crosshair (pop-out windows)
    if (hover && hover.x >= x0 && hover.x <= x0 + w && hover.y >= cell.y && hover.y <= cell.y + cell.h) {
      const xv = xMin + ((hover.x - x0) / w) * (xMax - xMin);
      ctx.save();
      ctx.strokeStyle = isLight ? 'rgba(15,23,42,0.45)' : 'rgba(248,250,252,0.45)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(hover.x, y0);
      ctx.lineTo(hover.x, y0 + h);
      ctx.stroke();
      ctx.setLineDash([]);

      const fmt = v => (v !== 0 && (Math.abs(v) < 1e-2 || Math.abs(v) >= 1e4) ? v.toExponential(2) : v.toFixed(2));
      const lines = [`x = ${formatTick(xv, axes.xStep / 20)}${panel.hoverUnit ? ' ' + panel.hoverUnit : ''}`];
      const allDots = series.length > 0 && series.every(s => s.dots);
      if (allDots) {
        let bestPt = null;
        let bestDist = 20;
        for (const s of series) {
          const sxs = s.xs || panel.xs || [];
          for (let i = 0; i < s.ys.length; i++) {
            if (!Number.isFinite(sxs[i]) || !Number.isFinite(s.ys[i]) || (logY && !(s.ys[i] > 0))) continue;
            const dist = Math.hypot(mapX(sxs[i]) - hover.x, mapY(s.ys[i]) - hover.y);
            if (dist < bestDist) {
              bestDist = dist;
              bestPt = { label: s.label || 'point', x: sxs[i], y: s.ys[i] };
            }
          }
        }
        if (bestPt) lines.push(`${bestPt.label}: (${fmt(bestPt.x)}, ${fmt(bestPt.y)})`);
      } else {
        for (const s of series) {
          if (s.dots || lines.length >= 5) continue;
          const sxs = s.xs || panel.xs || [];
          let sLo = Infinity;
          let sHi = -Infinity;
          let iBest = -1;
          let dBest = Infinity;
          for (let i = 0; i < sxs.length; i++) {
            const xi = sxs[i];
            if (!Number.isFinite(xi)) continue;
            if (xi < sLo) sLo = xi;
            if (xi > sHi) sHi = xi;
            const d = Math.abs(xi - xv);
            if (d < dBest) { dBest = d; iBest = i; }
          }
          if (iBest >= 0 && xv >= sLo && xv <= sHi && Number.isFinite(s.ys[iBest])) {
            lines.push(`${s.label || 'curve'}: ${fmt(s.ys[iBest])}`);
          }
        }
      }
      ctx.font = '600 13px ui-monospace, Menlo, monospace';
      const bw = Math.max(...lines.map(t => ctx.measureText(t).width)) + 18;
      const bh = lines.length * 17 + 8;
      const bx = Math.min(x0 + w - bw - 4, Math.max(x0 + 4, hover.x + 10));
      ctx.fillStyle = 'rgba(15,23,42,0.90)';
      ctx.fillRect(bx, y0 + 6, bw, bh);
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      lines.forEach((t, i) => ctx.fillText(t, bx + 9, y0 + 22 + i * 17));
      ctx.restore();
    }
  }
}

// --- stickers on the back of the monitor ---------------------------------------------------------

/** The sticker sheet's canvas size, and the brand artwork drawn on it once it has loaded. */
export const STICKER_PX = { width: 1024, height: 640 };
export const STICKER_ART = {
  logo: '../brand/levisim_logo_dark.svg',
  favicon: '../favicon.svg',
};
const STICKER_FONT = 'Arial, Helvetica, sans-serif';
// the six labs' landing-page accents, for the hexagonal 'six labs' sticker
const LAB_ACCENTS = ['#f43f5e', '#f59e0b', '#38bdf8', '#10b981', '#a855f7', '#84cc16'];

/** The lab of the page (its directory), or '' (in node, or on the landing page). */
function labOfPage() {
  const path = (typeof location !== 'undefined' && location.pathname) || '';
  return Object.keys(LEVIBOT_CARDS).find(k => path.includes(`/${k}/`)) || '';
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/** A die-cut sticker: a white border, a faint shadow, then `art(ctx)` drawn inside `path(ctx)`. */
function sticker(ctx, x, y, angle, path, fill, art) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.save();
  ctx.shadowColor = 'rgba(0, 0, 0, 0.35)';
  ctx.shadowBlur = 8;
  ctx.shadowOffsetY = 3;
  path(ctx, 9);
  ctx.fillStyle = '#fbfbf9';
  ctx.fill();
  ctx.restore();
  path(ctx, 0);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.save();
  path(ctx, 0);
  ctx.clip();
  art(ctx);
  ctx.restore();
  ctx.restore();
}

/** levisim's favicon, the 'v' cone with its trapped pearl, drawn natively (the favicon.svg paths). */
export function drawBrandMark(ctx, x, y, size) {
  const k = size / 32;
  ctx.save();
  ctx.translate(x - 16 * k, y - 16 * k);
  ctx.scale(k, k);
  const cone = ctx.createLinearGradient(0, 27.5, 0, 2);
  cone.addColorStop(0, '#e8452c');
  cone.addColorStop(1, '#ee7961');
  ctx.fillStyle = cone;
  ctx.beginPath();
  ctx.moveTo(29, 2); ctx.lineTo(20.38, 27.5); ctx.lineTo(11.63, 27.5); ctx.lineTo(3, 2);
  ctx.lineTo(10.2, 2); ctx.lineTo(15.99, 21.9); ctx.lineTo(21.8, 2); ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#55595f';
  ctx.beginPath(); ctx.arc(16, 24.5, 5.5, 0, 2 * Math.PI); ctx.fill();
  const pearl = ctx.createRadialGradient(14.4, 22.8, 0.2, 16, 24.5, 4.4);
  pearl.addColorStop(0, '#ffffff');
  pearl.addColorStop(1, '#dfe3e8');
  ctx.fillStyle = pearl;
  ctx.beginPath(); ctx.arc(16, 24.5, 4.4, 0, 2 * Math.PI); ctx.fill();
  ctx.restore();
}

/**
 * Draws the stickers on a transparent STICKER_PX sheet: the full logo, the favicon's 'v', a
 * hexagon with the six labs' colours round the 'v', and two stickers of `lab`'s levibot (a badge
 * and a label; none for a page that is not a lab's). `art.logo` and
 * `art.favicon` (images of brand/levisim_logo_dark.svg and favicon.svg), when given, are drawn on
 * their stickers; until then the logo's wordmark is set in type and the 'v' drawn from its paths.
 */
export function drawMonitorStickers(ctx, art = {}, lab = labOfPage()) {
  const { width: W, height: H } = STICKER_PX;
  ctx.clearRect(0, 0, W, H);
  // 1. the full logo, on a dark navy sticker
  const lw = 470, lh = 150;
  sticker(ctx, 300, 170, -0.09, (c, g) => roundRect(c, -lw / 2 - g, -lh / 2 - g, lw + 2 * g, lh + 2 * g, 26 + g), '#0b1324', (c) => {
    if (art.logo) {
      c.drawImage(art.logo, -lw / 2 + 24, -lh / 2 + 14, lw - 48, (lw - 48) * 346 / 1243);
    } else {
      drawBrandMark(c, -lw / 2 + 80, 0, 96);
      c.fillStyle = '#eceef1';
      c.font = `800 82px ${STICKER_FONT}`;
      c.textAlign = 'left';
      c.textBaseline = 'middle';
      c.fillText('levisim', -lw / 2 + 140, 6);
    }
  });
  // 2. the favicon's 'v', die-cut round
  sticker(ctx, 800, 168, 0.16, (c, g) => { c.beginPath(); c.arc(0, 0, 92 + g, 0, 2 * Math.PI); }, '#ffffff', (c) => {
    if (art.favicon) c.drawImage(art.favicon, -75, -75, 150, 150);
    else drawBrandMark(c, 0, 0, 150);
  });
  // 3. the lab's own robot, twice: a round badge and a label (shared/levibots_brand.js)
  if (LEVIBOT_CARDS[lab]) {
    sticker(ctx, 196, 468, 0.12, (c, g) => { c.beginPath(); c.arc(0, 0, 112 + g, 0, 2 * Math.PI); }, '#0b1018', (c) => drawBotBadge(c, lab, 112));
    const bw = 330, bh = 150;
    sticker(ctx, 512, 432, -0.07, (c, g) => roundRect(c, -bw / 2 - g, -bh / 2 - g, bw + 2 * g, bh + 2 * g, 14 + g), '#f5f1e6', (c) => drawBotLabel(c, lab, bw, bh));
  }
  // 4. six labs: a hexagon with the labs' colours round the 'v'
  const hexPath = (c, g) => {
    c.beginPath();
    for (let i = 0; i < 6; i++) {
      const a = Math.PI / 6 + i * Math.PI / 3;
      const rr = 118 + g;
      if (i === 0) c.moveTo(rr * Math.cos(a), rr * Math.sin(a)); else c.lineTo(rr * Math.cos(a), rr * Math.sin(a));
    }
    c.closePath();
  };
  sticker(ctx, 790, 452, 0.21, hexPath, '#0f172a', (c) => {
    LAB_ACCENTS.forEach((col, i) => {
      const a = -Math.PI / 2 + i * Math.PI / 3;
      const glow = c.createRadialGradient(70 * Math.cos(a), 70 * Math.sin(a), 2, 70 * Math.cos(a), 70 * Math.sin(a), 22);
      glow.addColorStop(0, '#ffffff');
      glow.addColorStop(0.35, col);
      glow.addColorStop(1, 'rgba(15, 23, 42, 0)');
      c.fillStyle = glow;
      c.beginPath(); c.arc(70 * Math.cos(a), 70 * Math.sin(a), 22, 0, 2 * Math.PI); c.fill();
    });
    drawBrandMark(c, 0, -4, 74);
    c.fillStyle = '#cbd5e1';
    c.font = `700 17px ${STICKER_FONT}`;
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillText('SIX LABS', 0, 44);
  });
}

/**
 * The decal of stickers for the back of a monitor `width` x `height` whose body is `halfDepth`
 * deep either side of its centre: a plane just behind the back panel, facing backwards.
 */
export function createBackStickers(width, height, halfDepth) {
  const w = width - 0.5, h = w * STICKER_PX.height / STICKER_PX.width;
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.42, metalness: 0.0, transparent: true, alphaTest: 0.04, side: THREE.FrontSide });
  mat.name = 'monitor-stickers';
  const decal = new THREE.Mesh(new THREE.PlaneGeometry(w, Math.min(h, height - 0.4)), mat);
  decal.name = 'monitor:back-stickers';
  decal.rotation.y = Math.PI;                  // faces -z: away from the screen
  decal.position.set(0, 0.05, -halfDepth - 0.004);
  decal.renderOrder = 1;
  const canvas = typeof document !== 'undefined' && document.createElement ? document.createElement('canvas') : null;
  if (canvas) {
    canvas.width = STICKER_PX.width;
    canvas.height = STICKER_PX.height;
  }
  const ctx = canvas && canvas.getContext ? canvas.getContext('2d') : null;
  if (ctx) {
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    mat.map = tex;
    const art = {};
    const redraw = () => { drawMonitorStickers(ctx, art); tex.needsUpdate = true; };
    redraw();
    // the brand artwork, once its SVGs have loaded (in a browser); until then the natively drawn mark
    if (typeof Image !== 'undefined') {
      for (const [key, path] of Object.entries(STICKER_ART)) {
        try {
          const img = new Image();
          img.onload = () => { art[key] = img; redraw(); };
          img.src = new URL(path, import.meta.url).href;
        } catch (_) { /* no image: the drawing in type stays */ }
      }
    }
    decal.userData.canvas = canvas;
    decal.userData.redraw = (images) => { Object.assign(art, images || {}); redraw(); };
  }
  return decal;
}

