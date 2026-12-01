/**
 * Shared UI helpers for levisim Three.js laboratories:
 *   - Mobile-first drawer auto-collapse (keeps 3D bench unobstructed on phones/tablets)
 *   - Light / Dark lab theme toggle synced across CSS + Three.js scene + localStorage
 *   - Live Spectrogram heatmap toggle
 *   - Clickable 3D Bench Schematic Sticker + 2D Pop-Out modal
 *   - Paper-style diagrammatic optical bench schematic renderers
 */
import { applyLabThemeToScene } from './optics_materials.js';

const THEME_STORAGE_KEY = 'levisim_web_theme';

/**
 * Initialises mobile auto-collapse, Light/Dark mode toggle, Spectrogram toggle,
 * and the 2D Schematic Pop-Out modal for any levisim web lab.
 */
export function initSharedLabChrome(sceneApp, {
  onThemeChange = null,
  onSpectrogramToggle = null,
} = {}) {
  const drawer = document.getElementById('drawer') || document.getElementById('controls-drawer');
  const btnDrawer = document.getElementById('btn-drawer');

  // 1. Mobile optimization: collapse slider drawer on narrow viewports so 3D bench isn't blocked
  if (drawer && window.innerWidth <= 900) {
    drawer.classList.add('collapsed');
    if (btnDrawer) btnDrawer.classList.remove('active');
  }

  // 2. Light / Dark Mode toggle (persisted across labs)
  const btnLight = document.getElementById('btn-light-mode');
  const applyMode = (mode) => {
    const isLight = mode === 'light';
    document.body.classList.toggle('theme-light', isLight);
    if (btnLight) {
      btnLight.textContent = isLight ? 'Mode: Light' : 'Mode: Dark';
      btnLight.classList.toggle('active', isLight);
    }
    applyLabThemeToScene(sceneApp, mode);
    try { localStorage.setItem(THEME_STORAGE_KEY, mode); } catch (_) { /* ignore */ }
    if (onThemeChange) onThemeChange(mode);
  };

  let savedMode = 'dark';
  try {
    const stored = localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === 'light' || stored === 'dark') savedMode = stored;
  } catch (_) { /* ignore */ }
  applyMode(savedMode);

  if (btnLight) {
    btnLight.addEventListener('click', () => {
      const next = document.body.classList.contains('theme-light') ? 'dark' : 'light';
      applyMode(next);
    });
  }

  // 3. Live Spectrogram toggle
  const btnSpec = document.getElementById('btn-spectrogram');
  if (btnSpec && sceneApp && sceneApp.monitor) {
    btnSpec.addEventListener('click', () => {
      const next = !sceneApp.monitor.spectrogramEnabled;
      sceneApp.monitor.setSpectrogram(next);
      btnSpec.textContent = next ? 'Spectrogram: ON' : 'Spectrogram: OFF';
      btnSpec.classList.toggle('active', next);
      if (onSpectrogramToggle) onSpectrogramToggle(next);
    });
  }

  // 4. Schematic Pop-Out modal (opened from 3D table sticker click or topbar button)
  const schemOverlay = document.getElementById('schematic-popout');
  const schemCanvas = document.getElementById('schematic-canvas');
  const btnSchem = document.getElementById('btn-schematic');
  const btnCloseSchem = document.getElementById('btn-close-schematic');

  const openSchematic = (forceOpen = null) => {
    if (!schemOverlay) return;
    const shouldOpen = forceOpen === null ? !schemOverlay.classList.contains('open') : Boolean(forceOpen);
    schemOverlay.classList.toggle('open', shouldOpen);
    if (btnSchem) btnSchem.classList.toggle('active', shouldOpen);
    if (shouldOpen && sceneApp && sceneApp.benchSticker && schemCanvas) {
      sceneApp.benchSticker.userData.copyToCanvas(schemCanvas);
    }
  };

  if (btnSchem) btnSchem.addEventListener('click', () => openSchematic());
  if (btnCloseSchem) btnCloseSchem.addEventListener('click', () => openSchematic(false));

  return {
    applyMode,
    openSchematic,
    refreshSchematicPopout: () => {
      if (schemOverlay && schemOverlay.classList.contains('open') && sceneApp && sceneApp.benchSticker && schemCanvas) {
        sceneApp.benchSticker.userData.copyToCanvas(schemCanvas);
      }
    },
  };
}

/* ============================================================================
 * Paper-style diagrammatic optical bench schematic renderers
 * ========================================================================== */

function drawBox(ctx, x, y, w, h, label, sub = '', fill = '#e2e8f0', stroke = '#0f172a') {
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 3;
  ctx.fillRect(x, y, w, h);
  ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = '#0f172a';
  ctx.font = '700 17px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(label, x + w / 2, y + h / 2 + (sub ? -3 : 6));
  if (sub) {
    ctx.fillStyle = '#475569';
    ctx.font = '600 13px Arial, Helvetica, sans-serif';
    ctx.fillText(sub, x + w / 2, y + h / 2 + 16);
  }
}

function drawLens(ctx, cx, cy, rx, ry, label) {
  ctx.save();
  ctx.fillStyle = 'rgba(56, 189, 248, 0.28)';
  ctx.strokeStyle = '#0284c7';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#0f172a';
  ctx.font = '700 14px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(label, cx, cy + ry + 20);
  ctx.restore();
}

function drawBeamLine(ctx, x1, y1, x2, y2, color = '#dc2626', width = 5) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  // Arrowhead at midpoint
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  const ang = Math.atan2(y2 - y1, x2 - x1);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(mx + Math.cos(ang) * 9, my + Math.sin(ang) * 9);
  ctx.lineTo(mx + Math.cos(ang + 2.5) * 9, my + Math.sin(ang + 2.5) * 9);
  ctx.lineTo(mx + Math.cos(ang - 2.5) * 9, my + Math.sin(ang - 2.5) * 9);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/**
 * Publication-style diagram for the Free-Space Optical Tweezer (PRR 6, 2024).
 */
export function drawTweezerSchematic(ctx, W, H, info = {}) {
  const yAxis = 330;
  // UHV chamber dashed outline
  ctx.save();
  ctx.strokeStyle = '#64748b';
  ctx.lineWidth = 3;
  ctx.setLineDash([10, 7]);
  ctx.strokeRect(370, 180, 290, 290);
  ctx.restore();
  ctx.fillStyle = '#334155';
  ctx.font = '700 16px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(`UHV CHAMBER (${info.pressure || '1e-2 mbar'})`, 515, 206);

  // Beam path
  drawBeamLine(ctx, 148, yAxis, 232, yAxis);
  drawBeamLine(ctx, 248, yAxis, 315, yAxis);
  drawBeamLine(ctx, 365, yAxis, 440, yAxis);
  // Focused Gaussian waist inside chamber
  ctx.save();
  ctx.fillStyle = 'rgba(220, 38, 38, 0.22)';
  ctx.beginPath();
  ctx.moveTo(445, yAxis - 38);
  ctx.lineTo(515, yAxis - 5);
  ctx.lineTo(585, yAxis - 38);
  ctx.lineTo(585, yAxis + 38);
  ctx.lineTo(515, yAxis + 5);
  ctx.lineTo(445, yAxis + 38);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  drawBeamLine(ctx, 590, yAxis, 715, yAxis);
  drawBeamLine(ctx, 765, yAxis, 865, yAxis);
  drawBeamLine(ctx, 740, yAxis - 25, 740, 175);

  // Components
  drawBox(ctx, 48, yAxis - 34, 100, 68, '1064 nm', info.power || '400 mW', '#fee2e2', '#991b1b');
  drawBox(ctx, 224, yAxis - 44, 24, 88, '', '', '#fef3c7', '#b45309');
  ctx.fillStyle = '#0f172a';
  ctx.font = '700 14px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('λ/2', 236, yAxis + 66);

  // PBS cube
  drawBox(ctx, 315, yAxis - 25, 50, 50, 'PBS', '', '#dbeafe', '#1d4ed8');
  ctx.strokeStyle = '#1d4ed8';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(315, yAxis + 25); ctx.lineTo(365, yAxis - 25); ctx.stroke();

  // Objectives
  drawLens(ctx, 442, yAxis, 14, 52, 'NA 0.77');
  drawLens(ctx, 588, yAxis, 14, 52, 'Collim.');

  // 4-electrode ring + trapped bead
  ctx.strokeStyle = '#d97706';
  ctx.lineWidth = 4;
  ctx.beginPath(); ctx.arc(515, yAxis, 34, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = '#0ea5e9';
  ctx.beginPath(); ctx.arc(515, yAxis, 9, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#0f172a';
  ctx.font = '700 14px Arial, Helvetica, sans-serif';
  ctx.fillText(`SiO₂ Bead · ψ=${info.psi || '+45°'}`, 515, yAxis + 60);

  // 50/50 BS cube + Balanced PDs
  drawBox(ctx, 715, yAxis - 25, 50, 50, '50:50', '', '#dbeafe', '#1d4ed8');
  ctx.strokeStyle = '#1d4ed8';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(715, yAxis - 25); ctx.lineTo(765, yAxis + 25); ctx.stroke();

  drawBox(ctx, 865, yAxis - 30, 108, 60, 'PD_x', 'Balanced', '#dcfce7', '#15803d');
  drawBox(ctx, 686, 115, 108, 60, 'PD_y', 'Balanced', '#dcfce7', '#15803d');

  // Electronic feedback + RF Analyzer
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(919, yAxis + 30); ctx.lineTo(919, 535); ctx.lineTo(515, 535); ctx.lineTo(515, 364);
  ctx.stroke();
  drawBox(ctx, 640, 505, 195, 58, 'RF ANALYZER / FB', 'Sxx, Syy, Cxy, Qxy', '#f1f5f9', '#0f172a');

  // Legend footer
  ctx.fillStyle = '#475569';
  ctx.font = '600 15px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('levisim · Free-Space Optical Tweezer (Trap / SpectralDensityTheory / PRR 6, 2024)', 48, 594);
}

/**
 * Publication-style diagram for the Coherent-Scattering Cavity Trap (PRR 5 & PRR 8).
 */
export function drawCavitySchematic(ctx, W, H, info = {}) {
  const yAxis = 335;
  const nBeads = info.num_traps || 2;

  // UHV chamber
  ctx.save();
  ctx.strokeStyle = '#64748b';
  ctx.lineWidth = 3;
  ctx.setLineDash([10, 7]);
  ctx.strokeRect(210, 185, 390, 290);
  ctx.restore();
  ctx.fillStyle = '#334155';
  ctx.font = '700 16px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(`UHV FABRY-PÉROT CAVITY (N = ${nBeads}, F = ${info.finesse || '40k'})`, 405, 212);

  // Standing wave cavity mode
  ctx.save();
  ctx.fillStyle = 'rgba(220, 38, 38, 0.16)';
  ctx.fillRect(245, yAxis - 22, 320, 44);
  ctx.strokeStyle = '#dc2626';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let x = 245; x <= 565; x += 2) {
    const sy = yAxis + Math.sin(((x - 245) / 320) * Math.PI * 10) * 16;
    if (x === 245) ctx.moveTo(x, sy); else ctx.lineTo(x, sy);
  }
  ctx.stroke();
  ctx.restore();

  // Curved HR cavity mirrors + piezo stages
  drawLens(ctx, 240, yAxis, 12, 62, 'HR M1 (Φ)');
  drawLens(ctx, 570, yAxis, 12, 62, 'HR M2 (Δ)');

  // Vertical tweezers + beads
  const span = nBeads === 1 ? 0 : Math.min(220, 56 * (nBeads - 1));
  for (let i = 0; i < nBeads; i++) {
    const bx = 405 + (nBeads === 1 ? 0 : -span / 2 + (i / (nBeads - 1)) * span);
    drawBeamLine(ctx, bx, 455, bx, yAxis + 14, '#e11d48', 3);
    ctx.fillStyle = '#0ea5e9';
    ctx.beginPath(); ctx.arc(bx, yAxis, 8, 0, Math.PI * 2); ctx.fill();
  }
  drawBox(ctx, 295, 505, 220, 56, 'TWEEZER ARRAY + EOM', `φ_n, θ_n · 1064 nm`, '#fee2e2', '#991b1b');

  // Output beam -> Homodyne 50:50 BS -> Balanced PDs
  drawBeamLine(ctx, 582, yAxis, 715, yAxis);
  drawBox(ctx, 715, yAxis - 26, 52, 52, '50:50', '', '#dbeafe', '#1d4ed8');
  ctx.strokeStyle = '#1d4ed8';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(715, yAxis - 26); ctx.lineTo(767, yAxis + 26); ctx.stroke();

  // LO beam from bottom
  drawBeamLine(ctx, 741, 470, 741, yAxis + 26, '#f97316', 4);
  drawBox(ctx, 680, 470, 122, 56, 'LO PIEZO', `θ_hom=${info.theta_hom || '45°'}`, '#ffedd5', '#c2410c');

  // Balanced PDs -> RF Monitor
  drawBeamLine(ctx, 767, yAxis, 862, yAxis);
  drawBeamLine(ctx, 741, yAxis - 26, 741, 180);
  drawBox(ctx, 862, yAxis - 30, 110, 60, 'PD +', 'Homodyne', '#dcfce7', '#15803d');
  drawBox(ctx, 686, 120, 110, 60, 'PD −', 'Homodyne', '#dcfce7', '#15803d');

  // Left legend
  drawBox(ctx, 42, yAxis - 34, 136, 68, 'CAVITY QLT', info.stable || 'STABLE', '#f1f5f9', '#0f172a');

  ctx.fillStyle = '#475569';
  ctx.font = '600 15px Arial, Helvetica, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('levisim · Coherent-Scattering Cavity MultiTrap (QLT / PRR 5, 2023 & PRR 8, 2026)', 48, 594);
}
