/**
 * Photorealistic Three.js Quantum Optics Lab scene for Two-Tone Entanglement
 * (levisim.multiphysics.two_tone — dual red/blue sideband AOM tweezer beams
 * driving a high-finesse cavity to create stationary x-y two-mode squeezing).
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

import {
  buildDarkroomBackdrop,
  buildDarkroomEnvironment,
  createOpticsMaterials,
} from '../shared/optics_materials.js';
import {
  createBeamSegment,
  createBeamSplitterCube,
  createBenchSticker,
  createCoaxCable,
  createOpticalTable,
  createPhotodetector,
  createPostAssembly,
  createUHVChamber,
  createWarningSign,
} from '../shared/optics_bench.js';
import { SpectrumMonitor } from '../shared/monitor_screen.js';
import { DiegeticController } from '../shared/diegetic_ux.js';

export const TWO_TONE_BOOKMARKS = {
  bench:   { pos: [0.35, 5.9, 13.0],   target: [0.15, 1.75, -0.45] },
  focus:   { pos: [-1.05, 2.55, 4.95], target: [-1.55, 1.88, 0.85] },
  monitor: { pos: [1.65, 3.62, 2.75],  target: [2.45, 2.98, -3.75] },
};

const CAV_X = -1.55;
const CAV_Y = 1.88;
const CAV_Z = 0.85;

function drawTwoToneSchematic(ctx, W, H, info = {}) {
  const cy = 330;
  // Red & Blue AOM tone boxes on left
  ctx.fillStyle = '#fee2e2'; ctx.strokeStyle = '#dc2626'; ctx.lineWidth = 3;
  ctx.fillRect(42, cy - 115, 155, 68); ctx.strokeRect(42, cy - 115, 155, 68);
  ctx.fillStyle = '#0f172a'; ctx.font = '700 15px Arial, Helvetica, sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('RED TONE (Δ_−)', 119, cy - 84);
  ctx.font = '600 13px Arial, Helvetica, sans-serif'; ctx.fillText('−Ω̄ cooling (G_−)', 119, cy - 62);

  ctx.fillStyle = '#dbeafe'; ctx.strokeStyle = '#0284c7'; ctx.lineWidth = 3;
  ctx.fillRect(42, cy + 46, 155, 68); ctx.strokeRect(42, cy + 46, 155, 68);
  ctx.fillStyle = '#0f172a'; ctx.font = '700 15px Arial, Helvetica, sans-serif';
  ctx.fillText('BLUE TONE (Δ_+)', 119, cy + 77);
  ctx.font = '600 13px Arial, Helvetica, sans-serif'; ctx.fillText(`+Ω̄ squeezing (G_+/G_−=${info.ratio || '0.45'})`, 119, cy + 99);

  // Combiner PBS
  ctx.fillStyle = '#e0f2fe'; ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 3;
  ctx.fillRect(245, cy - 26, 52, 52); ctx.strokeRect(245, cy - 26, 52, 52);
  ctx.fillStyle = '#0f172a'; ctx.font = '700 14px Arial, Helvetica, sans-serif';
  ctx.fillText('PBS', 271, cy + 5);

  // Beams
  ctx.strokeStyle = '#dc2626'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(197, cy - 81); ctx.lineTo(271, cy - 81); ctx.lineTo(271, cy - 26); ctx.stroke();
  ctx.strokeStyle = '#0284c7'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(197, cy + 80); ctx.lineTo(271, cy + 80); ctx.lineTo(271, cy + 26); ctx.stroke();
  ctx.strokeStyle = '#9333ea'; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.moveTo(297, cy); ctx.lineTo(480, cy); ctx.stroke();

  // UHV Cavity + Entangled Bead
  ctx.save();
  ctx.strokeStyle = '#64748b'; ctx.lineWidth = 3; ctx.setLineDash([10, 7]);
  ctx.strokeRect(360, 185, 290, 290);
  ctx.restore();
  ctx.fillStyle = '#334155'; ctx.font = '700 15px Arial, Helvetica, sans-serif';
  ctx.fillText(`CAVITY (C = ${info.C || '8.0'}) · BOGOLIUBOV COOLING`, 505, 212);

  // Entangled squeezing ellipse
  ctx.save();
  ctx.translate(505, cy); ctx.rotate(-Math.PI / 4);
  ctx.fillStyle = info.entangled ? 'rgba(16, 185, 129, 0.25)' : 'rgba(148, 163, 184, 0.25)';
  ctx.strokeStyle = info.entangled ? '#059669' : '#64748b';
  ctx.lineWidth = 3;
  ctx.beginPath(); ctx.ellipse(0, 0, 58, 22, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.restore();
  ctx.fillStyle = '#0f172a'; ctx.font = '700 14px Arial, Helvetica, sans-serif';
  ctx.fillText(`E_N = ${info.E_N || '0.00'} · ν̃_− = ${info.nu || '1.00'}`, 505, cy + 68);

  // Right status box
  ctx.fillStyle = info.entangled ? '#dcfce7' : '#f1f5f9';
  ctx.strokeStyle = info.entangled ? '#15803d' : '#475569';
  ctx.lineWidth = 3;
  ctx.fillRect(700, cy - 46, 260, 92); ctx.strokeRect(700, cy - 46, 260, 92);
  ctx.fillStyle = '#0f172a'; ctx.font = '700 16px Arial, Helvetica, sans-serif';
  ctx.fillText('TWO-MODE GAUSSIAN STATE', 830, cy - 12);
  ctx.font = '700 15px Arial, Helvetica, sans-serif';
  ctx.fillStyle = info.entangled ? '#059669' : '#475569';
  ctx.fillText(info.status || 'ENTANGLED', 830, cy + 20);

  ctx.fillStyle = '#475569'; ctx.font = '600 15px Arial, Helvetica, sans-serif'; ctx.textAlign = 'left';
  ctx.fillText('levisim · Two-Tone Coherent-Scattering Entanglement (Deplano 2025 / RWA Lyapunov)', 48, 594);
}

export class TwoToneEntanglementScene {
  constructor(container, tooltipEl, callbacks) {
    this.container = container;
    this.callbacks = callbacks || {};

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.14;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x101827);
    this.scene.fog = new THREE.Fog(0x101827, 20, 52);
    this.scene.environment = buildDarkroomEnvironment(this.renderer);
    this.scene.environmentIntensity = 1.05;

    this.camera = new THREE.PerspectiveCamera(34, container.clientWidth / container.clientHeight, 0.1, 100);
    this.camera.position.set(...TWO_TONE_BOOKMARKS.bench.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...TWO_TONE_BOOKMARKS.bench.target);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 2.0;
    this.controls.maxDistance = 25;
    this.controls.update();

    this.diegetic = new DiegeticController(this.camera, this.renderer.domElement, this.controls, tooltipEl);
    this.mats = createOpticsMaterials(3.8, 2.4);

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(container.clientWidth, container.clientHeight), 0.25, 0.42, 1.05);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.currentParams = null;
    this.currentTelemetry = null;
    this.clock = new THREE.Clock();

    this._buildLights();
    this.backdrop = buildDarkroomBackdrop(this.scene);
    this._buildBenchEquipment();
    this._bindDiegeticControls();

    window.addEventListener('resize', () => this.resize());
    this._animate();
  }

  _buildLights() {
    const key = new THREE.DirectionalLight(0xfff8f2, 1.55);
    key.position.set(7, 13, 9);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 2; key.shadow.camera.far = 36;
    const d = 11;
    key.shadow.camera.left = -d; key.shadow.camera.right = d;
    key.shadow.camera.top = d; key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0004;
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0xa5c8ff, 0.72);
    fill.position.set(-10, 7, 5);
    this.scene.add(fill);

    const hemi = new THREE.HemisphereLight(0x6488b8, 0x1a2232, 0.62);
    this.scene.add(hemi);

    const rim = new THREE.DirectionalLight(0xdbeafe, 1.25);
    rim.position.set(-4, 8, -11);
    this.scene.add(rim);

    this.entGlow = new THREE.PointLight(0x34d399, 2.6, 5.8, 2.0);
    this.entGlow.position.set(CAV_X, CAV_Y, CAV_Z);
    this.scene.add(this.entGlow);

    this._themeLights = { key, fill, hemi };
  }

  _buildBenchEquipment() {
    this.scene.add(createOpticalTable(this.mats, 17.6, 10.8, 0.56));

    // UHV Sapphire Vacuum Chamber
    this.chamber = createUHVChamber(this.mats, new THREE.Vector3(CAV_X, CAV_Y, CAV_Z), {
      radius: 2.25, height: 3.15, sidePorts: true, frontBezel: true,
    });
    this.scene.add(this.chamber);

    // Curved fused-silica HR cavity mirrors along X
    [-1, 1].forEach(side => {
      const mGrp = new THREE.Group();
      mGrp.position.set(CAV_X + side * 2.75, CAV_Y, CAV_Z);
      const glass = new THREE.Mesh(new THREE.CylinderGeometry(0.68, 0.68, 0.40, 48), this.mats.fusedSilica);
      glass.rotation.z = Math.PI / 2;
      mGrp.add(glass);
      const piezo = new THREE.Mesh(new THREE.CylinderGeometry(0.76, 0.76, 0.24, 36), this.mats.copper);
      piezo.rotation.z = Math.PI / 2;
      piezo.position.x = side * 0.26;
      mGrp.add(piezo);
      this.scene.add(mGrp);
      this.scene.add(createPostAssembly(this.mats, CAV_X + side * 2.75, CAV_Z, CAV_Y - 0.85));
    });

    // Dual-Tone AOM Combiner Stage on Left: Red (Δ_-) + Blue (Δ_+) -> PBS -> Cavity
    const pbsPos = new THREE.Vector3(-5.85, CAV_Y, CAV_Z);
    this.scene.add(createBeamSplitterCube(this.mats, pbsPos, Math.PI / 4, 0.78));
    this.scene.add(createPostAssembly(this.mats, pbsPos.x, pbsPos.z, CAV_Y - 0.48));

    // Red AOM box (back) & Blue AOM box (front — diegetic drag -> G_+/G_- ratio!)
    this.blueAom = new THREE.Group();
    this.blueAom.position.set(-5.85, CAV_Y, CAV_Z + 2.35);
    const bBody = new THREE.Mesh(new RoundedBoxGeometry(0.95, 0.62, 0.95, 3, 0.03), this.mats.anodized);
    this.blueAom.add(bBody);
    const bLed = new THREE.Mesh(new THREE.SphereGeometry(0.05, 12, 12), new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
    bLed.position.set(0.32, 0.12, 0.49);
    this.blueAom.add(bLed);
    this.scene.add(this.blueAom);
    this.scene.add(createPostAssembly(this.mats, this.blueAom.position.x, this.blueAom.position.z, CAV_Y - 0.36));

    // Red-sideband beam, Blue-sideband beam, and combined intracavity two-tone beam
    this.scene.add(createBeamSegment(new THREE.Vector3(-7.6, CAV_Y, CAV_Z), pbsPos, {
      radius: 0.052, opacity: 0.78, outerColor: 0xd90b24, coreColor: 0xff8090,
    }));
    this.blueBeam = createBeamSegment(this.blueAom.position, pbsPos, {
      radius: 0.052, opacity: 0.72, outerColor: 0x0284c7, coreColor: 0x7dd3fc,
    });
    this.scene.add(this.blueBeam);
    this.scene.add(createBeamSegment(new THREE.Vector3(CAV_X - 2.6, CAV_Y, CAV_Z), new THREE.Vector3(CAV_X + 2.6, CAV_Y, CAV_Z), {
      radius: 0.14, opacity: 0.48, outerColor: 0x9333ea, coreColor: 0xe9d5ff,
    }));

    // Trapped nanoparticle + 3D Two-Mode Quantum Squeezing / Entanglement Ellipsoid
    this.beadGroup = new THREE.Group();
    this.beadGroup.position.set(CAV_X, CAV_Y, CAV_Z);
    this.bead = new THREE.Mesh(new THREE.SphereGeometry(0.095, 24, 24), new THREE.MeshBasicMaterial({ color: 0xf8fafc }));
    this.beadGroup.add(this.bead);

    this.squeezeMat = new THREE.MeshPhysicalMaterial({
      color: 0x34d399, emissive: new THREE.Color(0x10b981), emissiveIntensity: 0.75,
      transparent: true, opacity: 0.34, roughness: 0.15, metalness: 0.0, side: THREE.DoubleSide, depthWrite: false,
    });
    this.squeezeEllipsoid = new THREE.Mesh(new THREE.SphereGeometry(0.45, 32, 24), this.squeezeMat);
    this.squeezeEllipsoid.rotation.y = Math.PI / 4;
    this.beadGroup.add(this.squeezeEllipsoid);
    this.scene.add(this.beadGroup);

    // Output detector
    const pdPos = new THREE.Vector3(CAV_X + 4.9, CAV_Y, CAV_Z);
    this.scene.add(createBeamSegment(new THREE.Vector3(CAV_X + 2.95, CAV_Y, CAV_Z), pdPos, {
      radius: 0.048, opacity: 0.65, outerColor: 0xa855f7, coreColor: 0xf3e8ff,
    }));
    this.scene.add(createPhotodetector(this.mats, pdPos, -Math.PI / 2));
    this.scene.add(createPostAssembly(this.mats, pdPos.x, pdPos.z, CAV_Y - 0.36));
    this.scene.add(createCoaxCable(this.mats, [
      [pdPos.x + 0.4, CAV_Y, pdPos.z], [3.6, 0.3, -1.2], [2.8, 0.35, -3.5],
    ]));

    // Monitor, 3D Caution Sign, and Clickable Schematic Sticker
    this.monitor = new SpectrumMonitor(this.mats, {
      position: new THREE.Vector3(2.45, 2.82, -3.75),
      rotationY: -0.18, width: 4.85, height: 3.12, theme: 'rf',
    });
    this.scene.add(this.monitor.group);

    this.warningSign = createWarningSign(this.mats, new THREE.Vector3(-4.55, 0, -3.25), 0.28);
    this.scene.add(this.warningSign);

    this.benchSticker = createBenchSticker(this.mats, {
      position: new THREE.Vector3(-4.85, 0.012, 3.65),
      width: 3.10, depth: 1.94,
      title: 'TWO-TONE ENTANGLEMENT · BENCH LAYOUT',
      drawSchematic: drawTwoToneSchematic,
    });
    this.scene.add(this.benchSticker);
  }

  _bindDiegeticControls() {
    const addRing = (parent, radius, rot = [0, 0, 0], offset = [0, 0, 0]) => {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(radius, 0.032, 12, 40), this.mats.hoverHighlight);
      ring.rotation.set(...rot);
      ring.position.set(...offset);
      parent.add(ring);
      return ring;
    };

    this.diegetic.register({
      object: this.blueAom,
      highlightRing: addRing(this.blueAom, 0.56, [Math.PI / 2, 0, 0]),
      title: 'Blue-Sideband AOM (G_+ / G_−)',
      hint: 'Drag left/right to sweep two-tone ratio G_+ / G_−',
      getValue: () => this.currentParams ? `G_+ / G_− = ${this.currentParams.ratio.toFixed(2)}` : '',
      onDrag: (dx) => this.callbacks.onDeltaParam && this.callbacks.onDeltaParam('ratio', dx * 0.006),
    });

    this.diegetic.register({
      object: this.monitor.group,
      title: 'In-Game Entanglement Analyzer',
      hint: 'Click to zoom camera onto monitor screen',
      getValue: () => this.monitor.powerOn ? 'Monitor ON' : 'Monitor STANDBY',
      onClick: () => this.flyToBookmark('monitor'),
    });

    this.diegetic.register({
      object: this.benchSticker,
      title: 'Two-Tone Entanglement Schematic',
      hint: 'Click to expand diagrammatic layout',
      getValue: () => this.currentTelemetry ? `E_N = ${this.currentTelemetry.E_N.toFixed(3)}` : 'Two-Tone',
      onClick: () => this.callbacks.onOpenSchematic && this.callbacks.onOpenSchematic(),
    });
  }

  flyToBookmark(key) {
    const bm = TWO_TONE_BOOKMARKS[key];
    if (bm) this.diegetic.flyTo(bm.pos, bm.target, 680);
  }

  setChamberMode(mode) { this.chamber.userData.setMode(mode); }

  syncVisuals(params, telemetry) {
    this.currentParams = params;
    this.currentTelemetry = telemetry;
    if (this.benchSticker && this.benchSticker.userData.redraw) {
      this.benchSticker.userData.redraw({
        ratio: params.ratio.toFixed(2),
        C: telemetry.cooperativity.toFixed(1),
        E_N: telemetry.E_N.toFixed(3),
        nu: telemetry.nu_tilde.toFixed(3),
        entangled: telemetry.is_entangled,
        status: !telemetry.stable ? 'UNSTABLE (G+ >= G-)' : (telemetry.is_entangled ? 'ENTANGLED (E_N > 0)' : 'SEPARABLE (E_N = 0)'),
      });
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const t = this.clock.getElapsedTime();
    this.controls.update();
    this.diegetic.update();

    if (this.currentTelemetry && this.currentParams) {
      const tel = this.currentTelemetry;
      const stable = tel.stable;
      const ent = tel.is_entangled;
      // Visualize two-mode squeezing ratio on 3D ellipsoid
      const squeeze = stable ? Math.min(2.6, 1.0 + 1.8 * tel.E_N) : 2.2;
      this.squeezeEllipsoid.scale.set(squeeze, 0.72, 1.0 / squeeze);
      this.squeezeEllipsoid.rotation.y = Math.PI / 4 + t * 0.45;

      if (!stable) {
        const pulse = 0.5 + 0.5 * Math.sin(t * 7.5);
        this.squeezeMat.color.setHex(0xef4444);
        this.squeezeMat.emissive.setHex(0xff2233);
        this.squeezeMat.opacity = 0.25 + 0.35 * pulse;
        this.entGlow.color.setHex(0xff2233);
      } else if (ent) {
        this.squeezeMat.color.setHex(0x34d399);
        this.squeezeMat.emissive.setHex(0x10b981);
        this.squeezeMat.opacity = 0.38;
        this.entGlow.color.setHex(0x34d399);
      } else {
        this.squeezeMat.color.setHex(0x94a3b8);
        this.squeezeMat.emissive.setHex(0x475569);
        this.squeezeMat.opacity = 0.22;
        this.entGlow.color.setHex(0x38bdf8);
      }

      if (this.warningSign) {
        const msg = stable
          ? (ent ? `ENTANGLED · E_N = ${tel.E_N.toFixed(3)}` : `Stable · Separable (E_N = 0)`)
          : `PARAMETRIC INSTABILITY (G_+ / G_− = ${this.currentParams.ratio.toFixed(2)})`;
        this.warningSign.userData.setWarning(!stable, msg, t);
      }
    }

    this.composer.render();
  }

  resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
  }
}
