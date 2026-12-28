/**
 * Photorealistic Three.js Optical Bench scene for the Structured Dark Focus Tweezer (DFT)
 * reproducing the setup of F. Almeida et al., Phys. Rev. Lett. 131, 163601 (2023):
 *   - 780 nm cw laser -> λ/2 + PBS splitting into Trap (SLM -> NA objective) and weak Probe arms
 *   - Live Holoeye SLM phase-mask display & Mode-Monitor CCD (Fig. 1b transverse profile)
 *   - Clove-oil sample cuvette (n_m = 1.53) with 3D volumetric optical bottle beam (dark core + bright shell)
 *   - Trapped SiO2 microsphere + optional passing microdumbbell demonstrating optical shielding (Fig. 2e-h)
 *   - Collection objective (NA=0.4) -> Polarizer -> QPD -> benchtop RF Spectrum Analyzer Monitor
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
  wavelengthToLaserColors,
  labPixelRatio,
} from '../shared/optics_materials.js';
import {
  createBeamSegment,
  createBeamSplitterCube,
  createBenchSticker,
  createKinematicMirror,
  createLaserHead,
  createObjectiveBarrel,
  createOpticalTable,
  createPhotodetector,
  createPostAssembly,
  createWarningSign,
  createWaveplateMount,
  frontRightPropLayout,
} from '../shared/optics_bench.js';
import { SpectrumMonitor } from '../shared/monitor_screen.js';
import { createCable, dropFrom, restY } from '../shared/cables.js';
import { drawDarkFocusSchematic } from '../shared/schematics.js';
import { DiegeticController } from '../shared/diegetic_ux.js';
import { bottleIntensityNorm } from './dark_focus_physics.js';

export const DARK_FOCUS_BOOKMARKS = {
  bench:   { pos: [0.69, 9.94, 22.4],  target: [0.40, 1.75, -0.80] },
  focus:   { pos: [1.05, 2.38, 3.85], target: [0.0, 1.68, 1.15] },
  slm:     { pos: [-5.1, 3.10, 4.95], target: [-3.95, 1.72, 0.25] },
  monitor: { pos: [1.25, 4.58, 5.45], target: [2.45, 3.62, -4.30] },
};

export class DarkFocusTweezerScene {
  constructor(container, tooltipEl, callbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(labPixelRatio(container));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x06090f);
    this.scene.fog = new THREE.Fog(0x06090f, 18, 46);
    this.scene.environment = buildDarkroomEnvironment(this.renderer);
    this.scene.environmentIntensity = 0.84;

    this.camera = new THREE.PerspectiveCamera(
      34,
      container.clientWidth / container.clientHeight,
      0.1,
      100
    );
    this.camera.position.set(...DARK_FOCUS_BOOKMARKS.bench.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...DARK_FOCUS_BOOKMARKS.bench.target);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 2.0;
    this.controls.maxDistance = 42;
    this.controls.update();

    this.diegetic = new DiegeticController(this.camera, this.renderer.domElement, this.controls, tooltipEl);
    this.mats = createOpticsMaterials(3.8, 2.4);

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(container.clientWidth, container.clientHeight),
      0.24, 0.42, 1.05
    );
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.beams = [];
    this.probeBeams = [];
    this.currentParams = null;
    this.currentTelemetry = null;
    this.simPos = { x: 0, y: 0, z: 0 };
    this.dumbbellPhase = 0;
    this.clock = new THREE.Timer();

    this._buildLights();
    this.backdrop = buildDarkroomBackdrop(this.scene);
    this._buildBenchEquipment();
    this._bindDiegeticControls();

    window.addEventListener('resize', () => this.resize());
    if (!document.body?.hasAttribute?.('data-bots')) this._animate();
  }

  _buildLights() {
    const key = new THREE.DirectionalLight(0xfff8f2, 1.55);
    key.position.set(7, 13, 9);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 2;
    key.shadow.camera.far = 36;
    const d = 11;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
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

    this._themeLights = { key, fill, hemi };

    // Localized 780 nm crimson glow inside the sample cuvette
    this.trapGlow = new THREE.PointLight(0xff1e3c, 2.4, 5.2, 2.0);
    this.trapGlow.position.set(0.0, 1.68, 1.15);
    this.scene.add(this.trapGlow);
  }

  _buildModeMonitorTexture() {
    this.modeCanvas = document.createElement('canvas');
    this.modeCanvas.width = 160;
    this.modeCanvas.height = 160;
    this.modeCtx = this.modeCanvas.getContext('2d');
    this.modeTex = new THREE.CanvasTexture(this.modeCanvas);
    this.modeTex.colorSpace = THREE.SRGBColorSpace;
    return this.modeTex;
  }

  _updateModeMonitorCanvas(params) {
    if (!this.modeCtx) return;
    const ctx = this.modeCtx;
    const S = 160;
    const img = ctx.createImageData(S, S);
    const data = img.data;
    const theta = ((params ? params.phase_deg : 180) * Math.PI) / 180.0;
    const gw = params ? params.gauss_weight : 0.5;
    const wg = Math.sqrt(Math.max(0, gw));
    const wlg = Math.sqrt(Math.max(0, 1 - gw));
    const span = 2.0; // in units of w0

    // Find max for contrast normalization
    let maxI = 1e-6;
    const vals = new Float32Array(S * S);
    for (let j = 0; j < S; j++) {
      const y = ((j / (S - 1)) * 2 - 1) * span;
      for (let i = 0; i < S; i++) {
        const x = ((i / (S - 1)) * 2 - 1) * span;
        const r = Math.hypot(x, y);
        const val = bottleIntensityNorm(r, 0.0, 1.0, 1.0, theta, wg, wlg);
        vals[j * S + i] = val;
        if (val > maxI) maxI = val;
      }
    }
    // Viridis-like colormap (matches Fig. 1b of Almeida et al. 2023!)
    for (let k = 0; k < S * S; k++) {
      const t = Math.min(1, Math.pow(vals[k] / Math.max(maxI, 0.25), 0.72));
      const r = Math.round(255 * Math.min(1, Math.max(0, 0.267 + t * (0.1 + t * 0.65))));
      const g = Math.round(255 * Math.min(1, Math.max(0, 0.005 + t * (0.88 - 0.05 * t))));
      const b = Math.round(255 * Math.min(1, Math.max(0, 0.329 + t * (0.45 - 0.65 * t))));
      data[k * 4 + 0] = r;
      data[k * 4 + 1] = g;
      data[k * 4 + 2] = b;
      data[k * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);

    // Subtle label overlay
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(4, 4, 86, 20);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 11px ui-monospace, Menlo, monospace';
    ctx.fillText(`θ = ${(params ? params.phase_deg : 180).toFixed(0)}°`, 9, 18);
    this.modeTex.needsUpdate = true;
  }

  _buildBenchEquipment() {
    const Y = 1.68;
    const RAIL_Z = 1.15;
    const BACK_Z = -1.65;

    // 1. Optical Breadboard Table
    const table = createOpticalTable(this.mats, 17.2, 10.6, 0.56);
    this.table = table;
    this.scene.add(table);

    // 2. 780 nm CW Laser Head (Toptica DL-pro + BoosTa) firing +X along BACK_Z
    this.laserHead = createLaserHead(this.mats, new THREE.Vector3(-6.2, Y, BACK_Z), 0);
    this.scene.add(this.laserHead);

    // 3. λ/2 Waveplate + PBS1 splitting into Trap arm (+Z to SLM) and Probe arm (+X)
    const wpSplit = createWaveplateMount(this.mats, new THREE.Vector3(-4.55, Y, BACK_Z), 0, this.mats.arLensViolet);
    this.scene.add(wpSplit);
    this.scene.add(createPostAssembly(this.mats, -4.55, BACK_Z, Y - 0.50));

    const pbs1Pos = new THREE.Vector3(-3.55, Y, BACK_Z);
    this.scene.add(createBeamSplitterCube(this.mats, pbs1Pos, Math.PI / 4, 0.78));
    this.scene.add(createPostAssembly(this.mats, pbs1Pos.x, pbs1Pos.z, Y - 0.48));

    // 4. Holoeye Spatial Light Modulator (SLM) on the front-left trapping arm (interactive for phase θ!)
    const slmPos = new THREE.Vector3(-3.55, Y, RAIL_Z);
    this.slmGroup = new THREE.Group();
    this.slmGroup.position.copy(slmPos);
    this.slmGroup.rotation.y = Math.PI * 0.25;
    const slmHousing = new THREE.Mesh(
      new RoundedBoxGeometry(0.95, 0.78, 0.26, 3, 0.03),
      this.mats.anodized
    );
    slmHousing.castShadow = true;
    slmHousing.receiveShadow = true;
    this.slmGroup.add(slmHousing);

    // Active reflective LCOS face with subtle concentric phase rings
    const slmCanvas = document.createElement('canvas');
    slmCanvas.width = 128;
    slmCanvas.height = 128;
    const sctx = slmCanvas.getContext('2d');
    sctx.fillStyle = '#0c1824';
    sctx.fillRect(0, 0, 128, 128);
    for (let r = 56; r >= 6; r -= 8) {
      sctx.strokeStyle = r % 16 === 0 ? '#38bdf8' : '#1e3a5f';
      sctx.lineWidth = 3;
      sctx.beginPath();
      sctx.arc(64, 64, r, 0, Math.PI * 2);
      sctx.stroke();
    }
    const slmTex = new THREE.CanvasTexture(slmCanvas);
    slmTex.colorSpace = THREE.SRGBColorSpace;
    const slmFace = new THREE.Mesh(
      new THREE.PlaneGeometry(0.76, 0.60),
      new THREE.MeshStandardMaterial({
        map: slmTex,
        emissive: 0x0ea5e9,
        emissiveIntensity: 0.42,
        roughness: 0.12,
        metalness: 0.55,
      })
    );
    slmFace.position.z = 0.136;
    this.slmGroup.add(slmFace);
    this.scene.add(this.slmGroup);
    this.scene.add(createPostAssembly(this.mats, slmPos.x, slmPos.z, Y - 0.50));

    // 5. PBS2 / Mode-Monitor Pickoff + Live Mode-Monitor CCD Screen (Fig. 1b!)
    const pbs2Pos = new THREE.Vector3(-2.15, Y, RAIL_Z);
    this.scene.add(createBeamSplitterCube(this.mats, pbs2Pos, -Math.PI / 4, 0.72));
    this.scene.add(createPostAssembly(this.mats, pbs2Pos.x, pbs2Pos.z, Y - 0.48));

    // Mode-monitor screen standing behind PBS2 showing live I(x, y, z=0)
    const modeMonPos = new THREE.Vector3(-2.15, Y + 0.12, -0.35);
    const modeGroup = new THREE.Group();
    modeGroup.position.copy(modeMonPos);
    const modeFrame = new THREE.Mesh(new RoundedBoxGeometry(1.06, 1.06, 0.16, 3, 0.03), this.mats.anodized);
    modeFrame.castShadow = true;
    modeGroup.add(modeFrame);
    const modeScreen = new THREE.Mesh(
      new THREE.PlaneGeometry(0.90, 0.90),
      new THREE.MeshBasicMaterial({ map: this._buildModeMonitorTexture() })
    );
    modeScreen.position.z = 0.086;
    modeGroup.add(modeScreen);
    this.scene.add(modeGroup);
    this.scene.add(createPostAssembly(this.mats, modeMonPos.x, modeMonPos.z, Y - 0.50));

    // 6. Trapping Objective (Olympus UPlanFLN 100x adjustable NA, interactive for NA!)
    this.trapObjGroup = createObjectiveBarrel(this.mats, new THREE.Vector3(-1.02, Y, RAIL_Z), new THREE.Vector3(+1, 0, 0));
    this.scene.add(this.trapObjGroup);
    this.scene.add(createPostAssembly(this.mats, -1.02, RAIL_Z, Y - 0.45));

    // Collection Objective (NA = 0.4) downstream
    this.collObjGroup = createObjectiveBarrel(this.mats, new THREE.Vector3(+1.02, Y, RAIL_Z), new THREE.Vector3(-1, 0, 0));
    this.scene.add(this.collObjGroup);
    this.scene.add(createPostAssembly(this.mats, +1.02, RAIL_Z, Y - 0.45));

    // 7. Clove-Oil Sample Cuvette (center at x=0, y=Y, z=RAIL_Z)
    const focusCenter = new THREE.Vector3(0.0, Y, RAIL_Z);
    this.focusCenter = focusCenter;
    this.cuvetteGroup = new THREE.Group();
    this.cuvetteGroup.position.copy(focusCenter);

    // Outer quartz cuvette frame
    this.cuvetteGlassMat = new THREE.MeshPhysicalMaterial({
      color: 0xfef3c7,
      transparent: true,
      opacity: 0.24,
      roughness: 0.06,
      metalness: 0.0,
      transmission: 0.65,
      ior: 1.53,
      depthWrite: false,
    });
    this.cuvetteShell = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.92, 0.92), this.cuvetteGlassMat);
    this.cuvetteGroup.add(this.cuvetteShell);

    // Brushed aluminum sample stage base & corner posts
    const stageBase = new THREE.Mesh(new RoundedBoxGeometry(1.16, 0.14, 1.16, 3, 0.02), this.mats.anodized);
    stageBase.position.y = -0.53;
    stageBase.castShadow = true;
    stageBase.receiveShadow = true;
    this.cuvetteGroup.add(stageBase);

    const frameEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.93, 0.93, 0.93)),
      new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.42 })
    );
    this.cuvetteFrame = frameEdges;
    this.cuvetteGroup.add(frameEdges);

    // Overhead LED illuminator for CCD imaging (Fig. 1a)
    const ledHousing = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 0.28, 20), this.mats.anodized);
    ledHousing.position.set(0, 0.88, 0);
    this.cuvetteGroup.add(ledHousing);
    const ledBulb = new THREE.Mesh(
      new THREE.SphereGeometry(0.08, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    ledBulb.position.set(0, 0.72, 0);
    this.cuvetteGroup.add(ledBulb);

    this.scene.add(this.cuvetteGroup);
    this.scene.add(createPostAssembly(this.mats, 0.0, RAIL_Z, Y - 0.60));

    // 8. 3D Volumetric Optical Bottle Beam around focusCenter (bright toroidal shell + axial end caps + dark core!)
    this.bottleGroup = new THREE.Group();
    this.bottleGroup.position.copy(focusCenter);

    this.bottleRingMat = new THREE.MeshBasicMaterial({
      color: 0xff2a48,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    // Bright radial ring (in Y-Z plane since beam propagates along +X)
    this.bottleRing = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.065, 20, 48), this.bottleRingMat);
    this.bottleRing.rotation.y = Math.PI / 2;
    this.bottleGroup.add(this.bottleRing);

    // Axial bright end-caps at x = +/- zR_vis (sealing the bottle along the optical axis!)
    this.bottleCapMat = new THREE.MeshBasicMaterial({
      color: 0xff3b56,
      transparent: true,
      opacity: 0.36,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.capLeft = new THREE.Mesh(new THREE.SphereGeometry(0.14, 24, 18), this.bottleCapMat);
    this.capLeft.scale.set(0.55, 1.0, 1.0);
    this.capLeft.position.x = -0.38;
    this.capRight = new THREE.Mesh(new THREE.SphereGeometry(0.14, 24, 18), this.bottleCapMat);
    this.capRight.scale.set(0.55, 1.0, 1.0);
    this.capRight.position.x = +0.38;
    this.bottleGroup.add(this.capLeft, this.capRight);

    // Core fill glow (dim/invisible when θ = 180° dark focus, lights up when θ detuned or pure LG!)
    this.coreGlowMat = new THREE.MeshBasicMaterial({
      color: 0xff4060,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.coreGlow = new THREE.Mesh(new THREE.SphereGeometry(0.16, 20, 20), this.coreGlowMat);
    this.bottleGroup.add(this.coreGlow);
    this.scene.add(this.bottleGroup);

    // 9. Trapped SiO2 Microsphere inside the dark focus
    this.beadMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.068, 32, 32),
      new THREE.MeshStandardMaterial({
        color: 0xf8fafc,
        emissive: 0x38bdf8,
        emissiveIntensity: 1.2,
        roughness: 0.14,
        metalness: 0.1,
      })
    );
    this.beadMesh.position.copy(focusCenter);
    this.scene.add(this.beadMesh);

    // 10. Passing Silica Microdumbbell (Shielding Demo, Fig. 2e-h!)
    this.dumbbellGroup = new THREE.Group();
    const dbMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      emissive: 0xf59e0b,
      emissiveIntensity: 0.55,
      roughness: 0.25,
    });
    const db1 = new THREE.Mesh(new THREE.SphereGeometry(0.048, 20, 20), dbMat);
    const db2 = new THREE.Mesh(new THREE.SphereGeometry(0.048, 20, 20), dbMat);
    db1.position.y = -0.042;
    db2.position.y = +0.042;
    this.dumbbellGroup.add(db1, db2);
    this.dumbbellGroup.position.set(focusCenter.x, focusCenter.y + 0.36, focusCenter.z + 0.32);
    this.scene.add(this.dumbbellGroup);

    // 11. Downstream Detection Arm: Polarizer (filters trap beam) -> QPD (reads weak probe!)
    const polPos = new THREE.Vector3(2.55, Y, RAIL_Z);
    this.polMount = createWaveplateMount(this.mats, polPos, 0, this.mats.arLensEmerald);
    this.scene.add(this.polMount);
    this.scene.add(createPostAssembly(this.mats, polPos.x, polPos.z, Y - 0.50));

    const qpdPos = new THREE.Vector3(4.25, Y, RAIL_Z);
    // aperture (local -Z) facing the collection objective, BNC output on the far side
    this.qpd = createPhotodetector(this.mats, qpdPos, Math.PI / 2, { name: 'qpd' });
    this.scene.add(this.qpd);
    this.scene.add(createPostAssembly(this.mats, qpdPos.x, qpdPos.z, Y - 0.36));

    // Steering mirrors for the auxiliary weak probe beam (horizontal polarization, routing around SLM)
    const mProbe1 = new THREE.Vector3(-0.75, Y, BACK_Z);
    this.scene.add(createKinematicMirror(this.mats, mProbe1, Math.PI * 0.75, 0.36));
    this.scene.add(createPostAssembly(this.mats, mProbe1.x, mProbe1.z, Y - 0.48));

    // 12. Laser Beam Paths (Trapping beam in 780 nm crimson, Probe beam fainter)
    const addBeam = (a, b, r, op, isProbe = false) => {
      const seg = createBeamSegment(a, b, { radius: r, opacity: op });
      this.beams.push(seg);
      if (isProbe) this.probeBeams.push(seg);
      this.scene.add(seg);
    };
    // Laser -> PBS1
    addBeam(new THREE.Vector3(-5.05, Y, BACK_Z), pbs1Pos, 0.056, 0.84);
    // Trap arm: PBS1 -> SLM -> PBS2 -> Trapping Objective
    addBeam(pbs1Pos, slmPos, 0.056, 0.84);
    addBeam(slmPos, new THREE.Vector3(-1.02, Y, RAIL_Z), 0.062, 0.82);
    // Mode-monitor pickoff: PBS2 -> Mode-monitor CCD
    addBeam(pbs2Pos, modeMonPos, 0.042, 0.52);
    // Weak Probe arm: PBS1 -> mProbe1 -> joins before sample -> Collection Objective -> Polarizer -> QPD
    addBeam(pbs1Pos, mProbe1, 0.032, 0.34, true);
    addBeam(mProbe1, new THREE.Vector3(-0.75, Y, RAIL_Z), 0.032, 0.30, true);
    addBeam(new THREE.Vector3(+1.02, Y, RAIL_Z), qpdPos, 0.038, 0.44, true);

    // 13. In-Game Benchtop RF Spectrum Analyzer Monitor
    this.monitor = new SpectrumMonitor(this.mats, {
      position: new THREE.Vector3(2.45, 3.6, -4.30),
      rotationY: -0.18,
      width: 7.28,
      height: 4.68,
      theme: 'rf',
    });
    this.scene.add(this.monitor.group);

    // 14. Coax cable from the QPD to the analyser, lying on the table
    const in1 = this.monitor.inputs[0];
    this.scene.add(createCable(this.mats, this.qpd.userData.out, in1, {
      via: [...dropFrom(this.qpd.userData.out, 0), [5.3, restY(), -1.0], ...dropFrom(in1, 0).reverse()],
    }));

    // 15. Front-Right Stability Warning Sign + Clickable Schematic Sticker
    const props = frontRightPropLayout(10.6, { stickerWidth: 3.2, centreX: 3.0 });
    this.warningSign = createWarningSign(this.mats, props.sign.position, props.sign.rotationY);
    this.scene.add(this.warningSign);

    this.benchSticker = createBenchSticker(this.mats, {
      ...props.sticker,
      title: 'DARK FOCUS TWEEZER (ALMEIDA 2023)',
      drawSchematic: drawDarkFocusSchematic,
    });
    this.scene.add(this.benchSticker);

    this._updateModeMonitorCanvas(null);
  }

  _bindDiegeticControls() {
    const addRing = (parent, radius, rot = [0, 0, 0], offset = [0, 0, 0]) => {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(radius, 0.032, 12, 40), this.mats.hoverHighlight);
      ring.rotation.set(...rot);
      ring.position.set(...offset);
      parent.add(ring);
      return ring;
    };

    // 1. 780 nm Laser Head -> Power P0 (mW)
    this.diegetic.register({
      object: this.laserHead,
      highlightRing: addRing(this.laserHead, 0.34, [Math.PI / 2, 0, 0], [0.88, 0.68, 0.34]),
      title: '780 nm CW Trapping Laser',
      hint: 'Drag left/right to vary trap power P0',
      getValue: () => this.currentParams ? `P0 = ${this.currentParams.power_mW.toFixed(1)} mW` : '',
      onDrag: (dx) => this.callbacks.onDeltaParam('power_mW', dx * 0.25),
    });

    // 2. Holoeye SLM -> Relative Phase θ (degrees)
    this.diegetic.register({
      object: this.slmGroup,
      highlightRing: addRing(this.slmGroup, 0.56, [0, 0, 0], [0, 0, 0.14]),
      title: 'Spatial Light Modulator (SLM)',
      hint: 'Drag to tune Gaussian–LG01 relative phase θ (180° = dark focus)',
      getValue: () => this.currentParams ? `θ = ${this.currentParams.phase_deg.toFixed(0)}°` : '',
      onDrag: (dx) => this.callbacks.onDeltaParam('phase_deg', dx * 0.8),
    });

    // 3. Trapping Objective -> Numerical Aperture NA
    this.diegetic.register({
      object: this.trapObjGroup,
      highlightRing: addRing(this.trapObjGroup, 0.42, [0, Math.PI / 2, 0]),
      title: 'Trapping Objective (Adjustable NA)',
      hint: 'Drag to adjust NA (bottle width W ∝ NA⁻¹, height H ∝ NA⁻²)',
      getValue: () => this.currentParams ? `NA = ${this.currentParams.na.toFixed(2)}` : '',
      onDrag: (dx) => this.callbacks.onDeltaParam('na', dx * 0.0025),
    });

    // 4. Clove-Oil Sample Cuvette -> Medium refractive index n_m
    this.diegetic.register({
      object: this.cuvetteGroup,
      highlightRing: addRing(this.cuvetteGroup, 0.62, [Math.PI / 2, 0, 0]),
      title: 'Sample Cell (Clove Oil / Medium)',
      hint: 'Drag to tune medium index n_m (n_p < n_m required for dark trapping)',
      getValue: () => this.currentParams
        ? `n_m = ${this.currentParams.n_medium.toFixed(2)} (n_p = ${this.currentParams.n_particle.toFixed(2)})`
        : '',
      onDrag: (dx) => this.callbacks.onDeltaParam('n_medium', dx * 0.0012),
    });

    // 5. Monitor -> click to focus / click tabs
    this.diegetic.register({
      object: this.monitor.screenMesh,   // only the screen is clickable, not the stand
      title: 'Spectrum analyser',
      hint: 'Click a tab to switch plots, or the screen to open the plots in a window',
      getValue: () => this.monitor.powerOn ? 'Monitor ON' : 'Monitor STANDBY',
      onClick: (hit) => { if (!this.monitor.handleClick(hit)) this.flyToBookmark('monitor'); },
    });

    // 6. Bench Schematic Sticker -> click to enlarge
    this.diegetic.register({
      object: this.benchSticker,
      title: 'Dark Focus Tweezer Schematic',
      hint: 'Click to open full-size optical bench schematic',
      onClick: () => {
        if (this.callbacks.onOpenSchematic) this.callbacks.onOpenSchematic();
      },
    });
  }

  setChamberMode(mode) {
    if (!this.cuvetteShell) return;
    if (mode === 'open') {
      this.cuvetteShell.visible = false;
      this.cuvetteFrame.visible = false;
    } else if (mode === 'cutaway') {
      this.cuvetteShell.visible = true;
      this.cuvetteGlassMat.opacity = 0.11;
      this.cuvetteFrame.visible = true;
    } else {
      this.cuvetteShell.visible = true;
      this.cuvetteGlassMat.opacity = 0.24;
      this.cuvetteFrame.visible = true;
    }
  }

  flyToBookmark(key) {
    const bm = DARK_FOCUS_BOOKMARKS[key];
    if (!bm) return;
    this.cameraTargetPos = new THREE.Vector3(...bm.pos);
    this.controlsTargetPos = new THREE.Vector3(...bm.target);
    this.flyProgress = 0;
  }

  syncVisuals(params, telemetry) {
    this.currentParams = { ...params };
    this.currentTelemetry = telemetry ? { ...telemetry } : null;

    // Laser color from wavelength (780 nm deep ruby red)
    const { coreHex, glowHex } = wavelengthToLaserColors(params.wavelength_nm || 780);
    const powerScale = Math.min(1.8, Math.max(0.35, Math.sqrt((params.power_mW || 18) / 18)));
    this.beams.forEach((seg) => {
      if (seg.userData && seg.userData.coreMat) {
        seg.userData.coreMat.color.setHex(coreHex);
      }
      if (seg.userData && seg.userData.haloMat) {
        seg.userData.haloMat.color.setHex(glowHex);
      }
    });
    this.trapGlow.color.setHex(glowHex);
    this.trapGlow.intensity = 1.6 * powerScale;

    // Bottle geometry scales visually with w0 (NA^-1) and zR (NA^-2)
    const na = params.na || 0.46;
    const radScale = Math.min(1.45, Math.max(0.55, 0.46 / na));
    const axScale = Math.min(1.65, Math.max(0.45, (0.46 / na) * (0.46 / na)));
    this.bottleRing.scale.set(radScale, radScale, 1.0);
    this.bottleRingMat.color.setHex(glowHex);
    this.bottleRingMat.opacity = Math.min(0.65, 0.34 * powerScale);
    this.bottleCapMat.color.setHex(glowHex);
    this.capLeft.position.x = -0.34 * axScale;
    this.capRight.position.x = +0.34 * axScale;

    // Dark core glow: 0 at dark focus (θ=180°, gw=0.5), bright when core fills in
    const coreRatio = telemetry ? Math.min(1.0, telemetry.dark_core_ratio || 0) : 0;
    this.coreGlowMat.color.setHex(coreHex);
    this.coreGlowMat.opacity = Math.min(0.85, coreRatio * 0.72 * powerScale);

    // Bead emissive status: cool cyan in dark focus, warning red if unstable/lost
    const trapped = telemetry ? Boolean(telemetry.trapped) : true;
    this.beadMesh.material.emissive.setHex(trapped ? 0x38bdf8 : 0xef4444);
    this.beadMesh.material.emissiveIntensity = trapped ? 1.25 : 2.1;

    // Dumbbell shielding visibility
    this.dumbbellGroup.visible = Boolean(params.shielding_demo);

    // Warning sign: lit when the particle is not held in the bottle
    if (this.warningSign && this.warningSign.userData && this.warningSign.userData.setWarning) {
      const msg = telemetry ? telemetry.status : 'TRAP LOST';
      let advice = 'KEEP n_p BELOW n_m, θ NEAR 180° AND THE GAUSSIAN WEIGHT NEAR 0.5';
      if (/TOO LARGE/.test(msg)) advice = 'USE A SMALLER SPHERE OR A LOWER NA';
      else if (/WEAK/.test(msg)) advice = 'RAISE THE POWER, OR BRING θ NEAR 180° AND THE WEIGHT NEAR 0.5';
      this.warningSign.userData.setWarning(!trapped, msg, performance.now() / 1000, advice);
    }

    // Update Mode-Monitor CCD canvas (Fig. 1b)
    this._updateModeMonitorCanvas(params);
  }

  resize() {
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const dt = Math.min(0.05, this.clock.update().getDelta());
    const t = this.clock.getElapsed();

    // Camera bookmark fly-to interpolation
    if (this.cameraTargetPos && this.flyProgress < 1) {
      this.flyProgress = Math.min(1, this.flyProgress + dt * 2.4);
      const ease = 1 - Math.pow(1 - this.flyProgress, 3);
      this.camera.position.lerp(this.cameraTargetPos, ease * 0.25);
      this.controls.target.lerp(this.controlsTargetPos, ease * 0.25);
      if (this.flyProgress >= 1) this.cameraTargetPos = null;
    }

    // Animate trapped microsphere (overdamped anharmonic jitter inside dark focus, or drift out if lost)
    const tel = this.currentTelemetry;
    const trapped = tel ? Boolean(tel.trapped) : true;
    if (trapped) {
      const ampR = tel ? Math.min(0.11, Math.max(0.018, (tel.x_rms_nm / 55.0) * 0.042)) : 0.04;
      const ampZ = tel ? Math.min(0.16, Math.max(0.025, (tel.z_rms_nm / 100.0) * 0.075)) : 0.07;
      // Smooth overdamped-like multi-sine stochastic drift
      const dx = ampZ * (0.6 * Math.sin(t * 2.7) + 0.4 * Math.sin(t * 6.3 + 1.1));
      const dy = ampR * (0.55 * Math.sin(t * 3.9 + 0.4) + 0.45 * Math.cos(t * 8.1));
      const dz = ampR * (0.55 * Math.cos(t * 3.4 + 1.9) + 0.45 * Math.sin(t * 7.4));
      this.beadMesh.position.set(
        this.focusCenter.x + dx,
        this.focusCenter.y + dy,
        this.focusCenter.z + dz
      );
    } else {
      // Expelled outward toward/past the bright barrier
      const expel = 0.26 + 0.08 * Math.sin(t * 2.2);
      this.beadMesh.position.set(
        this.focusCenter.x + 0.14 * Math.sin(t * 1.1),
        this.focusCenter.y + expel * Math.cos(t * 0.9),
        this.focusCenter.z + expel * Math.sin(t * 0.9)
      );
    }

    // Animate passing microdumbbell (Shielding effect, Fig. 2e-h!)
    if (this.dumbbellGroup.visible) {
      this.dumbbellPhase = (this.dumbbellPhase + dt * 0.22) % 1.0;
      const u = this.dumbbellPhase * 2.0 - 1.0; // -1 .. +1
      // Approach along +Z, deflected away in +Y by the repulsive optical bottle barrier!
      const zOff = u * 0.62;
      const deflect = trapped ? (0.28 + 0.18 * Math.exp(-u * u * 5.0)) : (0.14 + 0.06 * Math.abs(u));
      this.dumbbellGroup.position.set(
        this.focusCenter.x + 0.04 * Math.sin(t * 1.7),
        this.focusCenter.y + deflect,
        this.focusCenter.z + zOff
      );
      this.dumbbellGroup.rotation.z = t * 0.65;
      this.dumbbellGroup.rotation.x = Math.sin(t * 0.9) * 0.4;
    }

    this.controls.update();
    this.diegetic.update();
    this.composer.render();
  }
}
