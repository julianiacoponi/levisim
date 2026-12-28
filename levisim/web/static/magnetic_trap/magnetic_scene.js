/**
 * Photorealistic Three.js Quantum Optics Lab scene for the Diamagnetic Levitation Trap
 * (levisim.physics.fields.magnetic.MagneticTrap — 4-pole NdFeB quadrupole magnet array).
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
  labPixelRatio,
} from '../shared/optics_materials.js';
import {
  createBeamSegment,
  createLaserHeadAt,
  createBenchSticker,
  createOpticalTable,
  createPhotodetector,
  createPostAssembly,
  createUHVChamber,
  addChamberFeedthrough,
  createWarningSign,
  frontRightPropLayout,
} from '../shared/optics_bench.js';
import { SpectrumMonitor } from '../shared/monitor_screen.js';
import { addJack, createCable, dropFrom, restY } from '../shared/cables.js';
import { drawMagneticSchematic } from '../shared/schematics.js';
import { DiegeticController } from '../shared/diegetic_ux.js';
import { levitationProblem } from './magnetic_physics.js';

export const MAGNETIC_BOOKMARKS = {
  // framed so that the front edge of the table, with the schematic sticker, is in view
  bench:   { pos: [0.69, 9.94, 22.4],   target: [0.40, 1.75, -0.80] },
  focus:   { pos: [-0.85, 2.55, 4.75], target: [-1.45, 1.85, 0.85] },
  monitor: { pos: [1.25, 4.58, 5.45], target: [2.45, 3.62, -4.30] },
};

const TRAP_X = -1.45;
const TRAP_Y = 1.85;
const TRAP_Z = 0.85;

export class MagneticTrapScene {
  constructor(container, tooltipEl, callbacks) {
    this.container = container;
    this.callbacks = callbacks || {};

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(labPixelRatio(container));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.14;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x101827);
    this.scene.fog = new THREE.Fog(0x101827, 20, 52);
    this.scene.environment = buildDarkroomEnvironment(this.renderer);
    this.scene.environmentIntensity = 1.05;

    this.camera = new THREE.PerspectiveCamera(34, container.clientWidth / container.clientHeight, 0.1, 100);
    this.camera.position.set(...MAGNETIC_BOOKMARKS.bench.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...MAGNETIC_BOOKMARKS.bench.target);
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
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(container.clientWidth, container.clientHeight), 0.22, 0.42, 1.05);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.currentParams = null;
    this.currentTelemetry = null;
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

    this.trapGlow = new THREE.PointLight(0x10b981, 2.2, 5.2, 2.0);
    this.trapGlow.position.set(TRAP_X, TRAP_Y, TRAP_Z);
    this.scene.add(this.trapGlow);

    this._themeLights = { key, fill, hemi };
  }

  _buildBenchEquipment() {
    this.scene.add(createOpticalTable(this.mats, 17.6, 10.8, 0.56));

    this.chamber = createUHVChamber(this.mats, new THREE.Vector3(TRAP_X, TRAP_Y, TRAP_Z), {
      radius: 2.25, height: 3.15, sidePorts: true, frontBezel: true,
    });
    this.scene.add(this.chamber);

    // 4-Pole NdFeB Quadrupole Magnet Array (chrome-plated cuboids + N/S pole accent bands)
    this.magnetGroup = new THREE.Group();
    this.magnetGroup.position.set(TRAP_X, TRAP_Y, TRAP_Z);
    const northMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.35, metalness: 0.4 });
    const southMat = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.35, metalness: 0.4 });

    const makePole = (pos, size, poleMat) => {
      const grp = new THREE.Group();
      grp.position.set(...pos);
      const body = new THREE.Mesh(new RoundedBoxGeometry(...size, 3, 0.04), this.mats.stainless);
      body.castShadow = true;
      grp.add(body);
      const band = new THREE.Mesh(new THREE.BoxGeometry(size[0] * 1.02, 0.07, size[2] * 1.02), poleMat);
      grp.add(band);
      return grp;
    };

    // Upper & lower N poles + left & right S poles (forming quadrupole saddle at center)
    this.poleTop = makePole([0, 0.72, 0], [0.76, 0.44, 1.28], northMat);
    this.poleBot = makePole([0, -0.72, 0], [0.76, 0.44, 1.28], northMat);
    this.poleLeft = makePole([-0.92, 0, 0], [0.46, 0.68, 1.28], southMat);
    this.poleRight = makePole([0.92, 0, 0], [0.46, 0.68, 1.28], southMat);
    // The pole pieces are turned by 45° about the probe axis: the four tips then sit on the
    // diagonals, as in the quadrupole-like pole pieces of Hsu et al. (2016) and Slezak et al. (2018),
    // and the probe beam passes through the horizontal gap between them, not through a pole piece.
    this.poleGroup = new THREE.Group();
    this.poleGroup.rotation.z = Math.PI / 4;
    this.poleGroup.add(this.poleTop, this.poleBot, this.poleLeft, this.poleRight);
    this.magnetGroup.add(this.poleGroup);

    // Subtle glowing magnetic field-contour rings
    this.fieldMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8, transparent: true, opacity: 0.24, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    for (let i = 0; i < 3; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.32 + i * 0.14, 0.008, 8, 48), this.fieldMat);
      ring.rotation.x = Math.PI / 2;
      ring.position.y = (i - 1) * 0.16;
      this.magnetGroup.add(ring);
    }
    this.scene.add(this.magnetGroup);

    // Levitated diamagnetic microsphere
    this.beadGroup = new THREE.Group();
    this.beadGroup.position.set(TRAP_X, TRAP_Y, TRAP_Z);
    this.beadMat = new THREE.MeshStandardMaterial({
      color: 0x34d399, emissive: new THREE.Color(0x10b981), emissiveIntensity: 0.9, roughness: 0.25, metalness: 0.35,
    });
    this.bead = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 24), this.beadMat);
    this.beadGroup.add(this.bead);
    this.scene.add(this.beadGroup);

    // Weak probe beam + shadow detector
    // the probe laser stands on the table left of the trap, its aperture where the beam starts
    const bA = new THREE.Vector3(TRAP_X - 4.95, TRAP_Y, TRAP_Z);
    this.probeLaser = createLaserHeadAt(this.mats, bA, 0, { scale: 0.72, emitColor: 0x34d399 });
    this.scene.add(this.probeLaser);
    const bB = new THREE.Vector3(TRAP_X + 4.4, TRAP_Y, TRAP_Z);
    this.scene.add(createBeamSegment(bA, bB, { radius: 0.036, opacity: 0.45, outerColor: 0x10b981, coreColor: 0xa7f3d0 }));
    const pdPos = new THREE.Vector3(TRAP_X + 4.5, TRAP_Y, TRAP_Z);
    // aperture (local -Z) facing the probe laser, BNC output on the side, towards the back
    const pd = createPhotodetector(this.mats, pdPos, Math.PI / 2, { name: 'pd', output: 'side' });
    this.scene.add(pd);
    this.scene.add(createPostAssembly(this.mats, pdPos.x, pdPos.z, TRAP_Y - 0.36));

    // Current / Magnet-Gap Micrometer Controller Box on left (diegetic drag -> b' gradient!)
    this.gradBox = new THREE.Group();
    this.gradBox.position.set(-5.3, 0.72, 0.85);
    const gBody = new THREE.Mesh(new RoundedBoxGeometry(1.5, 1.35, 1.25, 3, 0.04), this.mats.anodized);
    gBody.castShadow = true;
    this.gradBox.add(gBody);
    const knob = new THREE.Mesh(new THREE.CylinderGeometry(0.20, 0.22, 0.16, 24), this.mats.brass);
    knob.rotation.x = Math.PI / 2;
    knob.position.set(0.28, 0.10, 0.68);
    this.gradBox.add(knob);
    const gapOut = addJack(this.gradBox, this.mats.stainless, 'gap-controller:out', [0.5, -0.45, 0.625], [0, 0, 1]);
    this.scene.add(this.gradBox);

    // In-Game Monitor, Caution Sign, and Clickable Schematic Sticker
    this.monitor = new SpectrumMonitor(this.mats, {
      position: new THREE.Vector3(2.45, 3.6, -4.30),
      rotationY: -0.18, width: 7.28, height: 4.68, theme: 'rf',
      firstInput: 5,
    });
    this.scene.add(this.monitor.group);

    // Cables: the controller to the gap actuator (through a feedthrough on the chamber's bottom
    // flange), and the detector to the analyser, both lying on the table (the latter from the side of
    // the detector, clear of the robot guide's spot to its right)
    const R = restY();
    const gapFeed = addChamberFeedthrough(this.mats, this.chamber, 'chamber:gap-drive', 2.566);
    this.scene.add(createCable(this.mats, gapOut, gapFeed, { via: [...dropFrom(gapOut, 0), [-4.25, R, 2.45]] }));
    const in1 = this.monitor.inputs[0];
    this.scene.add(createCable(this.mats, pd.userData.out, in1, {
      via: [...dropFrom(pd.userData.out, 0, { reach: 0.1 }), [3.45, R, -2.4], ...dropFrom(in1, 0).reverse()],
    }));

    // schematic sticker at the front of the table, right of the experiment; warning sign just behind it
    const props = frontRightPropLayout(10.8);
    this.warningSign = createWarningSign(this.mats, props.sign.position, props.sign.rotationY);
    this.scene.add(this.warningSign);

    this.benchSticker = createBenchSticker(this.mats, {
      ...props.sticker,
      title: 'MAGNETO-GRAVITATIONAL TRAP',
      drawSchematic: drawMagneticSchematic,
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
      object: this.gradBox,
      highlightRing: addRing(this.gradBox, 0.30, [0, 0, 0], [0.28, 0.10, 0.74]),
      title: 'Quadrupole Gradient Stage (b\')',
      hint: 'Drag left/right to vary magnetic field gradient b\' (T/m)',
      getValue: () => this.currentParams ? `b' = ${this.currentParams.b_grad_T_m.toFixed(0)} T/m` : '',
      onDrag: (dx) => this.callbacks.onDeltaParam && this.callbacks.onDeltaParam('b_grad_T_m', dx * 4.5),
    });

    this.diegetic.register({
      object: this.chamber.userData.gaugeGroup,
      highlightRing: addRing(this.chamber.userData.gaugeGroup, 0.38, [0, 0, 0], [0, 0.14, 0.08]),
      title: 'UHV Chamber Pressure Gauge',
      hint: 'Drag to adjust vacuum pressure (log mbar)',
      getValue: () => this.currentParams ? `P = ${this.currentParams.pressure_mbar.toExponential(1)} mbar` : '',
      onDrag: (dx) => this.callbacks.onDeltaLogPressure && this.callbacks.onDeltaLogPressure(dx * 0.025),
    });

    this.diegetic.register({
      object: this.monitor.screenMesh,   // only the screen is clickable, not the stand
      title: 'Spectrum analyser',
      hint: 'Click a tab to switch plots, or the screen to open the plots in a window',
      getValue: () => this.monitor.powerOn ? 'Monitor ON' : 'Monitor STANDBY',
      onClick: (hit) => { if (!this.monitor.handleClick(hit)) this.flyToBookmark('monitor'); },
    });

    this.diegetic.register({
      object: this.benchSticker,
      title: 'Magnetic Trap Schematic',
      hint: 'Click to expand diagrammatic layout',
      getValue: () => this.currentTelemetry ? this.currentTelemetry.material_name : 'Magnetic Trap',
      onClick: () => this.callbacks.onOpenSchematic && this.callbacks.onOpenSchematic(),
    });
  }

  flyToBookmark(key) {
    const bm = MAGNETIC_BOOKMARKS[key];
    if (bm) this.diegetic.flyTo(bm.pos, bm.target, 680);
  }

  setChamberMode(mode) { this.chamber.userData.setMode(mode); }

  syncVisuals(params, telemetry) {
    this.currentParams = params;
    this.currentTelemetry = telemetry;
    this.problem = levitationProblem(params, telemetry);

    // Scale pole gap visually
    const gapScale = 0.56 + 0.22 * params.gap_mm;
    this.poleTop.position.y = gapScale;
    this.poleBot.position.y = -gapScale;
    this.poleLeft.position.x = -(gapScale + 0.18);
    this.poleRight.position.x = +(gapScale + 0.18);

    const logP = Math.log10(Math.max(1e-10, params.pressure_mbar));
    this.chamber.userData.gaugeNeedle.rotation.z = ((logP + 6.0) / 5.0) * 1.1;

    if (this.benchSticker && this.benchSticker.userData.redraw) {
      this.benchSticker.userData.redraw({
        material: telemetry.material_name,
        grad: `${params.b_grad_T_m.toFixed(0)} T/m`,
        yeq: `${Math.abs(telemetry.y_eq_um).toFixed(1)} μm`,
        margin: telemetry.levitation_margin === null ? 'no weight' : `${telemetry.levitation_margin.toFixed(2)}×`,
        status: this.problem ? this.problem.state : 'LEVITATED',
      });
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const t = this.clock.update().getElapsed();
    this.controls.update();
    this.diegetic.update();

    if (this.currentTelemetry && this.currentParams) {
      const tel = this.currentTelemetry;
      const lev = tel.is_levitated;
      const dGapUm = this.currentParams.gap_mm * 1000.0;
      const normSag = Math.max(-0.92, Math.min(0.0, tel.y_eq_um / dGapUm));
      const yVisual = lev ? normSag * 0.42 : -0.44;
      const osc = lev ? 0.032 : 0.004;
      this.bead.position.set(
        osc * Math.sin(t * 2.8),
        yVisual + osc * 1.3 * Math.cos(t * 5.2),
        osc * Math.cos(t * 2.5)
      );
      this.beadMat.emissive.setHex(lev ? 0x10b981 : 0xef4444);
      this.trapGlow.color.setHex(lev ? 0x10b981 : 0xef4444);

      if (this.warningSign) {
        const margin = tel.levitation_margin === null ? 'no weight' : `Margin ${tel.levitation_margin.toFixed(2)}×`;
        const { cause, advice } = this.problem || { cause: `Levitated · ${margin}`, advice: '' };
        this.warningSign.userData.setWarning(Boolean(this.problem), cause, t, advice);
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
