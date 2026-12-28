/**
 * Photorealistic Three.js Quantum Optics Lab scene for the Quadrupole Paul Trap
 * (levisim.physics.fields.electric.PaulTrap — Linear & 3D Ring/Endcap geometries).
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
import { drawPaulSchematic } from '../shared/schematics.js';
import { DiegeticController } from '../shared/diegetic_ux.js';
import { paulInstability } from './paul_physics.js';

export const PAUL_BOOKMARKS = {
  // framed so that the front edge of the table, with the schematic sticker, is in view
  bench:   { pos: [0.69, 9.94, 22.4],  target: [0.40, 1.75, -0.80] },
  focus:   { pos: [-0.85, 2.55, 4.75], target: [-1.45, 1.85, 0.85] },
  monitor: { pos: [1.25, 4.58, 5.45], target: [2.45, 3.62, -4.30] },
};

const TRAP_X = -1.45;
const TRAP_Y = 1.85;
const TRAP_Z = 0.85;

export class PaulTrapScene {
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
    this.camera.position.set(...PAUL_BOOKMARKS.bench.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...PAUL_BOOKMARKS.bench.target);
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
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(container.clientWidth, container.clientHeight), 0.24, 0.42, 1.05);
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

    this.trapGlow = new THREE.PointLight(0x38bdf8, 2.4, 5.5, 2.0);
    this.trapGlow.position.set(TRAP_X, TRAP_Y, TRAP_Z);
    this.scene.add(this.trapGlow);

    this._themeLights = { key, fill, hemi };
  }

  _buildBenchEquipment() {
    this.scene.add(createOpticalTable(this.mats, 17.6, 10.8, 0.56));

    // UHV Sapphire Vacuum Chamber
    this.chamber = createUHVChamber(this.mats, new THREE.Vector3(TRAP_X, TRAP_Y, TRAP_Z), {
      radius: 2.25, height: 3.15, sidePorts: true, frontBezel: true,
    });
    this.scene.add(this.chamber);

    // Ceramic insulator material
    const ceramicMat = new THREE.MeshStandardMaterial({ color: 0xe8e4dc, roughness: 0.42, metalness: 0.05 });

    // Linear Quadrupole Electrode Assembly (4 gold-plated RF rods + 2 DC endcaps)
    this.linearGroup = new THREE.Group();
    this.linearGroup.position.set(TRAP_X, TRAP_Y, TRAP_Z);
    const rodR = 0.14, rodLen = 2.15, rOff = 0.52;
    [[1, 1], [1, -1], [-1, 1], [-1, -1]].forEach(([sy, sz]) => {
      const rod = new THREE.Mesh(new THREE.CylinderGeometry(rodR, rodR, rodLen, 24), this.mats.brass);
      rod.rotation.z = Math.PI / 2;
      rod.position.set(0, sy * rOff, sz * rOff);
      rod.castShadow = true;
      this.linearGroup.add(rod);
    });
    // Ceramic end collars + DC endcaps
    [-1.12, 1.12].forEach(sx => {
      const collar = new THREE.Mesh(new THREE.TorusGeometry(0.74, 0.08, 16, 36), ceramicMat);
      collar.rotation.y = Math.PI / 2;
      collar.position.x = sx;
      this.linearGroup.add(collar);
      const endcap = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.24, 0.34, 24), this.mats.stainless);
      endcap.rotation.z = sx > 0 ? Math.PI / 2 : -Math.PI / 2;
      endcap.position.x = sx * 1.18;
      this.linearGroup.add(endcap);
    });
    this.scene.add(this.linearGroup);

    // 3D Ring / Endcap Paul Trap Assembly
    this.ringGroup = new THREE.Group();
    this.ringGroup.position.set(TRAP_X, TRAP_Y, TRAP_Z);
    const ringEl = new THREE.Mesh(new THREE.TorusGeometry(0.68, 0.16, 24, 64), this.mats.brass);
    ringEl.rotation.x = Math.PI / 2;
    this.ringGroup.add(ringEl);
    [-0.64, 0.64].forEach(sy => {
      const cap = new THREE.Mesh(new THREE.ConeGeometry(0.32, 0.38, 28), this.mats.stainless);
      cap.position.y = sy;
      cap.rotation.x = sy > 0 ? Math.PI : 0;
      this.ringGroup.add(cap);
    });
    this.ringGroup.visible = false;
    this.scene.add(this.ringGroup);

    // Charged levitated nanoparticle + warning halo
    this.beadGroup = new THREE.Group();
    this.beadGroup.position.set(TRAP_X, TRAP_Y, TRAP_Z);
    this.beadMat = new THREE.MeshBasicMaterial({ color: 0x7dd3fc });
    this.bead = new THREE.Mesh(new THREE.SphereGeometry(0.085, 24, 24), this.beadMat);
    this.beadGroup.add(this.bead);
    this.warnMat = new THREE.MeshBasicMaterial({
      color: 0xff2233, transparent: true, opacity: 0.0, side: THREE.DoubleSide,
    });
    this.warnRing = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.022, 12, 32), this.warnMat);
    this.beadGroup.add(this.warnRing);
    this.scene.add(this.beadGroup);

    // Illumination imaging laser beam + detector
    // the probe laser stands on the table left of the trap, its aperture where the beam starts
    const beamStart = new THREE.Vector3(TRAP_X - 4.95, TRAP_Y, TRAP_Z);
    this.probeLaser = createLaserHeadAt(this.mats, beamStart, 0, { scale: 0.72, emitColor: 0x38bdf8 });
    this.scene.add(this.probeLaser);
    const beamEnd = new THREE.Vector3(TRAP_X + 4.4, TRAP_Y, TRAP_Z);
    this.scene.add(createBeamSegment(beamStart, beamEnd, {
      radius: 0.042, opacity: 0.55, outerColor: 0x0ea5e9, coreColor: 0xbae6fd,
    }));
    const pdPos = new THREE.Vector3(TRAP_X + 4.5, TRAP_Y, TRAP_Z);
    // aperture (local -Z) facing the probe laser, BNC output on the side, towards the back
    const pd = createPhotodetector(this.mats, pdPos, Math.PI / 2, { name: 'pd', output: 'side' });
    this.scene.add(pd);
    this.scene.add(createPostAssembly(this.mats, pdPos.x, pdPos.z, TRAP_Y - 0.36));

    // HV RF Helical Resonator Box (diegetic drag -> V_rf!)
    this.rfBox = new THREE.Group();
    this.rfBox.position.set(-5.3, 0.85, 0.85);
    const rfBody = new THREE.Mesh(new RoundedBoxGeometry(1.55, 1.55, 1.35, 3, 0.05), this.mats.anodized);
    rfBody.castShadow = true;
    this.rfBox.add(rfBody);
    const coil = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 0.95, 24), this.mats.copper);
    coil.position.set(0, 1.15, 0);
    this.rfBox.add(coil);
    const dial = new THREE.Mesh(new THREE.CylinderGeometry(0.20, 0.22, 0.14, 24), this.mats.brass);
    dial.rotation.x = Math.PI / 2;
    dial.position.set(0.32, 0.12, 0.72);
    this.rfBox.add(dial);
    const rfOut = addJack(this.rfBox, this.mats.stainless, 'rf-resonator:out', [0.55, -0.5, 0.675], [0, 0, 1]);
    this.scene.add(this.rfBox);

    // In-Game Benchtop RF Spectrum Analyzer Monitor
    this.monitor = new SpectrumMonitor(this.mats, {
      position: new THREE.Vector3(2.45, 3.6, -4.30),
      rotationY: -0.18, width: 7.28, height: 4.68, theme: 'rf',
      firstInput: 2,
    });
    this.scene.add(this.monitor.group);

    // Coax cables: the helical resonator's output to the rf feedthrough on the chamber's bottom
    // flange, and the detector to the analyser, both lying on the table (the latter from the side of
    // the detector, clear of the robot guide's spot to its right)
    const R = restY();
    const rfFeed = addChamberFeedthrough(this.mats, this.chamber, 'chamber:rf', 2.566);
    this.scene.add(createCable(this.mats, rfOut, rfFeed, { via: [...dropFrom(rfOut, 0), [-4.25, R, 2.45]] }));
    const in1 = this.monitor.inputs[0];
    this.scene.add(createCable(this.mats, pd.userData.out, in1, {
      via: [...dropFrom(pd.userData.out, 0, { reach: 0.1 }), [3.6, R, -2.4], ...dropFrom(in1, 0).reverse()],
    }));

    // 3D Caution Sign + Clickable Table Schematic Sticker
    // schematic sticker at the front of the table, right of the experiment; warning sign just behind it
    const props = frontRightPropLayout(10.8);
    this.warningSign = createWarningSign(this.mats, props.sign.position, props.sign.rotationY);
    this.scene.add(this.warningSign);

    this.benchSticker = createBenchSticker(this.mats, {
      ...props.sticker,
      title: 'QUADRUPOLE PAUL TRAP',
      drawSchematic: drawPaulSchematic,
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
      object: this.rfBox,
      highlightRing: addRing(this.rfBox, 0.32, [0, 0, 0], [0.32, 0.12, 0.78]),
      title: 'HV RF Helical Resonator (V_rf)',
      hint: 'Drag left/right to sweep RF voltage amplitude V_rf',
      getValue: () => this.currentParams ? `V_rf = ${this.currentParams.V_rf.toFixed(0)} V` : '',
      onDrag: (dx) => this.callbacks.onDeltaParam && this.callbacks.onDeltaParam('V_rf', dx * 4.0),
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
      title: 'Paul Trap Schematic',
      hint: 'Click to expand diagrammatic layout',
      getValue: () => this.currentParams ? `${this.currentParams.trap_type.toUpperCase()} Paul Trap` : 'Paul Trap',
      onClick: () => this.callbacks.onOpenSchematic && this.callbacks.onOpenSchematic(),
    });
  }

  flyToBookmark(key) {
    const bm = PAUL_BOOKMARKS[key];
    if (bm) this.diegetic.flyTo(bm.pos, bm.target, 680);
  }

  setChamberMode(mode) { this.chamber.userData.setMode(mode); }

  syncVisuals(params, telemetry) {
    this.currentParams = params;
    this.currentTelemetry = telemetry;
    this.instability = paulInstability(telemetry);
    const isRing = params.trap_type === 'ring';
    this.linearGroup.visible = !isRing;
    this.ringGroup.visible = isRing;

    const logP = Math.log10(Math.max(1e-10, params.pressure_mbar));
    this.chamber.userData.gaugeNeedle.rotation.z = ((logP + 6.0) / 5.0) * 1.1;

    if (this.benchSticker && this.benchSticker.userData.redraw) {
      this.benchSticker.userData.redraw({
        trap_type: params.trap_type,
        V_rf: `${params.V_rf.toFixed(0)} V`,
        f_rf: `${params.f_rf_kHz.toFixed(1)} kHz`,
        charge: `${params.charge_e} e`,
        stable: telemetry.is_stable ? 'STABLE' : `UNSTABLE (+${telemetry.max_growth_rate.toFixed(0)}/s)`,
      });
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const t = this.clock.update().getElapsed();
    this.controls.update();
    this.diegetic.update();

    if (this.currentTelemetry) {
      const tel = this.currentTelemetry;
      const stable = tel.is_stable;
      const amp = stable ? 0.08 : 0.24;
      const qx = Math.abs(tel.q[0]);
      // Secular + RF micromotion superposition
      const xOff = amp * Math.sin(t * 4.5) * (1 + 0.45 * qx * Math.cos(t * 28.0));
      const yOff = amp * Math.cos(t * 5.2) * (1 + 0.45 * Math.abs(tel.q[1]) * Math.cos(t * 28.0));
      const zOff = amp * 0.7 * Math.sin(t * 2.4);
      // the axis z lies along the rods of the linear trap, and is the vertical axis of the ring trap
      if (this.ringGroup.visible) this.bead.position.set(xOff, zOff, yOff);
      else this.bead.position.set(zOff, yOff, xOff);

      if (!stable) {
        const pulse = 0.45 + 0.45 * Math.sin(t * 7.5);
        this.warnMat.opacity = pulse;
        this.warnRing.scale.setScalar(1.0 + 0.22 * pulse);
        this.beadMat.color.setHex(0xff3344);
        this.trapGlow.color.setHex(0xff2233);
      } else {
        this.warnMat.opacity = 0.0;
        this.beadMat.color.setHex(0x7dd3fc);
        this.trapGlow.color.setHex(0x38bdf8);
      }

      if (this.warningSign) {
        const msg = stable
          ? `Mathieu OK · q_x=${tel.q[0].toFixed(2)}, a_x=${tel.a[0].toFixed(3)}`
          : `MATHIEU UNSTABLE ALONG ${this.instability.axes} (+${tel.max_growth_rate.toFixed(0)} /s)`;
        this.warningSign.userData.setWarning(!stable, msg, t, stable ? '' : this.instability.advice);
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
