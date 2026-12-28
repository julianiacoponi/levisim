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
  labPixelRatio,
} from '../shared/optics_materials.js';
import {
  createBeamSegment,
  createLaserHeadAt,
  createBeamSplitterCube,
  createBenchSticker,
  createOpticalTable,
  createPhotodetector,
  createPostAssembly,
  createUHVChamber,
  createWarningSign,
  frontRightPropLayout,
} from '../shared/optics_bench.js';
import { SpectrumMonitor } from '../shared/monitor_screen.js';
import { createCable, dropFrom, restY } from '../shared/cables.js';
import { drawTwoToneSchematic } from '../shared/schematics.js';
import { DiegeticController } from '../shared/diegetic_ux.js';
import { twoToneInstability } from './two_tone_physics.js';

export const TWO_TONE_BOOKMARKS = {
  // framed so that the front edge of the table, with the schematic sticker, is in view
  bench:   { pos: [0.69, 9.94, 22.4],   target: [0.40, 1.75, -0.80] },
  focus:   { pos: [-1.05, 2.55, 4.95], target: [-1.55, 1.88, 0.85] },
  monitor: { pos: [1.25, 4.58, 5.45], target: [2.45, 3.62, -4.30] },
};

const CAV_X = -1.55;
// the state of the two modes, in the sign's text and the bubble at the focus (red when unstable)
const ENTANGLED_HEX = 0xa855f7, ENTANGLED_CSS = '#c084fc';
const SEPARABLE_HEX = 0xf97316, SEPARABLE_CSS = '#fb923c';
const CAV_Y = 1.88;
const CAV_Z = 0.85;

export class TwoToneEntanglementScene {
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
    this.camera.position.set(...TWO_TONE_BOOKMARKS.bench.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...TWO_TONE_BOOKMARKS.bench.target);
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
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(container.clientWidth, container.clientHeight), 0.25, 0.42, 1.05);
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

    // The two tones come from two laser heads on the left: the red one straight into the PBS, the
    // blue one into its AOM, which turns it onto the PBS from the front
    const redAperture = new THREE.Vector3(-7.0, CAV_Y, CAV_Z);
    this.redLaser = createLaserHeadAt(this.mats, redAperture, 0, { scale: 0.6, emitColor: 0xff3b52 });
    this.scene.add(this.redLaser);
    const blueAperture = new THREE.Vector3(this.blueAom.position.x - 0.75, CAV_Y, this.blueAom.position.z);
    this.blueLaser = createLaserHeadAt(this.mats, blueAperture, 0, { scale: 0.6, emitColor: 0x38bdf8 });
    this.scene.add(this.blueLaser);
    this.scene.add(createBeamSegment(blueAperture, new THREE.Vector3(this.blueAom.position.x - 0.48, CAV_Y, this.blueAom.position.z), {
      radius: 0.052, opacity: 0.72, outerColor: 0x0284c7, coreColor: 0x7dd3fc,
    }));

    // Red-sideband beam, Blue-sideband beam, and combined intracavity two-tone beam
    this.scene.add(createBeamSegment(redAperture, pbsPos, {
      radius: 0.052, opacity: 0.78, outerColor: 0xd90b24, coreColor: 0xff8090,
    }));
    this.blueBeam = createBeamSegment(this.blueAom.position, pbsPos, {
      radius: 0.052, opacity: 0.72, outerColor: 0x0284c7, coreColor: 0x7dd3fc,
    });
    this.scene.add(this.blueBeam);
    // the two tones leave the PBS together, as one purple beam, into the cavity's input mirror
    this.combinedBeam = createBeamSegment(pbsPos, new THREE.Vector3(CAV_X - 2.98, CAV_Y, CAV_Z), {
      radius: 0.06, opacity: 0.78, outerColor: 0x9333ea, coreColor: 0xe9d5ff,
    });
    this.combinedBeam.name = 'two-tone combined beam';
    this.scene.add(this.combinedBeam);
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
    // aperture (local -Z) facing the cavity output, BNC output on the side, towards the back
    const pd = createPhotodetector(this.mats, pdPos, Math.PI / 2, { name: 'pd', output: 'side' });
    this.scene.add(pd);
    this.scene.add(createPostAssembly(this.mats, pdPos.x, pdPos.z, CAV_Y - 0.36));

    // Monitor, 3D Caution Sign, and Clickable Schematic Sticker
    this.monitor = new SpectrumMonitor(this.mats, {
      position: new THREE.Vector3(2.45, 3.6, -4.30),
      rotationY: -0.18, width: 7.28, height: 4.68, theme: 'rf',
      firstInput: 2,
    });
    this.scene.add(this.monitor.group);

    // Coax cable from the detector to the analyser, lying on the table
    const in1 = this.monitor.inputs[0];
    this.scene.add(createCable(this.mats, pd.userData.out, in1, {
      via: [...dropFrom(pd.userData.out, 0, { reach: 0.1 }), [3.9, restY(), -2.4], ...dropFrom(in1, 0).reverse()],
    }));

    // schematic sticker at the front of the table, right of the experiment; warning sign just behind it
    const props = frontRightPropLayout(10.8);
    this.warningSign = createWarningSign(this.mats, props.sign.position, props.sign.rotationY);
    this.scene.add(this.warningSign);

    this.benchSticker = createBenchSticker(this.mats, {
      ...props.sticker,
      title: 'TWO-TONE ENTANGLEMENT',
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
      object: this.monitor.screenMesh,   // only the screen is clickable, not the stand
      title: 'Entanglement analyser',
      hint: 'Click a tab to switch plots, or the screen to open the plots in a window',
      getValue: () => this.monitor.powerOn ? 'Monitor ON' : 'Monitor STANDBY',
      onClick: (hit) => { if (!this.monitor.handleClick(hit)) this.flyToBookmark('monitor'); },
    });

    this.diegetic.register({
      object: this.benchSticker,
      title: 'Two-Tone Entanglement Schematic',
      hint: 'Click to expand diagrammatic layout',
      getValue: () => this.currentTelemetry ? `E_N = ${this.currentTelemetry.en_floquet.toFixed(3)}` : 'Two-Tone',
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
    this.instability = twoToneInstability(params, telemetry);
    if (this.benchSticker && this.benchSticker.userData.redraw) {
      this.benchSticker.userData.redraw({
        ratio: params.ratio.toFixed(2),
        C: telemetry.cooperativity.toFixed(1),
        E_N: telemetry.en_floquet.toFixed(3),
        nu: telemetry.stable_floquet ? telemetry.nu_tilde_floquet.toFixed(3) : '—',
        entangled: telemetry.is_entangled_floquet,
        status: this.instability ? `UNSTABLE (${this.instability.cause})` : (telemetry.is_entangled_floquet ? 'ENTANGLED (E_N > 0)' : 'SEPARABLE (E_N = 0)'),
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
      const stable = tel.stable_floquet;
      const ent = tel.is_entangled_floquet;
      // Visualize two-mode squeezing ratio on 3D ellipsoid
      const squeeze = stable ? Math.min(2.6, 1.0 + 1.8 * tel.en_floquet) : 2.2;
      this.squeezeEllipsoid.scale.set(squeeze, 0.72, 1.0 / squeeze);
      this.squeezeEllipsoid.rotation.y = Math.PI / 4 + t * 0.45;

      if (!stable) {
        const pulse = 0.5 + 0.5 * Math.sin(t * 7.5);
        this.squeezeMat.color.setHex(0xef4444);
        this.squeezeMat.emissive.setHex(0xff2233);
        this.squeezeMat.opacity = 0.25 + 0.35 * pulse;
        this.entGlow.color.setHex(0xff2233);
      } else if (ent) {
        // entangled: purple, as on the stability sign
        this.squeezeMat.color.setHex(ENTANGLED_HEX);
        this.squeezeMat.emissive.setHex(0x9333ea);
        this.squeezeMat.opacity = 0.4;
        this.entGlow.color.setHex(ENTANGLED_HEX);
      } else {
        // stable but separable: orange
        this.squeezeMat.color.setHex(SEPARABLE_HEX);
        this.squeezeMat.emissive.setHex(0xea580c);
        this.squeezeMat.opacity = 0.32;
        this.entGlow.color.setHex(SEPARABLE_HEX);
      }

      if (this.warningSign) {
        const { ratio, beat_visibility: beat } = this.currentParams;
        const msg = stable
          ? (ent ? `ENTANGLED · E_N = ${tel.en_floquet.toFixed(3)}` : `SEPARABLE · E_N = 0`)
          : `PARAMETRIC INSTABILITY (${this.instability.cause === 'beat' ? `beat v = ${beat.toFixed(2)}` : `G_+ / G_− = ${ratio.toFixed(2)}`})`;
        this.warningSign.userData.setWarning(!stable, msg, t, this.instability ? this.instability.advice : '',
          { colour: ent ? ENTANGLED_CSS : SEPARABLE_CSS, big: true });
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
