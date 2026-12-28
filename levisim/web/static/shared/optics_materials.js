/**
 * Photorealistic PBR materials, procedural M6 optical breadboard textures,
 * and darkroom quantum optics lab HDR environment maps for levisim web labs.
 */
import * as THREE from 'three';
import { buildLabSurroundings, installRoomHooks } from './lab_room.js';

// Bound the first drawing buffer too, before the preview has loaded its controls.
export const GUIDE_PIXELS = 960000;
export function labPixelRatio(container, budget = GUIDE_PIXELS) {
  const pixels = Math.max(1, container.clientWidth * container.clientHeight);
  const limit = document.body?.hasAttribute?.('data-bots') ? Math.sqrt(budget / pixels) : 2;
  return Math.min(window.devicePixelRatio, limit);
}

/**
 * Generates procedural color, roughness, and bump CanvasTextures for a
 * black-anodized (or brushed stainless) optical breadboard with M6 tapped holes.
 */
export function makeBreadboardTextures(variant = 'anodized', repeatX = 3.6, repeatY = 2.2) {
  const size = 1024;
  const step = 64;
  const cColor = document.createElement('canvas');
  const cRough = document.createElement('canvas');
  const cBump = document.createElement('canvas');
  cColor.width = cColor.height = size;
  cRough.width = cRough.height = size;
  cBump.width = cBump.height = size;

  const gC = cColor.getContext('2d');
  const gR = cRough.getContext('2d');
  const gB = cBump.getContext('2d');

  const isSilver = variant === 'silver';
  const baseHex = isSilver ? '#a6aaaf' : '#141820';
  const baseRough = isSilver ? 84 : 92;

  gC.fillStyle = baseHex;
  gC.fillRect(0, 0, size, size);
  gR.fillStyle = `rgb(${baseRough},${baseRough},${baseRough})`;
  gR.fillRect(0, 0, size, size);
  gB.fillStyle = '#dadada';
  gB.fillRect(0, 0, size, size);

  // Subtle anisotropic brushed-metal grain along the optical table length
  for (let y = 0; y < size; y++) {
    const grain = (Math.random() - 0.5) * (isSilver ? 14 : 7.5);
    gC.fillStyle = grain > 0
      ? `rgba(255,255,255,${grain / 255})`
      : `rgba(0,0,0,${-grain / 255})`;
    gC.fillRect(0, y, size, 1);
    const rv = Math.max(48, Math.min(165, Math.round(baseRough + grain * 1.5)));
    gR.fillStyle = `rgb(${rv},${rv},${rv})`;
    gR.fillRect(0, y, size, 1);
  }

  // Countersunk M6 tapped holes on regular 25 mm grid
  for (let x = step / 2; x < size; x += step) {
    for (let y = step / 2; y < size; y += step) {
      const bevel = gC.createRadialGradient(x, y, 4.4, x, y, 9.6);
      bevel.addColorStop(0, '#05070a');
      bevel.addColorStop(0.56, isSilver ? '#5f646b' : '#323a47');
      bevel.addColorStop(1, 'rgba(0,0,0,0)');
      gC.fillStyle = bevel;
      gC.beginPath();
      gC.arc(x, y, 9.6, 0, Math.PI * 2);
      gC.fill();

      // Inner dark threaded hole
      gC.fillStyle = '#040507';
      gC.beginPath();
      gC.arc(x, y, 5.1, 0, Math.PI * 2);
      gC.fill();

      // High roughness inside hole
      gR.fillStyle = '#ececec';
      gR.beginPath();
      gR.arc(x, y, 6.2, 0, Math.PI * 2);
      gR.fill();

      // Deep chamfer in bump map
      const bGrad = gB.createRadialGradient(x, y, 3.0, x, y, 9.2);
      bGrad.addColorStop(0, '#080808');
      bGrad.addColorStop(0.65, '#686868');
      bGrad.addColorStop(1, '#dadada');
      gB.fillStyle = bGrad;
      gB.beginPath();
      gB.arc(x, y, 9.2, 0, Math.PI * 2);
      gB.fill();
    }
  }

  const makeTex = (canvas, isSRGB) => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeatX, repeatY);
    tex.anisotropy = 16;
    if (isSRGB) tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };

  return {
    map: makeTex(cColor, true),
    roughnessMap: makeTex(cRough, false),
    bumpMap: makeTex(cBump, false),
  };
}

/**
 * Generates a fine vertical knurling bump texture for brass micrometers and lens rings.
 */
export function makeKnurlBumpTexture() {
  const w = 256, h = 64;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  for (let x = 0; x < w; x++) {
    const v = Math.round(128 + 110 * Math.sin((x / w) * Math.PI * 2 * 36));
    ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.fillRect(x, 0, 1, h);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

/**
 * Builds a procedural HDR softbox environment map for the Darkroom Quantum Optics Lab
 * so glass prisms, fused silica mirrors, stainless steel, and brass show rich reflections.
 */
export function buildDarkroomEnvironment(renderer) {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x131c2c);

  const addPanel = (w, h, pos, rot, color, intensity) => {
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(...pos);
    mesh.rotation.set(...rot);
    envScene.add(mesh);
  };

  // Overhead lab ceiling softboxes + cool cyan and subtle ruby fill accents
  addPanel(20, 5.0, [-2, 13, 2], [Math.PI / 2, 0, 0], 0xe2efff, 2.35);
  addPanel(16, 3.2, [6, 12, -4], [Math.PI / 2, 0, 0], 0xcbe7ff, 1.75);
  addPanel(4.0, 11, [-14, 6, 6], [0, Math.PI / 3, 0], 0x7dd3fc, 2.0);
  addPanel(4.0, 10, [14, 5, 5], [0, -Math.PI / 3, 0], 0xfecdd3, 1.55);
  addPanel(11.0, 3.2, [1, 4.0, -14], [0, 0, 0], 0x60a5fa, 1.65);
  addPanel(8.0, 1.8, [0, 2.2, 11], [0, Math.PI, 0], 0xff4d64, 0.95);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(envScene, 0.03).texture;
  pmrem.dispose();
  return envTex;
}

/**
 * Builds the studio environment map for Light Mode: one large overhead softbox and weak side
 * cards against a mid-grey room, over a dark floor. The room is deliberately much darker than the
 * softbox, so that metal and glass keep dark reflections and the scene keeps its contrast (a
 * uniformly bright environment lifts every surface towards white).
 */
export function buildCleanroomEnvironment(renderer) {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x70757c);

  const addPanel = (w, h, pos, rot, color, intensity) => {
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(...pos);
    mesh.rotation.set(...rot);
    envScene.add(mesh);
  };

  addPanel(20, 9, [0, 13, 1], [Math.PI / 2, 0, 0], 0xffffff, 1.7);
  addPanel(10, 6, [-14, 6, 4], [0, Math.PI / 2.5, 0], 0xf4f5f6, 0.75);
  addPanel(10, 6, [14, 6, 4], [0, -Math.PI / 2.5, 0], 0xf4f5f6, 0.6);
  addPanel(16, 6, [0, 6, -14], [0, 0, 0], 0xe6e8ea, 0.55);
  addPanel(40, 40, [0, -6, 0], [Math.PI / 2, 0, 0], 0x23262a, 1.0);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(envScene, 0.03).texture;
  pmrem.dispose();
  return envTex;
}

/**
 * Creates the full shared library of physically-based optical & lab materials.
 */
export function createOpticsMaterials(repeatX = 3.6, repeatY = 2.2) {
  const bbTex = makeBreadboardTextures('anodized', repeatX, repeatY);
  const knurlBump = makeKnurlBumpTexture();

  const mats = {
    breadboard: new THREE.MeshStandardMaterial({
      map: bbTex.map,
      roughnessMap: bbTex.roughnessMap,
      bumpMap: bbTex.bumpMap,
      bumpScale: 0.025,
      metalness: 0.74,
      roughness: 0.44,
    }),
    tableSide: new THREE.MeshStandardMaterial({
      color: 0x161b23,
      metalness: 0.84,
      roughness: 0.34,
    }),
    anodized: new THREE.MeshStandardMaterial({
      color: 0x191d25,
      metalness: 0.68,
      roughness: 0.34,
    }),
    anodizedRing: new THREE.MeshStandardMaterial({
      color: 0x28303d,
      metalness: 0.78,
      roughness: 0.26,
      bumpMap: knurlBump,
      bumpScale: 0.008,
    }),
    anodizedRed: new THREE.MeshStandardMaterial({
      color: 0x7f1d28,
      metalness: 0.76,
      roughness: 0.28,
    }),
    stainless: new THREE.MeshStandardMaterial({
      color: 0xd9e2ec,
      metalness: 0.94,
      roughness: 0.16,
    }),
    titanium: new THREE.MeshStandardMaterial({
      color: 0x8e98a6,
      metalness: 0.88,
      roughness: 0.24,
    }),
    brass: new THREE.MeshStandardMaterial({
      color: 0xd7a852,
      metalness: 0.93,
      roughness: 0.22,
      bumpMap: knurlBump,
      bumpScale: 0.012,
    }),
    copper: new THREE.MeshStandardMaterial({
      color: 0xc97b53,
      metalness: 0.91,
      roughness: 0.24,
    }),
    cable: new THREE.MeshStandardMaterial({
      color: 0x12151a,
      metalness: 0.12,
      roughness: 0.68,
    }),
    ampChassis: new THREE.MeshStandardMaterial({
      color: 0x202733,
      metalness: 0.55,
      roughness: 0.36,
    }),
    electrode: new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      metalness: 0.96,
      roughness: 0.12,
    }),

    // Photorealistic Fused Silica (n = 1.45 at 1064 nm)
    fusedSilica: new THREE.MeshPhysicalMaterial({
      color: 0xf4f9ff,
      metalness: 0.0,
      roughness: 0.022,
      transmission: 0.96,
      ior: 1.45,
      thickness: 1.25,
      attenuationColor: new THREE.Color(0xcce6ff),
      attenuationDistance: 4.0,
      clearcoat: 1.0,
      clearcoatRoughness: 0.02,
      iridescence: 0.65,
      iridescenceIOR: 1.38,
      iridescenceThicknessMinimum: 180, iridescenceThicknessMaximum: 440,
    }),

    // Curved cavity HR dielectric mirror coating
    hrCoating: new THREE.MeshPhysicalMaterial({
      color: 0x9ec0ff,
      metalness: 0.86,
      roughness: 0.04,
      clearcoat: 1.0,
      iridescence: 1.0,
      iridescenceIOR: 1.45,
      iridescenceThicknessMinimum: 260, iridescenceThicknessMaximum: 520,
    }),

    // Photorealistic N-BK7 Beam Splitter Cube glass (n = 1.517)
    pbsGlass: new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      metalness: 0.0,
      roughness: 0.02,
      transmission: 0.96,
      ior: 1.517,
      thickness: 1.15,
      attenuationColor: new THREE.Color(0xdcf3ff),
      attenuationDistance: 5.5,
      clearcoat: 1.0,
      clearcoatRoughness: 0.015,
      iridescence: 0.52,
      iridescenceIOR: 1.35,
      iridescenceThicknessMinimum: 200, iridescenceThicknessMaximum: 390,
    }),

    // Internal diagonal dielectric coating inside PBS / 50:50 cube
    pbsDiagonal: new THREE.MeshPhysicalMaterial({
      color: 0x67e8f9,
      metalness: 0.25,
      roughness: 0.04,
      transparent: true,
      opacity: 0.28,
      iridescence: 1.0,
      iridescenceIOR: 1.4,
      side: THREE.DoubleSide,
    }),

    // AR-coated waveplate / aspheric lens glass
    arLensViolet: new THREE.MeshPhysicalMaterial({
      color: 0xa78bfa,
      metalness: 0.05,
      roughness: 0.03,
      transmission: 0.86,
      ior: 1.52,
      thickness: 0.35,
      iridescence: 1.0,
      iridescenceIOR: 1.38,
      iridescenceThicknessMinimum: 280, iridescenceThicknessMaximum: 480,
    }),
    arLensEmerald: new THREE.MeshPhysicalMaterial({
      color: 0x34d399,
      metalness: 0.05,
      roughness: 0.03,
      transmission: 0.86,
      ior: 1.52,
      thickness: 0.35,
      iridescence: 0.95,
      iridescenceIOR: 1.38,
      iridescenceThicknessMinimum: 220, iridescenceThicknessMaximum: 400,
    }),

    // Crystal sapphire vacuum viewport glass (Fresnel clearcoat so internal beams stay vivid)
    sapphireViewport: new THREE.MeshPhysicalMaterial({
      color: 0xdbeafe,
      roughness: 0.035,
      metalness: 0.08,
      transparent: true,
      opacity: 0.15,
      depthWrite: false,
      clearcoat: 1.0,
      clearcoatRoughness: 0.02,
      iridescence: 0.85,
      iridescenceIOR: 1.76,
      iridescenceThicknessMinimum: 220, iridescenceThicknessMaximum: 460,
      side: THREE.DoubleSide,
    }),

    // Subtle glowing hover highlight material for diegetic optics
    hoverHighlight: new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.38,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
  };
  // kept for the Light Mode table, which swaps the black-anodised top for brushed aluminium
  mats.breadboard.userData.textures = { dark: bbTex, light: null, repeat: [repeatX, repeatY] };
  return mats;
}

/**
 * Adds a moody, dimly lit university quantum optics darkroom laboratory backdrop: walls, floor and
 * skirting, a few acoustic panels, and the furnished room of shared/lab_room.js around the table.
 */
export function buildDarkroomBackdrop(scene) {
  const group = new THREE.Group();
  const wallMat = new THREE.MeshStandardMaterial({ color: 0x162033, roughness: 0.84, metalness: 0.18 });
  const panelMat = new THREE.MeshStandardMaterial({ color: 0x1f2b40, roughness: 0.86, metalness: 0.16 });

  // Back wall + acoustic panels (visible in both slightly brighter dark mode and cleanroom light mode)
  const backWall = new THREE.Mesh(new THREE.PlaneGeometry(56, 28), wallMat);
  backWall.position.set(0, 7, -12.5);
  backWall.receiveShadow = true;
  group.add(backWall);

  // A floor under the table and side walls, so that the room has edges (FLOOR_Y in optics_bench.js)
  const floorY = -4.2;
  const floorMat = new THREE.MeshStandardMaterial({ color: 0x1a2130, roughness: 0.55, metalness: 0.10 });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(56, 46), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(0, floorY, 10.5);
  floor.receiveShadow = true;
  group.add(floor);
  // floor tiles: a faint grid of seams, as on an epoxy-coated cleanroom floor
  const seamMat = new THREE.MeshStandardMaterial({ color: 0x0f141d, roughness: 0.7, metalness: 0.0 });
  for (let i = -6; i <= 6; i++) {
    const seamX = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.01, 46), seamMat);
    seamX.position.set(i * 4.0, floorY + 0.006, 10.5);
    group.add(seamX);
  }
  for (let j = -3; j <= 8; j++) {
    const seamZ = new THREE.Mesh(new THREE.BoxGeometry(56, 0.01, 0.05), seamMat);
    seamZ.position.set(0, floorY + 0.006, -12.5 + j * 4.0 + 2.0);
    group.add(seamZ);
  }
  for (const side of [-1, 1]) {
    const sideWall = new THREE.Mesh(new THREE.PlaneGeometry(46, 28), wallMat);
    sideWall.rotation.y = -side * Math.PI / 2;
    sideWall.position.set(side * 28, 7, 10.5);
    sideWall.receiveShadow = true;
    group.add(sideWall);
  }
  // skirting board along the back and side walls
  const skirtMat = new THREE.MeshStandardMaterial({ color: 0x2b3547, roughness: 0.5, metalness: 0.3 });
  const skirtBack = new THREE.Mesh(new THREE.BoxGeometry(56, 0.5, 0.12), skirtMat);
  skirtBack.position.set(0, floorY + 0.25, -12.44);
  group.add(skirtBack);
  for (const side of [-1, 1]) {
    const skirtSide = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.5, 46), skirtMat);
    skirtSide.position.set(side * 27.94, floorY + 0.25, 10.5);
    group.add(skirtSide);
  }

  // Acoustic panels on the stretch of back wall behind the monitor; the rest of the wall is
  // furnished by buildLabSurroundings (rack, whiteboard, door, cable tray, vacuum cart ...). Each
  // column is split where the cable tray (y 6.29 to 6.51, see lab_room.js) passes in front of it.
  for (let i = 0; i < 3; i++) {
    for (const [y0, y1] of [[2.3, 6.15], [6.65, 8.1]]) {
      const panel = new THREE.Mesh(new THREE.BoxGeometry(2.7, y1 - y0, 0.25), panelMat);
      panel.position.set(1.6 + i * 2.8, (y0 + y1) / 2, -12.2);
      group.add(panel);
    }
  }

  const surroundings = buildLabSurroundings();
  group.add(surroundings);
  group.userData.surroundings = surroundings;
  // the PAPERS tray is built with the room but stands on the optical table, a prop of the bench
  if (surroundings.userData.paperInbox) group.add(surroundings.userData.paperInbox);
  installRoomHooks(scene, surroundings);

  group.userData.applyTheme = (mode) => {
    const isLight = mode === 'light';
    // Light Mode: a neutral studio sweep; the furniture keeps its instruments and metal dark for depth
    wallMat.color.setHex(isLight ? 0xc9ccd0 : 0x162033);
    floorMat.color.setHex(isLight ? 0x9a9ea4 : 0x1a2130);
    seamMat.color.setHex(isLight ? 0x868a90 : 0x0f141d);
    skirtMat.color.setHex(isLight ? 0x5d636b : 0x2b3547);
    panelMat.color.setHex(isLight ? 0xbbbfc4 : 0x1f2b40);
    surroundings.userData.applyTheme(mode);
  };

  scene.add(group);
  return group;
}

/** Scene settings of the two lab themes (see applyLabThemeToScene). */
export const LAB_THEMES = {
  dark: {
    background: 0x101827, fogNear: 20, fogFar: 52,
    environmentIntensity: 1.05, toneMapping: THREE.ACESFilmicToneMapping, exposure: 1.16,
    bloomStrength: 0.24, bloomThreshold: 1.05,
    key: 1.55, fill: 0.72, hemi: 0.62, hemiSky: 0x6488b8, hemiGround: 0x1a2232,
  },
  // Light Mode is a photographic studio rather than a brighter darkroom: a neutral grey sweep, one
  // strong key light for shadows, little fill, and a tone curve that leaves colours saturated.
  light: {
    background: 0xd2d5d9, fogNear: 30, fogFar: 78,
    environmentIntensity: 0.80, toneMapping: THREE.NeutralToneMapping, exposure: 0.94,
    bloomStrength: 0.07, bloomThreshold: 1.35,
    key: 1.45, fill: 0.34, hemi: 0.34, hemiSky: 0xffffff, hemiGround: 0x8d9197,
  },
};

/**
 * Additive blending draws light on a dark room, but on a pale table it only bleaches: a red beam
 * added to light grey is pale pink. In Light Mode every additive material is therefore drawn with
 * normal blending, so beams and glows keep their colour.
 */
export function applyBlendingForTheme(scene, isLight) {
  scene.traverse((obj) => {
    const list = Array.isArray(obj.material) ? obj.material : (obj.material ? [obj.material] : []);
    for (const mat of list) {
      if (!mat.userData.__darkBlend) {
        if (mat.blending !== THREE.AdditiveBlending) continue;
        mat.userData.__darkBlend = true;
      }
      const wasLight = Boolean(mat.userData.__lightBlend);
      if (isLight && !wasLight) {
        mat.blending = THREE.NormalBlending;
        mat.userData.__lightBlend = true;
        mat.needsUpdate = true;
      } else if (!isLight && wasLight) {
        mat.blending = THREE.AdditiveBlending;
        mat.userData.__lightBlend = false;
        mat.needsUpdate = true;
      }
    }
  });
}

/**
 * Applies Dark Mode (slightly brighter, clearly legible darkroom lab) or Light Mode
 * (studio-lit cleanroom: brushed-aluminium table, black hardware, saturated beams) to a lab scene.
 */
export function applyLabThemeToScene(sceneApp, mode = 'dark') {
  if (!sceneApp || !sceneApp.scene || !sceneApp.renderer) return;
  const isLight = mode === 'light';
  const th = isLight ? LAB_THEMES.light : LAB_THEMES.dark;

  if (!sceneApp._envDark) {
    sceneApp._envDark = sceneApp.scene.environment || buildDarkroomEnvironment(sceneApp.renderer);
  }
  if (isLight && !sceneApp._envLight) {
    sceneApp._envLight = buildCleanroomEnvironment(sceneApp.renderer);
  }

  sceneApp.scene.background = new THREE.Color(th.background);
  if (sceneApp.scene.fog) {
    sceneApp.scene.fog.color.setHex(th.background);
    sceneApp.scene.fog.near = th.fogNear;
    sceneApp.scene.fog.far = th.fogFar;
  }
  sceneApp.scene.environment = isLight ? sceneApp._envLight : sceneApp._envDark;
  sceneApp.scene.environmentIntensity = th.environmentIntensity;
  // with an OutputPass the tone curve is applied there, so it can change without recompiling materials
  sceneApp.renderer.toneMapping = th.toneMapping;
  sceneApp.renderer.toneMappingExposure = th.exposure;

  if (sceneApp.bloomPass) {
    sceneApp.bloomPass.strength = th.bloomStrength;
    sceneApp.bloomPass.threshold = th.bloomThreshold;
  }
  if (sceneApp._themeLights) {
    const { key, fill, hemi } = sceneApp._themeLights;
    if (key) key.intensity = th.key;
    if (fill) fill.intensity = th.fill;
    if (hemi) {
      hemi.intensity = th.hemi;
      hemi.color.setHex(th.hemiSky);
      hemi.groundColor.setHex(th.hemiGround);
    }
  }

  // Table top: black anodised in the darkroom, brushed aluminium under studio light
  const board = sceneApp.mats && sceneApp.mats.breadboard;
  if (board && board.userData.textures) {
    const tex = board.userData.textures;
    if (isLight && !tex.light) tex.light = makeBreadboardTextures('silver', tex.repeat[0], tex.repeat[1]);
    const set = isLight ? tex.light : tex.dark;
    board.map = set.map;
    board.roughnessMap = set.roughnessMap;
    board.bumpMap = set.bumpMap;
    board.metalness = isLight ? 0.52 : 0.74;
    board.roughness = isLight ? 0.56 : 0.44;
    board.envMapIntensity = isLight ? 0.75 : 1.0;
    board.needsUpdate = true;
  }

  applyBlendingForTheme(sceneApp.scene, isLight);

  // Self-lit props (monitor, schematic sticker, warning plaque, backdrop) follow the room
  for (const prop of [sceneApp.backdrop, sceneApp.benchSticker, sceneApp.warningSign]) {
    if (prop && prop.userData && prop.userData.applyTheme) prop.userData.applyTheme(mode);
  }
  if (sceneApp.monitor && sceneApp.monitor.setRoomMode) sceneApp.monitor.setRoomMode(mode);
  sceneApp.labTheme = mode;
}

/** Re-applies the theme's blending after a scene has built new beams or glows (e.g. a new trap count). */
export function syncThemeBlending(sceneApp) {
  if (sceneApp && sceneApp.scene && sceneApp.labTheme === 'light') applyBlendingForTheme(sceneApp.scene, true);
}

/**
 * Converts an optical wavelength in nm (e.g. 532..1550 nm) to a vivid display RGB color.
 * Near-IR trapping lasers (780-1550 nm, default 1064 nm) are rendered in luminous lab ruby-crimson.
 */
export function wavelengthToLaserColors(lambdaNm) {
  if (lambdaNm < 560) {
    return { outer: new THREE.Color(0x0ea84b), core: new THREE.Color(0x86efac), point: 0x22c55e };
  }
  if (lambdaNm < 610) {
    return { outer: new THREE.Color(0xd97706), core: new THREE.Color(0xfde68a), point: 0xf59e0b };
  }
  if (lambdaNm < 780) {
    return { outer: new THREE.Color(0xdc2626), core: new THREE.Color(0xff7a88), point: 0xef4444 };
  }
  if (lambdaNm < 1250) {
    // 1064 nm Nd:YAG — canonical crimson ruby visualization
    return { outer: new THREE.Color(0xd90b24), core: new THREE.Color(0xff7082), point: 0xff1a34 };
  }
  // 1550 nm telecom IR — deep magenta-crimson visualization
  return { outer: new THREE.Color(0xb80d48), core: new THREE.Color(0xff6b9d), point: 0xe11d48 };
}
