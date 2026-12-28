import { PCFShadowMap } from 'three';
import { GUIDE_PIXELS, labPixelRatio } from './optics_materials.js';

// Optional ?bots view. Keep the regular OrbitControls and lab simulation running.
const labs = {
  free_space_tweezer: 'Freida', coherent_scattering_cavity: 'Ali',
  paul_trap: 'Quentin', magnetic_trap: 'Magnus',
  two_tone_entanglement: 'Anti & Stokes', dark_focus_tweezer: 'Nyx',
};

// The floor under a levitating guide needs extra space above the controls.
// Widen the lens instead of backing the camera into the room's distance fog.
export function overviewZoom(lab, aspect) {
  return lab === 'magnetic_trap' || lab === 'paul_trap'
    ? Math.min(.74, .6*aspect) : Math.min(1, aspect);
}

const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve));

// A linked shader can still stall on the first actual draw. Let the GPU finish
// its uploads and pipeline creation without a blocking finish() or readback.
async function drain(renderer) {
  const gl = renderer.getContext();
  const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  if (!fence) return nextFrame();
  gl.flush();
  try {
    while (!gl.isContextLost() && gl.clientWaitSync(fence, 0, 0) === gl.TIMEOUT_EXPIRED) {
      await nextFrame();
    }
  } finally {
    gl.deleteSync(fence);
  }
}

async function prepare(app, state) {
  const { renderer, scene, camera } = app;
  // Match Three's first shadow pass. It replaces the legacy soft mode
  // with PCF on first draw, invalidating every program compiled beforehand.
  renderer.shadowMap.type = PCFShadowMap;
  await renderer.compileAsync(scene, camera);

  // The bay lies outside the key light's shadow frustum. Exercise the
  // instanced tracks and other shadow casters over the bench before takeoff.
  const hidden = [];
  const bot = state.robot;
  const position = bot?.position.clone();
  try {
    for (const root of [bot, state.perchLift, ...(state.fx || [])]) {
      root?.traverse(o => {
        if (!o.visible) { hidden.push(o); o.visible = true; }
      });
    }
    if (bot) bot.position.set(0, 4, 0);
    renderer.render(scene, camera);
  } finally {
    if (bot) bot.position.copy(position);
    for (const o of hidden) o.visible = false;
  }
  await drain(renderer);
  // Draw the real opening pose. Let presentation and uploads settle for a
  // few refreshes, with a hard limit so lower-refresh devices also start.
  let last = await nextFrame(), steady = 0;
  for (let i = 0; i < 8 && steady < 3; i++) {
    renderer.render(scene, camera);
    const t = await nextFrame();
    steady = t - last < 27 ? steady + 1 : 0;
    last = t;
  }
}

export async function preview(handle) {
  const app = handle.sceneApp;
  const { renderer, camera, scene, mats } = app;
  const hud = document.createElement('div');
  hud.id = 'guide-preview';
  hud.innerHTML = `
    <select aria-label="Lab guide"></select>
    <button disabled>Close-up</button><button>Bench</button>
    <button disabled>Replay job</button><button disabled>Fly home</button>
    <output aria-live="off" title="Rendered frames per second and mean time between frames">FPS</output>
    <style>
      #guide-preview {
        position:fixed; bottom:max(12px,env(safe-area-inset-bottom)); left:50%; transform:translateX(-50%);
        width:max-content; max-width:95vw; display:flex; flex-wrap:wrap; align-items:center;
        justify-content:center; gap:5px; padding:6px; z-index:1001; font:600 13px system-ui;
        background:var(--panel-solid); color:var(--text); border:1px solid var(--border);
        border-radius:13px; box-shadow:0 4px 22px #0003;
      }
      #guide-preview :is(button,select) {
        font:inherit; color:inherit; background:var(--btn-bg); padding:8px; border-radius:7px;
        border:1px solid var(--border); cursor:pointer;
      }
      #guide-preview :disabled {opacity:.55;cursor:default}
      #guide-preview :enabled:hover {border-color:currentColor}
      #guide-preview output {font:12px ui-monospace,monospace; width:135px;text-align:center;color:#80edd8}
      .theme-light #guide-preview output {color:#006653}
      body[data-bots] .hint-bar {display:none}
      @media(max-width:600px) {
        #guide-preview {font-size:12px}
        .ux-dock.minimised {bottom:110px!important}
      }
    </style>`;
  document.body.append(hud);
  const [select, detail, bench, replay, flight, fps] = hud.children;
  for (const [path, name] of Object.entries(labs)) select.add(new Option(name, path, false, location.pathname.includes(path)));
  select.onchange = () => { location.href = '../' + select.value + '/?ux=robot&bots'; };
  document.querySelector('#btn-drawer.active')?.click();
  let budget = GUIDE_PIXELS, slowWindows = 0;
  let backdropReady = false;
  // The widescreen overview crops off the hangar on phones. Frame the
  // whole route between the toolbar and the bottom controls on first arrival.
  let overview = 0;
  let zoomMove = null;
  function frameOverview() {
    const { clientWidth: w, clientHeight: h } = app.container;
    if (!w || !h) return;
    const amount = overview * Math.max(0, 1 - w / h);
    camera.zoom = 1 - overview*(1-overviewZoom(handle.key, w/h));
    if (amount) camera.setViewOffset(w, h, 0, -h * amount * .14, w, h);
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  }
  function setOverview(to, duration = 850) {
    if ((zoomMove?.to ?? overview) === to) return;
    zoomMove = { from: overview, to, start: performance.now(), duration };
  }
  function resize() {
    backdropReady = false;
    const ratio = labPixelRatio(app.container, budget);
    if (renderer.getPixelRatio() !== ratio) renderer.setPixelRatio(ratio);
    frameOverview();
  }
  resize();
  window.addEventListener('resize', resize);
  scene.traverse(o => {
    const m = o.material;
    if (m?.transmission > 0) {
      m.opacity = Math.max(.15, 1 - m.transmission);
      m.transparent = true;
      m.transmission = 0;
      m.depthWrite = false;
      m.needsUpdate = true;
    }
  });
  const board = mats.breadboard;
  if (board?.map) {
    board.onBeforeCompile = shader => {
      shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
        vec2 cell = fract(vMapUv * 16.) - .5;
        float bore = length(cell) - .079;
        float aa = clamp(length(fwidth(vMapUv * 16.))*.46,.002,.13);
        float edge = 1.-smoothstep(.006,.006+aa,abs(bore-.029));
        outgoingLight += vec3(.32,.38,.45)*edge*max(0., dot(cell,vec2(-6.,7.)));
        outgoingLight *= mix(.055,1.,smoothstep(-aa,aa,bore));
        #include <opaque_fragment>`);
    };
    board.needsUpdate = true;
  }
  for (const light of scene.children) if (light.castShadow && light.shadow) {
    light.shadow.mapSize.set(1024,1024);
  }
  const { robot } = await handle.uxReady;
  const { state } = robot;
  replay.onclick = robot.replayJob;
  let auto = true;
  handle.fitGuideBench = () => {
    if (auto) return;
    setOverview(1, 1050);
    return overviewZoom(handle.key, camera.aspect);
  };
  overview = state.phase === 'travel-in' && window.__LEVISIM_OPENED_ON_OVERVIEW__ ? 1 : 0;
  function takeControl() {
    auto = false;
    zoomMove = null;
    app.diegetic.camAnim = null;
  }
  renderer.domElement.addEventListener('pointerdown', takeControl);
  renderer.domElement.addEventListener('wheel', takeControl, {passive:true});
  // Initial layout has settled, including the collapsed tool column.
  resize();
  const poster = document.getElementById('bot-poster');
  try {
    await prepare(app, state);
  } catch (err) {
    console.warn('Guide warm-up unavailable, starting normally', err);
  }
  await nextFrame();
  if (poster) {
    poster.style.opacity = "0";
    setTimeout(() => poster.remove(), 180);
  }
  let start = performance.now(), frames = 0;
  document.addEventListener('visibilitychange', () => { frames = 0; start = performance.now(); backdropReady = false; });
  renderer.domElement.addEventListener('webglcontextrestored', () => { backdropReady = false; });
  // The selector draws its live portraits on separate canvases. Leave the
  // blurred room on screen until the view, size or theme changes.
  const view = camera.matrixWorld.clone(), projection = camera.projectionMatrix.clone();
  let backdropLight;
  function drawRoom() {
    if (!robot.select.open) {
      backdropReady = false;
      renderer.render(scene, camera);
      return;
    }
    camera.updateMatrixWorld();
    const light = document.body.classList.contains('theme-light');
    if (backdropReady && light === backdropLight && view.equals(camera.matrixWorld)
        && projection.equals(camera.projectionMatrix)) return;
    renderer.render(scene, camera);
    view.copy(camera.matrixWorld);
    projection.copy(camera.projectionMatrix);
    backdropLight = light;
    backdropReady = true;
  }
  // Keep one tone curve for both themes to reuse compiled material programs.
  const curve = renderer.toneMapping;
  app.composer.render = () => {
    if (robot.select.pending) auto = false;
    if (robot.select.open) {
      auto = false;
      setOverview(0);
    }
    robot.frame();
    update();
    // Reuse the room shadow map while the guide is high above the bench.
    // Resume live contact shadows for the approach and on any camera input.
    renderer.shadowMap.autoUpdate = !(auto && state.phase === 'travel-in'
      && state.robot.position.y > 1.25);
    renderer.toneMapping = curve;
    drawRoom();
    const t = performance.now();
    frames++;
    if (t - start >= 600) {
      const ms = (t - start) / frames;
      fps.value = Math.round(1000/ms) + ' FPS · ' + ms.toFixed(1) + ' ms';
      // Reduce resolution only for sustained slow rendering. Ignore isolated stalls.
      slowWindows = !robot.select.open && ms > 25 && frames > 6 ? slowWindows + 1 : 0;
      if (slowWindows >= 3 && budget > 520000) {
        budget = Math.max(520000, Math.floor(budget * .7));
        slowWindows = 0;
        resize();
      }
      frames = 0;
      start = t;
    }
  };

  const closeUp = () => {
    const { x, z, yaw, scale } = state.spot;
    const h = state.robot.userData.height * scale;
    const angle = yaw + (handle.key === 'coherent_scattering_cavity' ? -.73 : .28);
    const d = Math.max(2.5, h * (handle.key === 'magnetic_trap' ? 2.85 : 2.55) / Math.min(1, camera.aspect));
    app.cameraTargetPos = null;
    app.diegetic.flyTo([x + d*Math.sin(angle), h*.55 + d*.23, z + d*Math.cos(angle)], [x,h*.52,z], 850, { easeIn: true });
  };
  detail.onclick = () => { setOverview(0); closeUp(); };
  bench.onclick = () => { auto = false; robot.showBench(); };
  flight.onclick = () => {
    auto = false;
    if (state.phase === 'landed') robot.sendHome();
    else robot.call();
  };
  let phase;
  function update() {
    if (zoomMove) {
      const { from, to, start, duration } = zoomMove;
      const u = Math.min(1, (performance.now() - start) / duration);
      overview = from + (to-from)*u*u*u*(10 + u*(6*u - 15));
      frameOverview();
      if (u === 1) zoomMove = null;
    }
    if (phase !== state.phase) {
      phase = state.phase;
      replay.disabled = detail.disabled = phase !== 'landed';
      flight.disabled = phase.startsWith('travel');
      flight.textContent = flight.disabled ? 'Flying…' : phase === 'away' ? 'Call' : 'Fly home';
      if (phase === 'landed') {
        robot.bubble.querySelector('.ux-robot-close')?.click();
        if (auto) { setOverview(0); closeUp(); }
        auto = false;
      }
    }
  }
  app._animate();
}
