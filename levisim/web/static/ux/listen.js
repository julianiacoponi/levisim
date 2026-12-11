// UX option "listen": the mechanical frequencies as tones. All lines of a lab are multiplied by
// one factor into the audible range, so that ratios, beats and crossings are heard as they are;
// x is panned left and y right. An unstable lab is heard as a rough, rising tone.
import { VOICES } from './content.js';
import { dockPanel, el, fmt, onUpdate, telemetry } from './core.js';

const LEVEL = 0.09;

export function attach(lab) {
  const describe = VOICES[lab.key];
  const { body } = dockPanel({ id: 'listen', title: 'Listen', tag: 'the spectrum as sound' });
  const toggle = el('button', 'ux-btn primary', 'Sound on');
  toggle.type = 'button';
  const note = el('p', 'ux-note');
  const voicesEl = el('div', 'ux-voices');
  body.append(toggle, voicesEl, note);

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const audio = { ctx: null, master: null, nodes: [], alarm: null, on: false };

  const current = () => describe(telemetry(lab), lab.state.params);

  const renderVoices = (scene) => {
    voicesEl.textContent = '';
    for (const v of scene.voices) {
      const row = el('div', 'ux-voice');
      const tone = v.hz * scene.factor;
      const bar = el('span', 'ux-voice-bar');
      const fill = document.createElement('i');
      fill.style.width = `${Math.round(100 * Math.min(1, Math.max(0, Math.log2(Math.max(tone, 20) / 20) / Math.log2(2000 / 20))))}%`;
      bar.appendChild(fill);
      row.append(el('span', 'ux-voice-name', v.name), bar, el('span', '', `${fmt(tone, 3)} Hz`));
      voicesEl.appendChild(row);
    }
    const f = scene.factor;
    const scale = f >= 1 ? `× ${fmt(f, 3)}` : `÷ ${fmt(1 / f, 3)}`;
    note.textContent = AudioCtx
      ? `Every line is played at its frequency ${scale}.${scene.unstable ? ' Unstable: no steady tone.' : ''}`
      : 'This browser has no Web Audio; the tones are listed only.';
  };

  const ensureNodes = (count) => {
    while (audio.nodes.length < count) {
      const osc = audio.ctx.createOscillator();
      const gain = audio.ctx.createGain();
      const pan = audio.ctx.createStereoPanner ? audio.ctx.createStereoPanner() : null;
      osc.type = 'sine';
      gain.gain.value = 0;
      osc.connect(gain);
      if (pan) { gain.connect(pan); pan.connect(audio.master); } else gain.connect(audio.master);
      osc.start();
      audio.nodes.push({ osc, gain, pan });
    }
  };

  const apply = () => {
    const scene = current();
    renderVoices(scene);
    if (!audio.on || !audio.ctx) return scene;
    const now = audio.ctx.currentTime;
    ensureNodes(scene.voices.length);
    audio.nodes.forEach((node, i) => {
      const v = scene.voices[i];
      const tone = v ? v.hz * scene.factor : 0;
      const audible = v && tone > 16 && tone < 8000 && !scene.unstable;
      node.gain.gain.setTargetAtTime(audible ? LEVEL * (v.level === undefined ? 1 : v.level) : 0, now, 0.03);
      if (v && tone > 0) node.osc.frequency.setTargetAtTime(Math.min(8000, Math.max(16, tone)), now, 0.03);
      if (v && node.pan) node.pan.pan.setTargetAtTime(v.pan || 0, now, 0.03);
    });
    // an unstable system has no stationary spectrum: a rough tone that keeps rising stands for it
    if (scene.unstable && !audio.alarm) {
      const osc = audio.ctx.createOscillator();
      const gain = audio.ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(110, now);
      osc.frequency.exponentialRampToValueAtTime(880, now + 6);
      gain.gain.value = 0.05;
      osc.connect(gain);
      gain.connect(audio.master);
      osc.start();
      audio.alarm = { osc, gain };
    } else if (!scene.unstable && audio.alarm) {
      audio.alarm.osc.stop();
      audio.alarm = null;
    }
    return scene;
  };

  function setOn(on) {
    if (on && !AudioCtx) return false;
    if (on && !audio.ctx) {
      audio.ctx = new AudioCtx();
      audio.master = audio.ctx.createGain();
      audio.master.gain.value = 1;
      audio.master.connect(audio.ctx.destination);
    }
    audio.on = on;
    if (audio.ctx) {
      if (on && audio.ctx.state === 'suspended') audio.ctx.resume();
      audio.master.gain.setTargetAtTime(on ? 1 : 0, audio.ctx.currentTime, 0.05);
    }
    if (!on && audio.alarm) { audio.alarm.osc.stop(); audio.alarm = null; }
    toggle.textContent = on ? 'Sound off' : 'Sound on';
    apply();
    return true;
  }

  toggle.addEventListener('click', () => setOn(!audio.on));
  if (!AudioCtx) toggle.disabled = true;
  onUpdate(lab, apply);
  apply();
  return { audio, setOn, apply, current };
}
