// What the UX options show for each lab: the maps, the missions, the tours and the voices.
// Every number in a text is read from the lab's telemetry when it is shown, never typed in here.
import { fmt } from './core.js';

const log10 = Math.log10;
const SUP = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹', '-': '⁻', '.': '·' };
const pow10 = (v) => `10${String(Number(v.toFixed(1))).split('').map(c => SUP[c]).join('')}`;
const n = (v, d = 3) => fmt(v, d);

/* ---------------------------------------------------------------------------------------------
 * Maps: one figure of merit over two controls.
 *   x, y    { control, set(params, value), label?, short?, tick?(value) }
 *   value   (telemetry) => number          bad  (telemetry) => true where the map is excluded
 * ------------------------------------------------------------------------------------------- */
export const MAPS = {
  free_space_tweezer: [
    {
      id: 'cooling',
      title: 'Cooling: pressure × feedback',
      x: { control: 'sl-logp', label: 'Gas pressure (mbar)', short: 'P', set: (p, v) => { p.pressure_mbar = 10 ** v; }, tick: pow10 },
      y: { control: 'sl-gfbx', label: 'Cold damping Γfb,x (kHz)', short: 'Γfb,x', set: (p, v) => { p.gamma_fbx_kHz = v; } },
      value: (t) => log10(t.T_eff_x_K),
      valueLabel: 'log₁₀ T_{eff,x} (K)',
      contour: { level: -3, label: '1 mK' },
      blurb: 'Effective temperature of the x motion. Feedback buys most where the gas heats least; the line is 1 mK.',
    },
    {
      id: 'directed',
      title: 'Directed force: angle × strength',
      x: { control: 'sl-psi', label: 'Force angle ψ (°)', short: 'ψ', set: (p, v) => { p.psi_deg = v; } },
      y: { control: 'sl-beta', label: 'Force ratio β', short: 'β', set: (p, v) => { p.beta = v; } },
      value: (t) => t.coherence_xy,
      valueLabel: 'x–y coherence',
      range: [0, 1],
      blurb: 'How much of the x and y motion is common. A force along x or along y (ψ = 0°, ±90°) leaves them uncorrelated however strong it is.',
    },
  ],
  coherent_scattering_cavity: [
    {
      id: 'phase',
      title: 'Stability: detuning × second-tweezer phase',
      x: { control: 'sl-delta', label: 'Detuning Δ/2π (kHz)', short: 'Δ', set: (p, v) => { p.delta_kHz = v; } },
      y: {
        control: 'sl-phi2', label: 'Second-tweezer phase φ₂ (°)', short: 'φ₂',
        set: (p, v) => {
          p.phi2_deg = v;
          if (Array.isArray(p.phi_deg_list) && p.phi_deg_list.length > 1) { p.phi_deg_list = [...p.phi_deg_list]; p.phi_deg_list[1] = v; }
        },
      },
      value: (t) => log10(Math.max(1e-3, -t.max_growth_rate)),
      bad: (t) => !t.is_stable,
      badLabel: 'unstable (Re λ > 0)',
      valueLabel: 'log₁₀ slowest damping (s⁻¹)',
      blurb: 'Damping rate of the slowest mode, −max Re λ. Black: one mode grows. With two particles a band of φ₂ is unstable even red-detuned.',
    },
    {
      id: 'node',
      title: 'Cooling: detuning × standing-wave position',
      x: { control: 'sl-delta', label: 'Detuning Δ/2π (kHz)', short: 'Δ', set: (p, v) => { p.delta_kHz = v; } },
      y: { control: 'sl-phi-sw', label: 'Standing-wave phase Φ (π)', short: 'Φ', set: (p, v) => { p.mode = 'physical'; p.phi_sw_pi = v; } },
      value: (t) => log10(Math.max(1e-3, -t.max_growth_rate)),
      bad: (t) => !t.is_stable,
      badLabel: 'unstable (Re λ > 0)',
      valueLabel: 'log₁₀ slowest damping (s⁻¹)',
      blurb: 'The same damping rate against where the particle sits in the cavity standing wave (Φ = 0.5π is the node).',
    },
  ],
  paul_trap: [
    {
      id: 'voltages',
      title: 'Stability: rf amplitude × dc bias',
      x: { control: 'sl-vrf', label: 'rf amplitude V_rf (V)', short: 'V_rf', set: (p, v) => { p.V_rf = v; } },
      y: { control: 'sl-udc', label: 'dc bias U_dc (V)', short: 'U_dc', set: (p, v) => { p.U_dc = v; } },
      value: (t) => t.fx_kHz,
      bad: (t) => !t.is_stable,
      badLabel: 'unstable',
      valueLabel: 'Ωx/2π (kHz)',
      blurb: 'The Mathieu diagram in the units of the knobs: radial secular frequency where all three axes are stable, black where one is not.',
    },
    {
      id: 'particle',
      title: 'Stability: charge × radius',
      x: { control: 'sl-charge', label: 'Net charge (e)', short: 'Q', set: (p, v) => { p.charge_e = Math.round(v); } },
      y: { control: 'sl-radius', label: 'Bead radius (nm)', short: 'r', set: (p, v) => { p.radius_nm = v; } },
      value: (t) => t.fx_kHz,
      bad: (t) => !t.is_stable,
      badLabel: 'unstable',
      valueLabel: 'Ωx/2π (kHz)',
      blurb: 'Which particles this trap holds at the present voltages: only the charge-to-mass ratio matters.',
    },
  ],
  magnetic_trap: [
    {
      id: 'gradient_gravity',
      title: 'Levitation: gradient × gravity',
      x: { control: 'sl-grad', label: 'Field gradient (T/m)', short: 'b′', set: (p, v) => { p.b_grad_T_m = v; } },
      y: { control: 'sl-grav', label: 'Gravity (g)', short: 'g', set: (p, v) => { p.gravity_g = v; } },
      value: (t) => t.fy_Hz,
      bad: (t) => !t.is_levitated,
      badLabel: 'not levitated',
      valueLabel: 'Ωy/2π (Hz)',
      blurb: 'Vertical frequency where the weight is held inside the gap; black where the sphere rests on the pole piece (or, at zero gravity, sits at the field zero with no axial confinement).',
    },
    {
      id: 'gap_gradient',
      title: 'Trap depth: pole distance × gradient',
      x: { control: 'sl-gap', label: 'Pole distance (mm)', short: 'y₀', set: (p, v) => { p.gap_mm = v; } },
      y: { control: 'sl-grad', label: 'Field gradient (T/m)', short: 'b′', set: (p, v) => { p.b_grad_T_m = v; } },
      value: (t) => log10(Math.max(1e-6, t.trap_depth_K)),
      bad: (t) => !t.is_levitated,
      badLabel: 'not levitated',
      valueLabel: 'log₁₀ trap depth (K)',
      blurb: 'Depth of the well in kelvin for the present particle.',
    },
  ],
  two_tone_entanglement: [
    {
      id: 'ratio_heating',
      title: 'Entanglement: drive ratio × heating',
      x: { control: 'sl-ratio', label: 'Drive ratio G_+/G_−', short: 'G_+/G_−', set: (p, v) => { p.ratio = v; } },
      y: { control: 'sl-gscale', label: 'Heating-rate scale', short: 'Γ scale', set: (p, v) => { p.gamma_scale = v; } },
      value: (t) => t.E_N,
      bad: (t) => !t.stable,
      badLabel: 'unstable',
      valueLabel: 'E_N (nats)',
      contour: { level: 1e-9, label: 'E_N > 0' },
      blurb: 'Logarithmic negativity of the two mechanical modes. The line encloses the entangled region; 1.0 on the vertical axis is the measured heating of Deplano et al. (2025).',
    },
    {
      id: 'ratio_coupling',
      title: 'Entanglement: drive ratio × coupling',
      x: { control: 'sl-ratio', label: 'Drive ratio G_+/G_−', short: 'G_+/G_−', set: (p, v) => { p.ratio = v; } },
      y: { control: 'sl-cscale', label: 'Coupling scale', short: 'g scale', set: (p, v) => { p.coupling_scale = v; } },
      value: (t) => t.E_N,
      bad: (t) => !t.stable,
      badLabel: 'unstable',
      valueLabel: 'E_N (nats)',
      contour: { level: 1e-9, label: 'E_N > 0' },
      blurb: 'The same, against the optomechanical coupling. More coupling is not always more entanglement.',
    },
  ],
};

/* ---------------------------------------------------------------------------------------------
 * Missions: a goal on the telemetry, reached with the lab's own controls.
 *   start     { preset, set: [[control, value], ...] }   applied when the mission starts
 *   metric    (telemetry, params) => number    target, direction ('below' | 'above'), log
 *   also      (telemetry, params) => bool      a further condition, described by alsoText
 *   solution  [[control, value], ...]          one way to do it ("Show me")
 * ------------------------------------------------------------------------------------------- */
export const MISSIONS = {
  free_space_tweezer: [
    {
      id: 'millikelvin',
      title: 'Below a millikelvin',
      brief: 'Cool the x motion from room-temperature gas to under 1 mK.',
      start: { preset: 'thermal' },
      metric: (t) => t.T_eff_x_K, target: 1e-3, direction: 'below', log: true,
      show: (v) => `T_{eff,x} = ${n(v)} K`,
      hint: 'Two knobs matter: feedback adds damping, and a lower pressure removes the heating it has to fight.',
      solution: [['sl-logp', -7], ['sl-gfbx', 15]],
      debrief: 'T_eff = T · Γ_gas / (Γ_gas + Γ_fb): the temperature falls with the ratio of gas damping to total damping, so pumping down and damping harder multiply.',
    },
    {
      id: 'degenerate',
      title: 'Degenerate modes',
      brief: 'Bring Ωx and Ωy within 1 kHz of each other.',
      start: { preset: 'prr6_pos' },
      metric: (t) => Math.abs(t.fx_kHz - t.fy_kHz), target: 1.0, direction: 'below',
      show: (v) => `|Ωx − Ωy|/2π = ${n(v)} kHz`,
      hint: 'The two frequencies differ because the focus is elliptical.',
      solution: [['sl-wx', 1.0679]],
      debrief: 'Ωx ∝ 1 / (w_x √(w_x w_y)) and likewise for y, so the two differ only through the ratio of the waists. With equal waists the focus is round and the x–y motion has no preferred axes.',
    },
    {
      id: 'directed',
      title: 'Find the hidden force',
      brief: 'Make x and y move together: coherence above 0.9.',
      start: { preset: 'thermal' },
      metric: (t) => t.coherence_xy, target: 0.9, direction: 'above',
      show: (v) => `coherence = ${n(v)}`,
      hint: 'Gas kicks x and y independently. A force along a fixed direction between the axes does not.',
      solution: [['sl-psi', 45], ['sl-beta', 5]],
      debrief: 'A force along ψ drives x with cos ψ and y with sin ψ of the same noise. The coherence is largest on the diagonal, and its sign in the cross-spectrum tells which diagonal.',
    },
  ],
  coherent_scattering_cavity: [
    {
      id: 'fast_cooling',
      title: 'Cool every mode faster',
      brief: 'Raise the damping rate of the slowest mode above 500 s⁻¹.',
      start: { preset: 'quickstart_2x2' },
      metric: (t) => -t.max_growth_rate, target: 500, direction: 'above',
      show: (v) => `slowest damping = ${n(v)} s⁻¹`,
      hint: 'The slowest mode is the combination of motions that the cavity sees least. Detuning, polarisation and position in the standing wave all change what the cavity sees.',
      solution: [['sl-theta-tw', 65]],
      debrief: 'With two particles and two axes each there are four modes, and the cavity damps each according to how strongly that combination of motions changes the scattered field. The cooling is limited by the darkest combination; turning the polarisation changes which one that is.',
    },
    {
      id: 'red_instability',
      title: 'Unstable on the red side',
      brief: 'Make the system unstable while the cavity stays red-detuned (Δ < 0).',
      start: { preset: 'quickstart_2x2' },
      metric: (t) => t.max_growth_rate, target: 0, direction: 'above',
      also: (t, p) => p.delta_kHz < 0,
      alsoText: 'Δ < 0',
      show: (v) => `max Re λ = ${n(v)} s⁻¹`,
      hint: 'A single particle cannot do this. Two particles have a relative phase.',
      solution: [['sl-phi2', 90]],
      debrief: 'With two particles the cavity field of one acts on the other, and the phase φ₂ between the tweezers sets the sign of that action. The eigenvalue plot shows one mode crossing to Re λ > 0.',
    },
    {
      id: 'decouple_x',
      title: 'Hide x from the cavity',
      brief: 'Bring |g_x| below 1 kHz while |g_y| stays above 3 kHz.',
      start: { preset: 'quickstart_2x2' },
      metric: (t) => Math.abs(t.gx1_kHz), target: 1.0, direction: 'below',
      also: (t) => Math.abs(t.gy1_kHz) > 3.0,
      alsoText: '|g_y| > 3 kHz',
      show: (v) => `|g_x| = ${n(v)} kHz`,
      hint: 'The two couplings depend differently on the tweezer polarisation.',
      solution: [['sl-theta-tw', 5]],
      debrief: 'A dipole does not radiate along its polarisation, so the light scattered into the cavity goes as sin θ, and each axis couples through its projection on the cavity axis: g_x ∝ sin²θ and g_y ∝ sin θ cos θ. At small θ both fall, g_x faster.',
    },
  ],
  paul_trap: [
    {
      id: 'edge',
      title: 'Ride the edge',
      brief: 'Hold the particle with |q| above 0.85.',
      start: { preset: 'linear_stable' },
      metric: (t) => Math.abs(t.q[0]), target: 0.85, direction: 'above',
      also: (t) => t.is_stable,
      alsoText: 'still stable',
      show: (v) => `|q| = ${n(v)}`,
      hint: 'q grows with the rf amplitude, and falls with the square of the rf frequency.',
      solution: [['sl-vrf', 525]],
      debrief: 'The first stable region ends at q = 0.908. Close to it the secular frequency approaches half the rf frequency and the motion is no longer a slow oscillation with a small ripple.',
    },
    {
      id: 'slow_loss',
      title: 'Lose it at small q',
      brief: 'Make the trap unstable with |q| below 0.3.',
      start: { preset: 'linear_stable' },
      metric: (t) => (t.is_stable ? 0 : 1), target: 0.5, direction: 'above',
      also: (t) => Math.abs(t.q[0]) < 0.3,
      alsoText: '|q| < 0.3',
      show: (v, t) => (t.is_stable ? 'stable' : 'unstable'),
      hint: 'The rf is not the only voltage on the electrodes.',
      solution: [['sl-udc', -10]],
      debrief: 'The dc bias enters as the Mathieu a, with opposite signs radially and axially. In the linear trap the rf does not act along z (q_z = 0), so a bias of the wrong sign leaves nothing to hold the axial motion.',
    },
    {
      id: 'round',
      title: 'A round trap',
      brief: 'Match the radial and axial secular frequencies to within 2 %.',
      start: { preset: 'linear_stable' },
      metric: (t) => Math.abs(t.fx_kHz - t.fz_kHz) / Math.max(1e-9, t.fz_kHz), target: 0.02, direction: 'below',
      also: (t) => t.is_stable,
      alsoText: 'stable',
      show: (v) => `|Ωx − Ωz| / Ωz = ${n(100 * v)} %`,
      hint: 'One voltage stiffens the axis and softens the radial motion at the same time.',
      solution: [['sl-udc', 16.1]],
      debrief: 'The dc bias confines along z and, because the dc potential obeys Laplace’s equation, deconfines radially by half as much per axis.',
    },
  ],
  magnetic_trap: [
    {
      id: 'drop',
      title: 'Drop the sphere',
      brief: 'Weaken the trap until the sphere rests on the pole piece, without switching gravity off.',
      start: { preset: 'slezak_thermal' },
      metric: (t, p) => Math.abs(t.y_eq_um) / (1000 * p.gap_mm), target: 0.999, direction: 'above',
      also: (t, p) => !t.is_levitated && p.gravity_g >= 0.5,
      alsoText: 'gravity ≥ 0.5 g',
      show: (v) => `sag = ${n(100 * v)} % of the pole distance`,
      hint: 'The sphere hangs where the magnetic force equals its weight. Where is that point when the field is weaker?',
      solution: [['sl-grad', 3000]],
      debrief: 'The force of a diamagnet goes as the gradient of |B|². With a weaker field the balance point moves down, towards stronger field, until it meets the pole piece.',
    },
    {
      id: 'tune',
      title: 'Tune to 120 Hz',
      brief: 'Set the vertical frequency Ωy/2π to 120 Hz, within 1 %.',
      start: { preset: 'slezak_thermal' },
      metric: (t) => Math.abs(t.fy_Hz - 120) / 120, target: 0.01, direction: 'below',
      also: (t) => t.is_levitated,
      alsoText: 'levitated',
      show: (v, t) => `Ωy/2π = ${n(t.fy_Hz, 4)} Hz`,
      hint: 'Try the radius first, and see what it does not do.',
      solution: [['sl-grad', 10400]],
      debrief: 'Magnetic force and weight both scale with the volume, so the frequencies do not depend on the size of the sphere: only the field and gravity set them.',
    },
    {
      id: 'round',
      title: 'Two equal frequencies',
      brief: 'Bring Ωx and Ωy within 2 % of each other.',
      start: { preset: 'slezak_thermal' },
      metric: (t) => Math.abs(t.fx_Hz - t.fy_Hz) / Math.max(1e-9, t.fy_Hz), target: 0.02, direction: 'below',
      also: (t) => t.is_levitated,
      alsoText: 'levitated',
      show: (v) => `|Ωx − Ωy| / Ωy = ${n(100 * v)} %`,
      hint: 'What makes this trap differ from an ideal two-dimensional quadrupole is the nearness of its pole pieces.',
      solution: [['sl-gap', 1.3]],
      debrief: 'Far from the pole pieces only the quadrupole term is left at the particle, for which |B|² ∝ x² + y²: the transverse frequencies meet, and the axial one, which the higher multipoles alone provide, falls away.',
    },
  ],
  two_tone_entanglement: [
    {
      id: 'entangle',
      title: 'Entangle the measured system',
      brief: 'Start from the parameters of Deplano et al. (2025), which are separable, and reach E_N > 0.3.',
      start: { preset: 'deplano2025' },
      metric: (t) => t.E_N, target: 0.3, direction: 'above',
      show: (v) => `E_N = ${n(v)}`,
      hint: 'The quantum cooperativity compares the coupling with the heating.',
      solution: [['sl-gscale', 0.15], ['sl-ratio', 0.55]],
      debrief: 'Entanglement appears once the quantum cooperativity exceeds a threshold. Lower heating raises it directly; that is the step between the measured system and an entangled one.',
    },
    {
      id: 'sweet_spot',
      title: 'The best ratio',
      brief: 'Without lowering the heating below 0.35, find a drive ratio with E_N above 0.215.',
      start: { preset: 'entangled_balanced' },
      metric: (t) => t.E_N, target: 0.215, direction: 'above',
      also: (t, p) => p.gamma_scale >= 0.3499 && p.coupling_scale <= 1.0001,
      alsoText: 'Γ scale ≥ 0.35, coupling scale ≤ 1',
      show: (v) => `E_N = ${n(v)}`,
      hint: 'The blue tone squeezes, the red tone cools. Too little of the first, or too little of the second, and nothing is left.',
      solution: [['sl-ratio', 0.56]],
      debrief: 'E_N has a maximum in G_+/G_−: the two-mode squeezing grows with the blue tone, but so does the heating of the mode that the red tone must keep cold, up to the instability at G+ = G−.',
    },
    {
      id: 'coldest',
      title: 'Coldest is not entangled',
      brief: 'Cool the x mode below n = 0.25 quanta.',
      start: { preset: 'entangled_balanced' },
      metric: (t) => t.nx, target: 0.25, direction: 'below',
      also: (t) => t.stable,
      alsoText: 'stable',
      show: (v, t) => `n_x = ${n(v)}   E_N = ${n(t.E_N)}`,
      hint: 'Which of the two tones cools?',
      solution: [['sl-ratio', 0.02]],
      debrief: 'With the red tone alone the modes are as cold as the cavity can make them, and separable. Entanglement costs occupation: the entangled state is warmer than the coldest one.',
    },
  ],
};

/* ---------------------------------------------------------------------------------------------
 * Tours: steps that set the lab up and say what to look at.
 *   { title, preset?, set?, cam?, plots?, text(telemetry, params), tryIt?, holds?(telemetry, params) }
 * `holds` states what the text takes for granted about the step's setting; the tests check it.
 * ------------------------------------------------------------------------------------------- */
export const TOURS = {
  free_space_tweezer: [
    {
      title: 'Three lines',
      preset: 'thermal', cam: 'bench', plots: ['psd'],
      text: (t) => `A silica sphere in the focus of the tweezer moves along three axes. The focus is tight across the beam and long along it, so Ωx/2π = ${n(t.fx_kHz, 4)} kHz and Ωy/2π = ${n(t.fy_kHz, 4)} kHz lie far above the axial Ωz/2π = ${n(t.fz_kHz, 4)} kHz.`,
      tryIt: 'Raise the laser power: all three lines move up together, as √P.',
    },
    {
      title: 'Cold damping',
      preset: 'thermal', set: [['sl-gfbx', 12]], plots: ['psd'], cam: 'monitor',
      text: (t) => `Feedback on x adds damping without the noise that gas damping brings with it. The x line broadens and its area, the temperature, falls to ${n(t.T_eff_x_K)} K, while y stays at ${n(t.T_eff_y_K)} K.`,
      tryIt: 'Lower the pressure: the gas heats less and the same feedback cools further.',
    },
    {
      title: 'A force with a direction',
      preset: 'prr6_pos', plots: ['psd', 'cross'], cam: 'monitor',
      text: (t, p) => `A fluctuating force along a fixed direction in the x–y plane, at ψ = ${n(p.psi_deg)}° with strength β = ${n(p.beta)}, drives x and y with the same noise. The motional spectra hardly show it; the cross-spectrum does: coherence ${n(t.coherence_xy)}.`,
      tryIt: 'Set β to zero: both lines remain and the cross-spectrum vanishes.',
    },
    {
      title: 'The sign gives the quadrant',
      preset: 'prr6_neg', plots: ['cross'], cam: 'monitor',
      holds: (t, p) => p.psi_deg === -45,
      text: (t, p) => `At ψ = ${n(p.psi_deg)}° the force pushes x and y in opposition, and the co-spectrum is the mirror image of the one before. Its sign tells on which diagonal the force lies.`,
      tryIt: 'Sweep ψ through 0°: the cross-spectrum passes through zero when the force is along x alone.',
    },
    {
      title: 'What the detector sees',
      plots: ['optical', 'traces'], cam: 'optics',
      text: () => 'The balanced detectors record photocurrents, here in units of shot noise, and the time traces are the simulated motion at the present parameters. The detection floor decides which of the lines can be measured at all.',
      tryIt: 'Click the monitor to open the plots in a window, then use its ⚙ settings to put the optical and motional spectra side by side on a tab of your own.',
    },
  ],
  coherent_scattering_cavity: [
    {
      title: 'Light scattered into a cavity',
      preset: 'quickstart_2x2', cam: 'bench', plots: ['optical', 'motional'],
      text: (t) => `Each particle scatters tweezer light into the cavity mode (κ/2π = ${n(t.kappa_kHz, 4)} kHz). The scattered field carries the motion out, and acts back on it: the lines of the cavity output are the mechanical modes, shifted and broadened by the cavity.`,
      tryIt: 'Move the homodyne angle and watch the lines of the output change shape while the motion itself does not.',
    },
    {
      title: 'Detuning',
      preset: 'quickstart_2x2', set: [['sl-delta', -300]], plots: ['motional', 'eigen'], cam: 'monitor',
      holds: (t) => t.is_stable,
      text: (t) => `Detuned to the red, at Δ/2π = ${n(t.delta_kHz)} kHz, the cavity takes energy out of every mode: the slowest decays at ${n(-t.max_growth_rate)} s⁻¹, and the eigenvalue plot shows all of them left of zero.`,
      tryIt: 'Drag Δ towards zero: with two particles one eigenvalue crosses to the right well before resonance.',
    },
    {
      title: 'Where the particle sits',
      preset: 'prr5_node', plots: ['optical', 'cross'], cam: 'focus',
      holds: (t) => t.is_stable && Math.abs(t.gxy1_kHz) < 1e-9 && t.n_cav < 1e-6,
      text: (t) => `At the node of the standing wave the cavity is empty of scattered light on average and the coupling is linear in position: g_x/2π = ${n(t.gx1_kHz)} kHz, g_y/2π = ${n(t.gy1_kHz)} kHz, with no direct x–y term (g_xy/2π = ${n(Math.abs(t.gxy1_kHz) < 1e-9 ? 0 : t.gxy1_kHz, 2)} kHz).`,
      tryIt: 'Move the standing-wave phase Φ away from 0.5π: g_xy appears, and the cross-spectrum of x and y cancels near 0.248π.',
    },
    {
      title: 'Two particles, one mode',
      preset: 'unstable_90', plots: ['eigen', 'motional'], cam: 'monitor',
      holds: (t, p) => !t.is_stable && p.delta_kHz < 0,
      text: (t) => `Two particles couple to each other through the cavity, and the phase φ₂ between their tweezers sets how. At φ₂ = 90° one mode grows, at ${n(t.max_growth_rate)} s⁻¹, although the cavity is red-detuned.`,
      tryIt: 'Turn φ₂ and find the two edges of the unstable band.',
    },
    {
      title: 'A comb of particles',
      preset: 'prr8_4p', plots: ['motional', 'optical'], cam: 'bench',
      holds: (t) => t.is_stable && t.dimensions.length === 8,
      text: (t) => `Four particles with a comb of mechanical frequencies share the cavity mode. Their motions hybridise into collective modes; the slowest of them decays at ${n(-t.max_growth_rate)} s⁻¹.`,
      tryIt: 'Load the 8-bead comb: sixteen collective modes now share the cavity, and every one of them still decays.',
    },
  ],
  paul_trap: [
    {
      title: 'Secular motion',
      preset: 'linear_stable', cam: 'bench', plots: ['psd', 'mathieu'],
      text: (t) => `An rf quadrupole confines the charged sphere radially and a dc bias confines it along the axis. The slow, secular motion gives the lines at Ωx/2π = ${n(t.fx_kHz, 4)} kHz and Ωz/2π = ${n(t.fz_kHz, 4)} kHz; the weak pair either side of the drive at ${n(t.f_rf_kHz)} kHz are its micromotion sidebands.`,
      tryIt: 'Raise the rf frequency: q falls as 1/Ω_rf², and the secular lines move down.',
    },
    {
      title: 'The Mathieu q',
      preset: 'linear_stable', set: [['sl-vrf', 400]], plots: ['psd', 'mathieu'], cam: 'monitor',
      holds: (t) => t.is_stable,
      text: (t) => `The rf amplitude sets q = ${n(Math.abs(t.q[0]))}. The secular frequency rises with it, to ${n(t.fx_kHz, 4)} kHz, and the operating point on the stability diagram moves towards the end of the first stable region at q = 0.908.`,
      tryIt: 'Keep raising V_rf until the status changes.',
    },
    {
      title: 'Beyond the edge',
      preset: 'linear_stable', set: [['sl-vrf', 570]], plots: ['mathieu', 'psd'], cam: 'focus',
      holds: (t) => !t.is_stable && Math.abs(t.q[0]) > 0.908,
      text: (t) => `At q = ${n(Math.abs(t.q[0]))} the motion is ${t.is_stable ? 'still bounded' : 'no longer bounded: every rf cycle adds to the amplitude, and the particle is lost'}.`,
      tryIt: 'Recover the particle by raising the rf frequency instead of lowering the amplitude.',
    },
    {
      title: 'The dc bias',
      preset: 'linear_stable', set: [['sl-udc', 30]], plots: ['secular', 'mathieu'], cam: 'monitor',
      holds: (t) => t.is_stable && t.a[0] * t.a[2] < 0,
      text: (t) => `The dc bias is the Mathieu a: a_x = ${n(t.a[0])} and a_z = ${n(t.a[2])}, of opposite sign. More bias stiffens the axis (Ωz/2π = ${n(t.fz_kHz, 4)} kHz) and softens the radial motion (Ωx/2π = ${n(t.fx_kHz, 4)} kHz).`,
      tryIt: 'Find the bias at which the two frequencies are equal.',
    },
    {
      title: 'A stray field',
      preset: 'stray_micromotion', plots: ['psd'], cam: 'focus',
      holds: (t) => t.is_stable && t.x_micromotion_um > 0,
      text: (t) => `A static stray field pushes the particle off the rf null, to where the rf field is not zero and shakes it: excess micromotion of ${n(t.x_micromotion_um)} μm amplitude at the drive frequency.`,
      tryIt: 'Set the stray field to zero: the excess micromotion goes with it.',
    },
  ],
  magnetic_trap: [
    {
      title: 'A field zero that holds a sphere',
      preset: 'slezak_thermal', cam: 'bench', plots: ['psd', 'potential'],
      holds: (t) => t.is_levitated,
      text: (t) => `Silica is diamagnetic: it is pushed towards weak field. Between the pole pieces the field vanishes at the centre, and the sphere hangs ${n(Math.abs(t.y_eq_um))} μm below it, where the magnetic force balances its weight. The three lines are those measured by Slezak et al. (2018): ${n(t.fx_Hz, 4)}, ${n(t.fy_Hz, 4)} and ${n(t.fz_Hz, 4)} Hz.`,
      tryIt: 'Lower the gradient and watch the equilibrium sink in the potential plot.',
    },
    {
      title: 'Why three frequencies',
      preset: 'slezak_thermal', plots: ['field', 'potential'], cam: 'focus',
      holds: (t) => t.is_levitated,
      text: (t) => `The transverse frequencies come from the quadrupole part of the field. The axial one, ${n(t.fz_Hz, 4)} Hz, exists only because the pole pieces are near and finite: it is the work of the higher multipoles.`,
      tryIt: 'Increase the centre-to-pole distance: Ωz falls, and Ωx and Ωy approach each other.',
    },
    {
      title: 'Size does not matter',
      preset: 'slezak_thermal', set: [['sl-radius', 5]], plots: ['psd', 'potential'], cam: 'monitor',
      holds: (t) => t.is_levitated && Math.abs(t.fy_Hz - 96.9) < 0.01,
      text: (t, p) => `At a radius of ${n(p.radius_um)} μm the frequencies are the same, since magnetic force and weight both go as the volume. What changes is the depth of the well, now ${n(t.trap_depth_K)} K.`,
      tryIt: 'Change the gravity instead: the frequencies follow.',
    },
    {
      title: 'Ultra-high vacuum',
      preset: 'slezak_uhv', plots: ['psd'], cam: 'monitor',
      holds: (t, p) => t.is_levitated && Math.abs(p.pressure_mbar / 1.33322 - 2e-10) < 1e-12,
      text: (t) => `At 2 × 10⁻¹⁰ Torr the gas damps the motion at ${n(t.gamma_gas_Hz, 2)} Hz. The lines are far narrower than a plot can show, so the lab draws them with a minimum width.`,
      tryIt: 'Raise the pressure until the lines broaden visibly.',
    },
    {
      title: 'A stronger trap, a heavier particle',
      preset: 'hsu_nanodiamond', plots: ['psd', 'field'], cam: 'bench',
      holds: (t) => t.is_levitated,
      text: (t) => `Hsu et al. (2016) held a 28 pg cluster of nanodiamonds in a stronger trap of the same design: ${n(t.fx_Hz, 4)}, ${n(t.fy_Hz, 4)} and ${n(t.fz_Hz, 4)} Hz, with a sag of ${n(Math.abs(t.y_eq_um))} μm.`,
      tryIt: 'Compare the two papers with the Pin and compare option.',
    },
  ],
  two_tone_entanglement: [
    {
      title: 'Two tones, two modes',
      preset: 'entangled_balanced', cam: 'bench', plots: ['en', 'ppt'],
      holds: (t) => t.is_entangled,
      text: (t, p) => `The x and y motions of one particle (${n(p.omega_x_kHz, 5)} and ${n(p.omega_y_kHz, 5)} kHz) are driven through the cavity by a red and a blue tone. At G_+/G_− = ${n(p.ratio)} their steady state is entangled: E_N = ${n(t.E_N)}.`,
      tryIt: 'Move the drive ratio and follow the marker along the E_N curve.',
    },
    {
      title: 'Red cools, blue squeezes',
      preset: 'entangled_balanced', set: [['sl-ratio', 0.05]], plots: ['en', 'ppt'], cam: 'monitor',
      holds: (t) => t.stable && !t.is_entangled,
      text: (t) => `Almost all red: the modes are cold, n_x = ${n(t.nx)}, and separable, E_N = ${n(t.E_N)}. The blue tone is what correlates them, and what heats them.`,
      tryIt: 'Raise G_+/G_− slowly and note where E_N first leaves zero.',
    },
    {
      title: 'The measured system',
      preset: 'deplano2025', plots: ['en', 'ppt'], cam: 'monitor',
      holds: (t) => !t.is_entangled && t.cooperativity < t.threshold_C,
      text: (t) => `With the heating rates measured by Deplano et al. (2025) the quantum cooperativity is ${n(t.cooperativity)}, below the threshold of ${n(t.threshold_C)}: the state is separable at every ratio.`,
      tryIt: 'Lower the heating-rate scale until the curve lifts off zero.',
    },
    {
      title: 'Strong cooperativity',
      preset: 'strong_coop', plots: ['en', 'ppt'], cam: 'focus',
      holds: (t) => t.is_entangled && t.duan_ratio < 1,
      text: (t) => `At a cooperativity of ${n(t.cooperativity)} the entanglement reaches E_N = ${n(t.E_N)}, and the Duan ratio ${n(t.duan_ratio)} is well below one.`,
      tryIt: 'Use the operating-point map to see how wide the entangled region has become.',
    },
    {
      title: 'Too much blue',
      preset: 'parametric_unstable', plots: ['en'], cam: 'bench',
      holds: (t) => !t.stable,
      text: (t) => `Once the blue tone matches the red one the amplification wins over the cooling and there is no steady state${t.stable ? '' : ': the lab marks the system unstable'}.`,
      tryIt: 'Come back below G_+/G_− = 1 and find the largest stable E_N.',
    },
  ],
};

/* ---------------------------------------------------------------------------------------------
 * Voices of "Listen": the mechanical frequencies, transposed into the audible range by one factor.
 *   (telemetry, params) => { factor, voices: [{ name, hz, pan }], unstable, extra? }
 * ------------------------------------------------------------------------------------------- */
export const VOICES = {
  free_space_tweezer: (t) => ({
    factor: 1 / 400,
    voices: [{ name: 'Ωx', hz: 1e3 * t.fx_kHz, pan: -0.7 }, { name: 'Ωy', hz: 1e3 * t.fy_kHz, pan: 0.7 }, { name: 'Ωz', hz: 1e3 * t.fz_kHz, pan: 0 }],
    unstable: false,
  }),
  coherent_scattering_cavity: (t) => ({
    factor: 1 / 400,
    voices: (t.dimensions || []).slice(0, 8).map((d, i) => ({ name: `Ω${d.label}`, hz: 1e3 * d.omega_kHz, pan: /x/.test(d.label) ? -0.6 : 0.6, index: i })),
    unstable: !t.is_stable,
  }),
  paul_trap: (t) => ({
    factor: 1 / 4,
    voices: [{ name: 'Ωx', hz: 1e3 * t.fx_kHz, pan: -0.7 }, { name: 'Ωy', hz: 1e3 * t.fy_kHz, pan: 0.7 }, { name: 'Ωz', hz: 1e3 * t.fz_kHz, pan: 0 }],
    unstable: !t.is_stable,
  }),
  magnetic_trap: (t) => ({
    factor: 5,
    voices: [{ name: 'Ωx', hz: t.fx_Hz, pan: -0.7 }, { name: 'Ωy', hz: t.fy_Hz, pan: 0.7 }, { name: 'Ωz', hz: t.fz_Hz, pan: 0 }],
    unstable: !t.is_levitated,
  }),
  two_tone_entanglement: (t, p) => ({
    factor: 1 / 400,
    voices: [
      { name: 'Ωx', hz: 1e3 * p.omega_x_kHz, pan: -0.7 },
      { name: 'Ωy', hz: 1e3 * p.omega_y_kHz, pan: 0.7 },
      // the entanglement is made audible as a third tone at the mean frequency, as loud as E_N
      { name: 'E_N', hz: 1e3 * t.nu_bar_kHz, pan: 0, level: Math.min(1, 2 * (t.E_N || 0)) },
    ],
    unstable: !t.stable,
  }),
};
