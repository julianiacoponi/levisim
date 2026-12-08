// The papers that the web labs are built on, cited everywhere as "First Author Year", with their
// DOIs and author lists (checked against Crossref, Dec 2026). `labs` lists the labs that use each paper
// and `use` says what they take from it. `kind` sorts them: experiments (measured in a laboratory),
// proposals (theory that proposes a scheme) and foundations (the theory, methods and data the models
// are built on). A paper published under CC BY carries its abstract (with its licence); for the others
// `summary` is a short account of our own, so that no text under copyright is copied here.

export const KINDS = [
  { id: 'experiment', name: 'Experiments', blurb: 'measured in a laboratory' },
  { id: 'proposal', name: 'Proposals', blurb: 'theory that proposes a scheme' },
  { id: 'foundation', name: 'Foundations', blurb: 'the theory, methods and data the models are built on' },
];

export const REFERENCES = [
  {
    key: 'Gosling 2024',
    kind: 'experiment',
    authors: 'J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro',
    title: 'Sensing directional noise baths in levitated optomechanics',
    journal: 'Phys. Rev. Research 6, 013129 (2024)',
    doi: '10.1103/PhysRevResearch.6.013129',
    labs: ['free_space_tweezer'],
    use: "The tweezer lab’s four electrodes and its directional force at ±45° follow this experiment; the co-spectra C_xy it plots are the signature of the force’s direction.",
    abstract: "Optomechanical devices are being harnessed as sensors of ultraweak forces for applications ranging from inertial sensing to the search for the elusive dark matter. For the latter, there is a focus on detection of either higher energy single recoils or ultralight, narrow-band sources; a directional signal is expected. However, the possibility of searching for a stochastic stream of weak impulses, or more generally a directional broadband signal, need not be excluded; with this and other applications in mind, we apply Gaussian white noise impulses with a well defined direction Ψ to a levitated nanosphere trapped and 3D cooled in an optical tweezer. We find that cross-correlation power spectra offer a calibration-free distinctive signature of the presence of a directional broadband force and its orientation quadrant, unlike normal power spectral densities (PSDs). We obtain excellent agreement between theoretical and experimental results. With calibration we are able to measure the angle Ψ , akin to a force compass in a plane. We discuss prospects for extending this technique into the quantum regime and compare the expected behavior of quantum baths and classical baths.",
    licence: { name: 'CC BY 4.0', url: 'https://creativecommons.org/licenses/by/4.0/' },
  },
  {
    key: 'Pontin 2023',
    kind: 'experiment',
    authors: 'A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro',
    title: 'Controlling mode orientations and frequencies in levitated cavity optomechanics',
    journal: 'Phys. Rev. Research 5, 013013 (2023)',
    doi: '10.1103/PhysRevResearch.5.013013',
    labs: ['coherent_scattering_cavity'],
    use: "The cavity lab’s node, cancellation and off-node presets, and the mode-orientation axes drawn on particle 1.",
    summary: "Experiment and theory on a nanosphere held by an optical tweezer inside a high-finesse cavity. Coherent scattering into the cavity couples the transverse motions, and the position of the tweezer in the cavity standing wave turns the hybridised normal modes and shifts their frequencies.",
  },
  {
    key: 'Slezak 2018',
    kind: 'experiment',
    authors: 'B. R. Slezak, C. W. Lewandowski, J.-F. Hsu and B. D’Urso',
    title: 'Cooling the motion of a silica microsphere in a magneto-gravitational trap in ultra-high vacuum',
    journal: 'New J. Phys. 20, 063028 (2018)',
    doi: '10.1088/1367-2630/aacac1',
    labs: ['magnetic_trap'],
    use: "The magnetic lab’s default trap: the multipole field of the pole pieces and the particle.",
    summary: "A silica microsphere levitated in a magneto-gravitational trap (permanent magnets and pole pieces hold it against gravity), brought to ultra-high vacuum, with the motion of its centre of mass cooled by feedback.",
  },
  {
    key: 'Hsu 2016',
    kind: 'experiment',
    authors: 'J.-F. Hsu, P. Ji, C. W. Lewandowski and B. D’Urso',
    title: 'Cooling the motion of diamond nanocrystals in a magneto-gravitational trap in high vacuum',
    journal: 'Sci. Rep. 6, 30125 (2016)',
    doi: '10.1038/srep30125',
    labs: ['magnetic_trap'],
    use: "The magnetic lab’s nanodiamond-cluster preset.",
    abstract: "Levitated diamond nanocrystals with nitrogen-vacancy (NV) centres in high vacuum have been proposed as a unique system for experiments in fundamental quantum mechanics, including the generation of large quantum superposition states and tests of quantum gravity. This system promises extreme isolation from its environment while providing quantum control and sensing through the NV centre spin. While optical trapping has been the most explored method of levitation, recent results indicate that excessive optical heating of the nanodiamonds under vacuum may make the method impractical with currently available materials. Here, we study an alternative magneto-gravitational trap for diamagnetic particles, such as diamond nanocrystals, with stable levitation from atmospheric pressure to high vacuum. Magnetic field gradients from permanent magnets confine the particle in two dimensions, while confinement in the third dimension is gravitational. We demonstrate that feedback cooling of the centre-of-mass motion of a trapped nanodiamond cluster results in cooling of one degree of freedom to less than 1 K.",
    licence: { name: 'CC BY 4.0', url: 'https://creativecommons.org/licenses/by/4.0/' },
  },
  {
    key: 'Houlton 2018',
    kind: 'experiment',
    authors: 'J. P. Houlton, M. L. Chen, M. D. Brubaker, K. A. Bertness and C. T. Rogers',
    title: 'Axisymmetric scalable magneto-gravitational trap for diamagnetic particle levitation',
    journal: 'Rev. Sci. Instrum. 89, 125107 (2018)',
    doi: '10.1063/1.5051667',
    labs: ['magnetic_trap'],
    use: "The density and magnetic susceptibility of silica in the magnetic lab (its Table 1).",
    summary: "A magneto-gravitational trap of axisymmetric design for levitating diamagnetic particles, built so that it can be scaled in size.",
  },
  {
    key: 'Deplano 2025',
    kind: 'experiment',
    authors: 'Q. Deplano, A. Pontin, A. Ranfagni, F. Marino and F. Marin',
    title: 'High purity two-dimensional levitated mechanical oscillator',
    journal: 'Nat. Commun. 16, 4215 (2025)',
    doi: '10.1038/s41467-025-59213-3',
    labs: ['two_tone_entanglement'],
    use: "The two-tone lab starts from this experiment’s measured parameters (its Table 1): the frequencies, couplings, cavity linewidth and heating rates.",
    summary: "A nanosphere in an optical tweezer, coupled to a cavity by coherent scattering, with both of its transverse motions cooled at once close to their ground state: a two-dimensional mechanical oscillator in a quantum state of high purity.",
  },
  {
    key: 'Almeida 2023',
    kind: 'experiment',
    authors: 'F. Almeida, I. Sousa, O. Kremer, B. Pinheiro da Silva, D. S. Tasca, A. Z. Khoury, G. Temporão and T. Guerreiro',
    title: 'Trapping microparticles in a structured dark focus',
    journal: 'Phys. Rev. Lett. 131, 163601 (2023)',
    doi: '10.1103/PhysRevLett.131.163601',
    labs: ['dark_focus_tweezer'],
    use: "The dark-focus lab’s optical bottle, its presets, and the measured corner frequency it is compared with.",
    summary: "Silica microspheres trapped in the dark focus of structured light. A Gaussian and a Laguerre–Gauss beam, set against each other by a spatial light modulator, cancel at the focus, and a particle of lower refractive index than the liquid around it is held in the dark. The trap is not harmonic, and the measured position distributions are not Gaussian.",
  },
  {
    key: 'Dania 2024',
    kind: 'experiment',
    authors: 'L. Dania, D. S. Bykov, F. Goschin, M. Teller, A. Kassid and T. E. Northup',
    title: 'Ultrahigh quality factor of a levitated nanomechanical oscillator',
    journal: 'Phys. Rev. Lett. 132, 133602 (2024)',
    doi: '10.1103/PhysRevLett.132.133602',
    labs: ['paul_trap'],
    use: "The Paul lab’s heating by electrode voltage noise.",
    summary: "A charged silica nanoparticle in a linear Paul trap in ultra-high vacuum, with a mechanical quality factor of about 10¹⁰. The heating of its motion is set by the electric-field noise of the electrodes.",
  },
  {
    key: 'Iacoponi 2026',
    kind: 'proposal',
    authors: 'J. H. Iacoponi, M. Rademacher and T. S. Monteiro',
    title: 'Nanoparticle arrays levitated in a cavity for quantum sensing',
    journal: 'Phys. Rev. Research 8, 033286 (2026)',
    doi: '10.1103/wrd3-t5cf',
    labs: ['coherent_scattering_cavity'],
    use: "The cavity lab’s 4- and 8-bead mode-comb presets.",
    abstract: "Levitated nanoparticles are being investigated as ultrasensitive quantum sensors of forces and accelerations, with applications ranging from fundamental physics phenomena such as dark matter or quantum gravity to real-world applications. Attention is now turning to multiparticle regimes, and an important question is whether collective effects offer advantages for sensing. We investigate here the spectral characteristics of collective motion of N trapped nanoparticles interacting via the optical mode of a cavity. We find that the collective motion typically exhibits two generic spectral features: a broad spectral feature, the collective bright mode (CBM), which has been previously studied, and a structure of sharp peaks, the mechanical mode comb (MMC). We can describe all the detailed spectral features of the system, with a simple closed-form expression, by reducing the motion to a one-dimensional generic collective mode, which is […]. We show that the MMC is more advantageous than the usual CBM for increased sensitivity in force sensing. We find that the mechanical comb can autonomously repair loss of “teeth” due to particle loss, a feature that may offer robustness in sensing.",
    licence: { name: 'CC BY 4.0', url: 'https://creativecommons.org/licenses/by/4.0/' },
  },
  {
    key: 'Melo 2020',
    kind: 'proposal',
    authors: 'B. Melo, I. Brandão, B. Pinheiro da Silva, R. B. Rodrigues, A. Z. Khoury and T. Guerreiro',
    title: 'Optical trapping in a dark focus',
    journal: 'Phys. Rev. Applied 14, 034069 (2020)',
    doi: '10.1103/PhysRevApplied.14.034069',
    labs: ['dark_focus_tweezer'],
    use: "The idea the dark-focus lab is built on.",
    summary: "The proposal of the dark focus tweezer: a superposition of a Gaussian and a Laguerre–Gauss beam that cancels at the focus and surrounds it with light, a three-dimensional trap for particles of lower refractive index than the medium.",
  },
  {
    key: 'Leibfried 2003',
    kind: 'foundation',
    authors: 'D. Leibfried, R. Blatt, C. Monroe and D. Wineland',
    title: 'Quantum dynamics of single trapped ions',
    journal: 'Rev. Mod. Phys. 75, 281 (2003)',
    doi: '10.1103/RevModPhys.75.281',
    labs: ['paul_trap'],
    use: "The Paul lab’s Mathieu stability diagram, secular frequencies and micromotion.",
    summary: "A review of single trapped ions. Its account of the Paul trap (Mathieu’s equation, the stability parameters a and q, secular motion and micromotion) is the standard reference.",
  },
  {
    key: 'Cavalleri 2010',
    kind: 'foundation',
    authors: 'A. Cavalleri, G. Ciani, R. Dolesi, M. Hueller, D. Nicolodi, D. Tombolato, S. Vitale, P. J. Wass and W. J. Weber',
    title: 'Gas damping force noise on a macroscopic test body in an infinite gas reservoir',
    journal: 'Phys. Lett. A 374, 3365 (2010)',
    doi: '10.1016/j.physleta.2010.06.041',
    labs: ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap'],
    use: "The gas damping of the particle in the tweezer, cavity, Paul-trap and magnetic labs.",
    summary: "The damping and force noise that a rarefied gas exerts on a test body, from the kinetic theory of the molecules striking it (worked out for the test masses of space-borne gravitational-wave detectors).",
  },
  {
    key: 'Malitson 1965',
    kind: 'foundation',
    authors: 'I. H. Malitson',
    title: 'Interspecimen comparison of the refractive index of fused silica',
    journal: 'J. Opt. Soc. Am. 55, 1205 (1965)',
    doi: '10.1364/JOSA.55.001205',
    labs: ['free_space_tweezer'],
    use: "The refractive index of the silica sphere at the tweezer’s wavelength.",
    summary: "The refractive index of fused silica measured from the ultraviolet to the infrared, with the Sellmeier formula fitted to it.",
  },
  {
    key: 'Simon 2000',
    kind: 'foundation',
    authors: 'R. Simon',
    title: 'Peres-Horodecki separability criterion for continuous variable systems',
    journal: 'Phys. Rev. Lett. 84, 2726 (2000)',
    doi: '10.1103/PhysRevLett.84.2726',
    labs: ['two_tone_entanglement'],
    use: "The two-tone lab’s smallest symplectic eigenvalue of the partial transpose, ν̃_−.",
    summary: "The partial-transpose (Peres–Horodecki) criterion for continuous variables. For two modes in a Gaussian state it is both necessary and sufficient for entanglement.",
  },
  {
    key: 'Duan 2000',
    kind: 'foundation',
    authors: 'L.-M. Duan, G. Giedke, J. I. Cirac and P. Zoller',
    title: 'Inseparability criterion for continuous variable systems',
    journal: 'Phys. Rev. Lett. 84, 2722 (2000)',
    doi: '10.1103/PhysRevLett.84.2722',
    labs: ['two_tone_entanglement'],
    use: "The two-tone lab’s Duan witness.",
    summary: "A sufficient condition for entanglement from the variances of a pair of EPR-like combinations of the two modes’ quadratures.",
  },
  {
    key: 'Vidal 2002',
    kind: 'foundation',
    authors: 'G. Vidal and R. F. Werner',
    title: 'Computable measure of entanglement',
    journal: 'Phys. Rev. A 65, 032314 (2002)',
    doi: '10.1103/PhysRevA.65.032314',
    labs: ['two_tone_entanglement'],
    use: "The two-tone lab’s logarithmic negativity E_N.",
    summary: "The negativity and the logarithmic negativity: measures of entanglement computed from the partial transpose of the state.",
  },
];

/** The papers a lab is built on (all of them when `lab` is empty), experiments first. */
export function referencesFor(lab = '') {
  const order = KINDS.map(k => k.id);
  const list = lab ? REFERENCES.filter(r => r.labs.includes(lab)) : REFERENCES.slice();
  return list.sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind));
}

/** The papers of a lab in groups by kind: [{ kind, name, blurb, papers }], empty groups left out. */
export function referencesByKind(lab = '') {
  const refs = referencesFor(lab);
  return KINDS.map(k => ({ kind: k.id, name: k.name, blurb: k.blurb, papers: refs.filter(r => r.kind === k.id) }))
    .filter(g => g.papers.length);
}

/** The address of a DOI. */
export function doiUrl(doi) {
  return `https://doi.org/${doi}`;
}
