// The papers that the web labs are built on, cited everywhere as "First Author Year", with their
// DOIs and author lists (checked against Crossref, Dec 2026). `labs` lists the labs that use each paper.

export const REFERENCES = [
  {
    key: 'Pontin 2023',
    authors: 'A. Pontin, H. Fu, J. H. Iacoponi, P. F. Barker and T. S. Monteiro',
    title: 'Controlling mode orientations and frequencies in levitated cavity optomechanics',
    journal: 'Phys. Rev. Research 5, 013013 (2023)',
    doi: '10.1103/PhysRevResearch.5.013013',
    labs: ['coherent_scattering_cavity'],
  },
  {
    key: 'Gosling 2024',
    authors: 'J. M. H. Gosling, A. Pontin, J. H. Iacoponi, P. F. Barker and T. S. Monteiro',
    title: 'Sensing directional noise baths in levitated optomechanics',
    journal: 'Phys. Rev. Research 6, 013129 (2024)',
    doi: '10.1103/PhysRevResearch.6.013129',
    labs: ['free_space_tweezer'],
  },
  {
    key: 'Iacoponi 2026',
    authors: 'J. H. Iacoponi, M. Rademacher and T. S. Monteiro',
    title: 'Nanoparticle arrays levitated in a cavity for quantum sensing',
    journal: 'Phys. Rev. Research 8, 033286 (2026)',
    doi: '10.1103/wrd3-t5cf',
    labs: ['coherent_scattering_cavity'],
  },
  {
    key: 'Slezak 2018',
    authors: 'B. R. Slezak, C. W. Lewandowski, J.-F. Hsu and B. D’Urso',
    title: 'Cooling the motion of a silica microsphere in a magneto-gravitational trap in ultra-high vacuum',
    journal: 'New J. Phys. 20, 063028 (2018)',
    doi: '10.1088/1367-2630/aacac1',
    labs: ['magnetic_trap'],
  },
  {
    key: 'Hsu 2016',
    authors: 'J.-F. Hsu, P. Ji, C. W. Lewandowski and B. D’Urso',
    title: 'Cooling the motion of diamond nanocrystals in a magneto-gravitational trap in high vacuum',
    journal: 'Sci. Rep. 6, 30125 (2016)',
    doi: '10.1038/srep30125',
    labs: ['magnetic_trap'],
  },
  {
    key: 'Deplano 2025',
    authors: 'Q. Deplano, A. Pontin, A. Ranfagni, F. Marino and F. Marin',
    title: 'High purity two-dimensional levitated mechanical oscillator',
    journal: 'Nat. Commun. 16, 4215 (2025)',
    doi: '10.1038/s41467-025-59213-3',
    labs: ['two_tone_entanglement'],
  },
  {
    key: 'Almeida 2023',
    authors: 'F. Almeida, I. Sousa, O. Kremer, B. Pinheiro da Silva, D. S. Tasca, A. Z. Khoury, G. Temporão and T. Guerreiro',
    title: 'Trapping microparticles in a structured dark focus',
    journal: 'Phys. Rev. Lett. 131, 163601 (2023)',
    doi: '10.1103/PhysRevLett.131.163601',
    labs: ['dark_focus_tweezer'],
  },
  {
    key: 'Cavalleri 2010',
    authors: 'A. Cavalleri, G. Ciani, R. Dolesi, M. Hueller, D. Nicolodi, D. Tombolato, S. Vitale, P. J. Wass and W. J. Weber',
    title: 'Gas damping force noise on a macroscopic test body in an infinite gas reservoir',
    journal: 'Phys. Lett. A 374, 3365 (2010)',
    doi: '10.1016/j.physleta.2010.06.041',
    labs: ['free_space_tweezer', 'coherent_scattering_cavity', 'paul_trap', 'magnetic_trap'],
  },
  {
    key: 'Malitson 1965',
    authors: 'I. H. Malitson',
    title: 'Interspecimen comparison of the refractive index of fused silica',
    journal: 'J. Opt. Soc. Am. 55, 1205 (1965)',
    doi: '10.1364/JOSA.55.001205',
    labs: ['free_space_tweezer'],
  },
];

/** The papers a lab is built on (all of them when `lab` is empty). */
export function referencesFor(lab = '') {
  return lab ? REFERENCES.filter(r => r.labs.includes(lab)) : REFERENCES.slice();
}

/** The address of a DOI. */
export function doiUrl(doi) {
  return `https://doi.org/${doi}`;
}
