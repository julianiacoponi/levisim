"""
levisim
=======
A library to simulate the dynamics of levitated particles.

Top-level attributes are loaded lazily (PEP 562) so ``import levisim`` is fast
and avoids pulling in heavy optional or plotting libraries until needed.
"""

from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version('levisim')
except PackageNotFoundError:  # running from a clone that was never installed
    __version__ = '1.0.0rc1'


# Curated public API: symbol -> (module_path, attribute_name_or_None_for_module)
_PUBLIC_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Logging
    'logger': ('levisim.core.logger', 'logger'),
    'configure_logging': ('levisim.core.logger', 'configure_logging'),
    'set_console_level': ('levisim.core.logger', 'set_console_level'),
    'current_log_file': ('levisim.core.logger', 'current_log_file'),
    'LevisimWarning': ('levisim.core.warnings', 'LevisimWarning'),

    # Core constants (Greek/Unicode first-class)
    'π': ('levisim.core.constants', 'π'),
    'ħ': ('levisim.core.constants', 'ħ'),
    'c': ('levisim.core.constants', 'c'),
    'kB': ('levisim.core.constants', 'kB'),
    'e': ('levisim.core.constants', 'e'),
    'u': ('levisim.core.constants', 'u'),
    'ε0': ('levisim.core.constants', 'ε0'),
    'μ0': ('levisim.core.constants', 'μ0'),
    'g': ('levisim.core.constants', 'g'),
    'Avogadro': ('levisim.core.constants', 'Avogadro'),
    'zero_Celsius': ('levisim.core.constants', 'zero_Celsius'),
    'absolute_zero': ('levisim.core.constants', 'absolute_zero'),
    'T_lab': ('levisim.core.constants', 'T_lab'),
    'd_air': ('levisim.core.constants', 'd_air'),
    'ξ_air': ('levisim.core.constants', 'ξ_air'),
    'm_air': ('levisim.core.constants', 'm_air'),
    'shot_noise': ('levisim.core.constants', 'shot_noise'),
    'antinode': ('levisim.core.constants', 'antinode'),
    'halfnode': ('levisim.core.constants', 'halfnode'),
    'node': ('levisim.core.constants', 'node'),

    # Core units (Greek/Unicode first-class)
    'megasamples': ('levisim.core.units', 'megasamples'),
    'degrees': ('levisim.core.units', 'degrees'),
    'metre': ('levisim.core.units', 'metre'),
    'cm': ('levisim.core.units', 'cm'),
    'mm': ('levisim.core.units', 'mm'),
    'μm': ('levisim.core.units', 'μm'),
    'nm': ('levisim.core.units', 'nm'),
    'pm': ('levisim.core.units', 'pm'),
    'second': ('levisim.core.units', 'second'),
    'ms': ('levisim.core.units', 'ms'),
    'μs': ('levisim.core.units', 'μs'),
    'ns': ('levisim.core.units', 'ns'),
    'Hz': ('levisim.core.units', 'Hz'),
    'kHz': ('levisim.core.units', 'kHz'),
    'MHz': ('levisim.core.units', 'MHz'),
    'GHz': ('levisim.core.units', 'GHz'),
    'THz': ('levisim.core.units', 'THz'),
    'hertz': ('levisim.core.units', 'hertz'),
    'kiloHz': ('levisim.core.units', 'kiloHz'),
    'megaHz': ('levisim.core.units', 'megaHz'),
    'gigaHz': ('levisim.core.units', 'gigaHz'),
    'teraHz': ('levisim.core.units', 'teraHz'),
    'kg': ('levisim.core.units', 'kg'),
    'grams': ('levisim.core.units', 'grams'),
    'ng': ('levisim.core.units', 'ng'),
    'pg': ('levisim.core.units', 'pg'),
    'fg': ('levisim.core.units', 'fg'),
    'Watt': ('levisim.core.units', 'Watt'),
    'mW': ('levisim.core.units', 'mW'),
    'Volt': ('levisim.core.units', 'Volt'),
    'mV': ('levisim.core.units', 'mV'),
    'Amp': ('levisim.core.units', 'Amp'),
    'mA': ('levisim.core.units', 'mA'),
    'Newton': ('levisim.core.units', 'Newton'),
    'fN': ('levisim.core.units', 'fN'),
    'aN': ('levisim.core.units', 'aN'),
    'zN': ('levisim.core.units', 'zN'),
    'yN': ('levisim.core.units', 'yN'),
    'bar': ('levisim.core.units', 'bar'),
    'mbar': ('levisim.core.units', 'mbar'),
    'torr': ('levisim.core.units', 'torr'),
    'K': ('levisim.core.units', 'K'),
    'mK': ('levisim.core.units', 'mK'),
    'eV': ('levisim.core.units', 'eV'),
    'keV': ('levisim.core.units', 'keV'),
    'MeV': ('levisim.core.units', 'MeV'),

    # Physics classes & domain modules
    'Bead': ('levisim.physics.bead', 'Bead'),
    'Cavity': ('levisim.physics.cavity', 'Cavity'),
    'DarkFocusTweezer': ('levisim.physics.dark_focus', 'DarkFocusTweezer'),
    'FocussingOptics': ('levisim.physics.focussing_optics', 'FocussingOptics'),
    'FocalExpansion': ('levisim.physics.focal_expansion', 'FocalExpansion'),
    'Gas': ('levisim.physics.gas', 'Gas'),
    'Kick': ('levisim.physics.kick', 'Kick'),
    'Material': ('levisim.physics.material', 'Material'),
    'RefractiveIndexTable': ('levisim.physics.material', 'RefractiveIndexTable'),
    'Particle': ('levisim.physics.particle', 'Particle'),
    'Sphere': ('levisim.physics.particle', 'Sphere'),
    'Ellipsoid': ('levisim.physics.shapes', 'Ellipsoid'),
    'Spheroid': ('levisim.physics.shapes', 'Spheroid'),
    'Cylinder': ('levisim.physics.shapes', 'Cylinder'),
    'Rod': ('levisim.physics.shapes', 'Rod'),
    'Disk': ('levisim.physics.shapes', 'Disk'),
    'Dumbbell': ('levisim.physics.shapes', 'Dumbbell'),
    'TabulatedParticle': ('levisim.physics.tabulated', 'TabulatedParticle'),
    'Trap': ('levisim.physics.trap', 'Trap'),
    'MissingOpticalFieldError': ('levisim.physics.trap', 'MissingOpticalFieldError'),
    'Tweezer': ('levisim.physics.tweezer', 'Tweezer'),
    'VectorialTweezer': ('levisim.physics.vectorial_tweezer', 'VectorialTweezer'),
    'ForceElement': ('levisim.physics.fields.base', 'ForceElement'),
    'HarmonicPotential': ('levisim.physics.fields.elements', 'HarmonicPotential'),
    'Gravity': ('levisim.physics.fields.elements', 'Gravity'),
    'Feedback': ('levisim.physics.fields.elements', 'Feedback'),
    'PhotonRecoil': ('levisim.physics.fields.elements', 'PhotonRecoil'),
    'PaulTrap': ('levisim.physics.fields.electric', 'PaulTrap'),
    'UniformElectricField': ('levisim.physics.fields.electric', 'UniformElectricField'),
    'MagneticTrap': ('levisim.physics.fields.magnetic', 'MagneticTrap'),
    'EddyCurrentDamping': ('levisim.physics.fields.magnetic', 'EddyCurrentDamping'),
    'MeissnerImagePlane': ('levisim.physics.fields.superconducting', 'MeissnerImagePlane'),
    'Interaction': ('levisim.physics.interactions.base', 'Interaction'),
    'Coulomb': ('levisim.physics.interactions.central', 'Coulomb'),
    'NewtonianGravity': ('levisim.physics.interactions.central', 'NewtonianGravity'),
    'Casimir': ('levisim.physics.interactions.central', 'Casimir'),
    'OpticalBinding': ('levisim.physics.interactions.optical_binding', 'OpticalBinding'),
    'mie': ('levisim.physics.mie', None),
    'materials': ('levisim.physics.materials', None),
    'rotation': ('levisim.physics.rotation', None),
    'gas_damping': ('levisim.physics.gas_damping', None),
    'coherent_scattering': ('levisim.physics.coherent_scattering', None),

    # Multiphysics classes, enums, solvers & animation helper
    'MultiTrap': ('levisim.multiphysics.multitrap', 'MultiTrap'),
    'ΩModel': ('levisim.multiphysics.multitrap', 'ΩModel'),
    'Dimension': ('levisim.multiphysics.dimension', 'Dimension'),
    'QuantumLinearTheoryMethod': ('levisim.multiphysics.enums.quantum_linear_theory_method', 'QuantumLinearTheoryMethod'),
    'SpectrumType': ('levisim.multiphysics.enums.spectrum', 'SpectrumType'),
    'NoiseVectorType': ('levisim.multiphysics.enums.noise_vector', 'NoiseVectorType'),
    'output_modes': ('levisim.multiphysics.output_modes', None),
    'quadrature_squeezing': ('levisim.multiphysics.quadrature_squeezing', None),
    'steady_state_covariance': ('levisim.multiphysics.covariance', 'steady_state_covariance'),
    'decoherence_budget': ('levisim.multiphysics.decoherence', 'decoherence_budget'),
    'DecoherenceBudget': ('levisim.multiphysics.decoherence', 'DecoherenceBudget'),
    'MultiToneDrive': ('levisim.multiphysics.multitone', 'MultiToneDrive'),
    'Tone': ('levisim.multiphysics.multitone', 'Tone'),
    'two_tone_steady_state': ('levisim.multiphysics.two_tone', 'two_tone_steady_state'),
    'two_tone_rwa_steady_state': ('levisim.multiphysics.two_tone', 'two_tone_rwa_steady_state'),
    'deplano2025_multitrap': ('levisim.multiphysics.two_tone', 'deplano2025_multitrap'),
    'display_gif': ('levisim.multiphysics.utils.animations', 'display_gif'),
    'animate_spectra': ('levisim.multiphysics.utils.animations', 'animate_spectra'),
    'calculate_phonons_and_temperatures_from_PSD': ('levisim.multiphysics.utils.animations', 'calculate_phonons_and_temperatures_from_PSD'),
    'DEFAULT_gas_kwargs': ('levisim.multiphysics.utils.shelf', 'DEFAULT_gas_kwargs'),
    'DEFAULT_cavity_kwargs': ('levisim.multiphysics.utils.shelf', 'DEFAULT_cavity_kwargs'),
    'DEFAULT_ω_range': ('levisim.multiphysics.utils.shelf', 'DEFAULT_ω_range'),
    'FORTRAN_ω_range': ('levisim.multiphysics.utils.shelf', 'FORTRAN_ω_range'),
    'FORTRAN_toy_params': ('levisim.multiphysics.utils.shelf', 'FORTRAN_toy_params'),
    'OFF_NODE_toy_params_pairs': ('levisim.multiphysics.utils.shelf', 'OFF_NODE_toy_params_pairs'),
    'PHASE_EQUAL_toy_params': ('levisim.multiphysics.utils.shelf', 'PHASE_EQUAL_toy_params'),
    'PHASE_DEPENDENT_toy_params': ('levisim.multiphysics.utils.shelf', 'PHASE_DEPENDENT_toy_params'),

    # Simulation
    'StochasticSimulation': ('levisim.simulation.base', 'StochasticSimulation'),
    'FreeSpaceSimulation': ('levisim.simulation.free_space', 'FreeSpaceSimulation'),
    'MultiParticleFreeSpaceSimulation': ('levisim.simulation.multi_particle', 'MultiParticleFreeSpaceSimulation'),
    'RigidBodySimulation': ('levisim.simulation.rigid_body', 'RigidBodySimulation'),
    'CavitySimulation': ('levisim.simulation.cavity', 'CavitySimulation'),
    'NonlinearCavityModel': ('levisim.simulation.nonlinear_cavity', 'NonlinearCavityModel'),
    'Homodyne': ('levisim.simulation.records', 'Homodyne'),
    'Heterodyne': ('levisim.simulation.records', 'Heterodyne'),
    'PhotonNumber': ('levisim.simulation.records', 'PhotonNumber'),
    'Position': ('levisim.simulation.records', 'Position'),
    'PhaseNoise': ('levisim.simulation.records', 'PhaseNoise'),
    'VoltageConversion': ('levisim.simulation.records', 'VoltageConversion'),

    # Data
    'Trace': ('levisim.data.trace', 'Trace'),
    'TracePair': ('levisim.data.trace', 'TracePair'),
    'Experiment': ('levisim.data.experiment', 'Experiment'),
    'Simulation': ('levisim.data.simulation', 'Simulation'),

    # Analysis
    'SpectralDensityEstimate': ('levisim.analysis.spectral_density_estimate', 'SpectralDensityEstimate'),
    'SpectralDensityTheory': ('levisim.analysis.spectral_density_theory', 'SpectralDensityTheory'),
    'log_negativity': ('levisim.analysis.gaussian_states', 'log_negativity'),
    'duan_criterion': ('levisim.analysis.gaussian_states', 'duan_criterion'),
    'symplectic_eigenvalues': ('levisim.analysis.gaussian_states', 'symplectic_eigenvalues'),
    'mean_phonon_numbers': ('levisim.analysis.gaussian_states', 'mean_phonon_numbers'),
    'is_entangled': ('levisim.analysis.gaussian_states', 'is_entangled'),
    'is_physical': ('levisim.analysis.gaussian_states', 'is_physical'),
    'purity': ('levisim.analysis.gaussian_states', 'purity'),
    'von_neumann_entropy': ('levisim.analysis.gaussian_states', 'von_neumann_entropy'),
}

# Backwards-compatible lazy symbols NOT in __all__ (avoids polluting `from levisim import *`
# and deliberately excludes mutable Parameter instances like `air_pressure`).
_BACKCOMPAT_EXPORTS: dict[str, tuple[str, str]] = {
    # Lazy shelf fixtures
    'FORTRAN_8x2': ('levisim.multiphysics.utils.shelf', 'FORTRAN_8x2'),
    'PHASE_EQUAL_xy_dict': ('levisim.multiphysics.utils.shelf', 'PHASE_EQUAL_xy_dict'),
    'PHASE_DEPENDENT_xy_dict': ('levisim.multiphysics.utils.shelf', 'PHASE_DEPENDENT_xy_dict'),
    'DEFAULT_Ω_model_pairs': ('levisim.multiphysics.utils.shelf', 'DEFAULT_Ω_model_pairs'),
    'DEFAULT_Ω_model_equal_spacing': ('levisim.multiphysics.utils.shelf', 'DEFAULT_Ω_model_equal_spacing'),
    'DEFAULT_Ω_model_equal_spacing_simple': ('levisim.multiphysics.utils.shelf', 'DEFAULT_Ω_model_equal_spacing_simple'),
    'FORTRAN_Ω_model_pairs': ('levisim.multiphysics.utils.shelf', 'FORTRAN_Ω_model_pairs'),
    'FORTRAN_Ω_model_equal_spacing_simple': ('levisim.multiphysics.utils.shelf', 'FORTRAN_Ω_model_equal_spacing_simple'),
    'OFF_NODE_toy_params_equal_spacing': ('levisim.multiphysics.utils.shelf', 'OFF_NODE_toy_params_equal_spacing'),
    'OFF_NODE_toy_params_equal_spacing_simple': ('levisim.multiphysics.utils.shelf', 'OFF_NODE_toy_params_equal_spacing_simple'),
    'latex_ω_units': ('levisim.multiphysics.utils.shelf', 'latex_ω_units'),
    # Core helpers
    'apply_filter': ('levisim.core.utils', 'apply_filter'),
    'calculate_contrast': ('levisim.core.utils', 'calculate_contrast'),
    'generate_time_array': ('levisim.core.utils', 'generate_time_array'),
    'time_slice': ('levisim.core.utils', 'time_slice'),
    'save_variable_to_pickle': ('levisim.core.utils', 'save_variable_to_pickle'),
    'load_variable_from_pickle': ('levisim.core.utils', 'load_variable_from_pickle'),
    'set_plt_rcParams_to_xmgrace_style': ('levisim.core.plotting', 'set_plt_rcParams_to_xmgrace_style'),
    'set_plt_rcParams_to_dark_style': ('levisim.core.plotting', 'set_plt_rcParams_to_dark_style'),
    'get_latex_doc_lims': ('levisim.core.plotting', 'get_latex_doc_lims'),
    'LATEX_FIG_WIDTH': ('levisim.core.plotting', 'LATEX_FIG_WIDTH'),
    # Kick helpers
    'generate_kick_list': ('levisim.physics.kick', 'generate_kick_list'),
    'cross_check_kick_indices': ('levisim.physics.kick', 'cross_check_kick_indices'),
    'find_kicks': ('levisim.physics.kick', 'find_kicks'),
    'polarisation_matrix': ('levisim.physics.focal_expansion', 'polarisation_matrix'),
    # Multiphysics extras
    'HybridisationTerm': ('levisim.multiphysics.hybridisation', 'HybridisationTerm'),
    'Parameter': ('levisim.multiphysics.enums.parameter', 'Parameter'),
    'ParameterType': ('levisim.multiphysics.enums.parameter', 'ParameterType'),
    'quadrature_drift_matrix': ('levisim.multiphysics.covariance', 'quadrature_drift_matrix'),
    'quadrature_diffusion_matrix': ('levisim.multiphysics.covariance', 'quadrature_diffusion_matrix'),
    'quadrature_matrices': ('levisim.multiphysics.covariance', 'quadrature_matrices'),
    'subsystem_log_negativity': ('levisim.multiphysics.two_tone_traps', 'subsystem_log_negativity'),
    'particle_log_negativity': ('levisim.multiphysics.covariance', 'particle_log_negativity'),
    'covariance_evolution': ('levisim.multiphysics.covariance', 'covariance_evolution'),
    'evolve_covariance': ('levisim.multiphysics.covariance', 'evolve_covariance'),
    'product_state_covariance': ('levisim.multiphysics.covariance', 'product_state_covariance'),
    'dimension_covariance': ('levisim.multiphysics.covariance', 'dimension_covariance'),
    'DEPLANO2025': ('levisim.multiphysics.two_tone', 'DEPLANO2025'),
    'TwoToneSteadyState': ('levisim.multiphysics.two_tone', 'TwoToneSteadyState'),
    'PeriodicSteadyState': ('levisim.multiphysics.multitone', 'PeriodicSteadyState'),
    'QuadraticPotential': ('levisim.multiphysics.multitone', 'QuadraticPotential'),
    'CavityGeometry': ('levisim.multiphysics.two_tone_traps', 'CavityGeometry'),
    'TweezerOptics': ('levisim.multiphysics.two_tone_traps', 'TweezerOptics'),
    'TweezerTone': ('levisim.multiphysics.two_tone_traps', 'TweezerTone'),
    'TrapModel': ('levisim.multiphysics.two_tone_traps', 'TrapModel'),
    'tweezer_trap': ('levisim.multiphysics.two_tone_traps', 'tweezer_trap'),
    'common_cavity_field': ('levisim.multiphysics.two_tone_traps', 'common_cavity_field'),
    'deplano2025_tweezer': ('levisim.multiphysics.two_tone_traps', 'deplano2025_tweezer'),
    # Gaussian states extras
    'optimised_duan_criterion': ('levisim.analysis.gaussian_states', 'optimised_duan_criterion'),
    'partial_transpose': ('levisim.analysis.gaussian_states', 'partial_transpose'),
    'reduced_covariance': ('levisim.analysis.gaussian_states', 'reduced_covariance'),
    'thermal_covariance': ('levisim.analysis.gaussian_states', 'thermal_covariance'),
    'squeezed_thermal_covariance': ('levisim.analysis.gaussian_states', 'squeezed_thermal_covariance'),
    'two_mode_squeezed_vacuum': ('levisim.analysis.gaussian_states', 'two_mode_squeezed_vacuum'),
    'gaussian_discord': ('levisim.analysis.gaussian_states', 'gaussian_discord'),
    'mutual_information': ('levisim.analysis.gaussian_states', 'mutual_information'),
    'negativity': ('levisim.analysis.gaussian_states', 'negativity'),
    'symplectic_form': ('levisim.analysis.gaussian_states', 'symplectic_form'),
    'symplectic_occupations': ('levisim.analysis.gaussian_states', 'symplectic_occupations'),
    'rotate_transverse_axes': ('levisim.analysis.gaussian_states', 'rotate_transverse_axes'),
}

__all__ = list(_PUBLIC_EXPORTS)


def __getattr__(name: str):
    """Lazily resolve top-level public exports and backwards-compatible symbols (PEP 562)."""
    if name in _PUBLIC_EXPORTS:
        module_path, attr = _PUBLIC_EXPORTS[name]
        module = _import_module(module_path)
        value = module if attr is None else getattr(module, attr)
        globals()[name] = value
        return value
    if name in _BACKCOMPAT_EXPORTS:
        module_path, attr = _BACKCOMPAT_EXPORTS[name]
        module = _import_module(module_path)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_PUBLIC_EXPORTS))
