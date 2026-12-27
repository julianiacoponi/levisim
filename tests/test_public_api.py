"""
Pins the package's public export surface

`from levisim import *` is how nearly every notebook imports this package (38 of the 41 in
the uploaded set), so the set of names it provides is load-bearing API. These tests make an
accidental change to it fail the suite rather than surface later as a NameError in a notebook.
"""
import pytest

import levisim
from levisim.core import colours, constants, units


def exported_names(module):
    """The names `from <module> import *` would bind"""
    declared = getattr(module, '__all__', None)
    if declared is not None:
        return set(declared)
    return {n for n in vars(module) if not n.startswith('_')}


def test_every_subpackage_declares_its_export_surface():
    """Each __init__ should say what it exports rather than leaving it to wildcard side effects"""
    import importlib.util

    from levisim import analysis, core, data, physics, simulation
    from levisim.multiphysics import enums, multitrap, utils
    import levisim.multiphysics as multiphysics
    from levisim.physics import fields, interactions
    packages = [core, physics, fields, interactions, data, analysis, simulation, multiphysics, multitrap, enums, utils]
    if importlib.util.find_spec('levisim.web') is not None:      # the web labs are the separate levisim-labs
        from levisim import web
        packages.append(web)
    for package in packages:
        assert hasattr(package, '__all__'), f'{package.__name__} has no __all__'
        assert package.__all__, f'{package.__name__}.__all__ is empty'


def test_multitrap_subpackage_public_exports():
    """Public names and module attributes of levisim.multiphysics.multitrap remain stable."""
    from levisim.multiphysics import multitrap
    from levisim.multiphysics.multitrap import MultiTrap, ΩModel
    from levisim.multiphysics.multitrap.omega_model import ΩModel as ΩModel_from_module
    assert multitrap.__all__ == ['MultiTrap', 'ΩModel']
    assert MultiTrap.__module__ == 'levisim.multiphysics.multitrap'
    assert ΩModel is ΩModel_from_module
    assert multitrap.PHYSICAL_PER_TRAP_KWARGS == ('tweezers', 'beads', 'trap_kwargs')
    assert {multitrap.TIMER, multitrap.PROFILER, multitrap.PROGRESS_BAR} <= {True, False}


def test_data_modules_declare_bounded_surfaces():
    """colours, constants and units are wildcard-imported, so their surface must be declared"""
    assert len(colours.__all__) == 46
    assert len(constants.__all__) == 20
    assert len(units.__all__) == 48


def test_constants_reexports_are_listed():
    """The physical constants are the package's physics symbols and must appear in __all__"""
    for symbol in ['π', 'ħ', 'c', 'kB', 'e', 'u', 'ε0', 'μ0', 'g', 'Avogadro']:
        assert symbol in constants.__all__, symbol


@pytest.mark.parametrize('name', [
    # Core & 1.0 public API surface
    'MultiTrap', 'Trap', 'Cavity', 'Bead', 'Gas', 'Tweezer', 'FocussingOptics', 'Kick',
    'Dimension', 'Simulation', 'FreeSpaceSimulation', 'CavitySimulation', 'RigidBodySimulation',
    'MultiParticleFreeSpaceSimulation', 'Experiment', 'Trace', 'logger', 'configure_logging', 'display_gif',
    'PaulTrap', 'MagneticTrap', 'DarkFocusTweezer', 'VectorialTweezer', 'OpticalBinding', 'MeissnerImagePlane',
    'NonlinearCavityModel', 'output_modes', 'quadrature_squeezing',
    'Sphere', 'Spheroid', 'Ellipsoid', 'Dumbbell', 'Material',
    'mie', 'materials', 'rotation', 'gas_damping', 'coherent_scattering',
    'kHz', 'MHz', 'Hz', 'ms', 'ns', 'mbar', 'fg', 'ħ', 'kB', 'π',
    'QuantumLinearTheoryMethod', 'SpectrumType', 'NoiseVectorType',
    'DEFAULT_gas_kwargs', 'DEFAULT_cavity_kwargs', 'PHASE_DEPENDENT_toy_params',
])
def test_expected_name_is_importable_from_the_top_level(name):
    """`from levisim import *` must keep providing the names notebooks use"""
    assert hasattr(levisim, name), f'levisim.{name} is gone'


def test_star_import_binds_the_names_and_the_units_are_those_of_core():
    """hasattr is not enough: a name outside __all__ resolves as an attribute, but the star import does not bind it"""
    namespace = {}
    exec('from levisim import *', namespace)
    for name in ('MultiTrap', 'Trap', 'Cavity', 'Bead', 'Gas', 'Tweezer', 'FreeSpaceSimulation', 'CavitySimulation', 'PaulTrap',
                 'MagneticTrap', 'DarkFocusTweezer', 'QuantumLinearTheoryMethod', 'kHz', 'mbar', 'ħ', 'kB'):
        assert name in namespace, name
    for module in (units, constants):
        shared = set(module.__all__) & set(levisim.__all__)
        assert len(shared) > 10
        for name in shared:
            assert namespace[name] == getattr(module, name), name


def test_every_lazy_name_resolves():
    """A name that its module does not have would only raise when somebody uses it for the first time"""
    for name in (*levisim._PUBLIC_EXPORTS, *levisim._BACKCOMPAT_EXPORTS):
        assert hasattr(levisim, name), f'levisim.{name}'


def test_submodule_objects_are_not_part_of_the_star_surface():
    """
    `from levisim import *` should not bind submodule objects

    These used to leak in as a side effect of wildcard imports without __all__. They are still
    reachable as levisim.core.units and so on; they are simply no longer dumped into the
    caller's namespace. No notebook in the uploaded set referenced them that way.
    """
    star_surface = exported_names(levisim)
    for submodule in ['colours', 'constants', 'units', 'comparison', 'shelf', 'animations']:
        assert submodule not in star_surface, f'{submodule} is back in the star surface'


def test_lazy_fixtures_stay_out_of_the_star_surface():
    """
    The heavy shelf fixtures must not be in __all__

    `from ... import *` resolves every name in __all__, which would build all 17 MultiTrap
    instances eagerly and defeat the lazy __getattr__. They remain reachable by attribute
    access and by explicit import.
    """
    from levisim.multiphysics.utils import shelf
    for name in shelf._LAZY_ATTRIBUTES:
        assert name not in shelf.__all__, name
        assert hasattr(shelf, name), name


@pytest.mark.parametrize('module_path, class_name', [
    ('levisim.physics.kick', 'Kick'),
    ('levisim.physics.gas', 'Gas'),
    ('levisim.physics.bead', 'Bead'),
    ('levisim.physics.trap', 'Trap'),
    ('levisim.physics.tweezer', 'Tweezer'),
    ('levisim.physics.cavity', 'Cavity'),
    ('levisim.physics.focussing_optics', 'FocussingOptics'),
])
def test_info_and_info_str_convention(module_path, class_name):
    """
    Every physics class pairs an `info` property that prints with an `info_str` that returns

    Both are properties by convention here - `info` is side-effecting, printing `info_str`.
    Kick had BOTH named `info`, so the second shadowed the first: `Kick.info` returned the
    string instead of printing it, and the `self.info_str` the first one referenced never
    existed at all. This pins the convention so the collision cannot come back silently.
    """
    import importlib
    cls = getattr(importlib.import_module(module_path), class_name)
    for attribute in ('info', 'info_str'):
        assert hasattr(cls, attribute), f'{class_name} has no {attribute}'
        assert isinstance(getattr(cls, attribute), property), (
            f'{class_name}.{attribute} is not a property'
        )
