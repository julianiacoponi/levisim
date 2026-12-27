"""
The Python examples of the documentation: every page runs when its examples are pasted in order into one session, warns only
about what the page is about, and gives the numbers that stand in the comments
"""
import re
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(path.relative_to(REPO_ROOT).as_posix()
               for path in [*REPO_ROOT.glob('docs/**/*.md'), *REPO_ROOT.glob('*README.md'), REPO_ROOT / 'fortran' / 'README.md']
               if path.is_file() and '_build' not in path.parts and '```python' in path.read_text(encoding='utf-8'))
# (the listings in levisim/ga/README.md are lines of the library itself)

# parts of the messages that the examples of a page may cause
WARNINGS = {
    'docs/concepts/stability.md': ['have a positive real part'],                # the page is about this system
    'docs/guide/dark_focus.md': ['Kn = ', 'does not resolve the damping'],      # a liquid, as the page explains
    'docs/showcase.md': ['axes z1 are left out', 'have a positive real part'],  # published models with two axes; a sweep across the threshold
}
# the numbers in the comments: expression, value, relative tolerance
NUMBERS = {
    'README.md': [('n', [139, 161, 76, 486], 7e-3)],
    'docs/concepts/particles_and_materials.md': [('FUSED_SILICA.n(1064 * nm)', 1.44963, 4e-6), ('GOLD.εr(1550 * nm).real < 0', True, 0)],
    'docs/concepts/rotation.md': [('mt.labels == ["x1", "y1", "z1", "α1", "γ1"]', True, 0), ('trap.Ωθ["β"]', 0, 0)],
    'docs/concepts/stability.md': [('mtrap.is_stable', False, 0), ('mtrap.unstable_modes[0][0] / kHz', 134.92, 1e-4),
                                   ('mtrap.unstable_modes[0][1]', 2676.7, 1e-4)],
    'docs/guide/magnetic_levitation.md': [('h0 / μm', 334, 2e-3)],
    'docs/guide/paul_traps.md': [('r[0] / nm', -0.09, 0.06),
                                 ('offset.excess_micromotion_amplitude(r - offset.centre, bead, extra_stiffness=K)[0] / nm', 13.5, 5e-3)],
    'docs/guide/stochastic_simulations.md': [('trap.T_eff["x"]', 1.235, 5e-4), ('Sxx.temperature_via_fit', 1.209, 1e-3)],
    'docs/guide/two_tone_entanglement.md': [('res.E_N', 0.18, 0.03)],
    'docs/guide/vector_beams.md': [('[trap.Ωx / kHz, trap.Ωz / kHz, pushed.linearisation_point[2] / nm]', [61.1, 24.1, 194], 3e-3),
                                   ('[rates["x"], rates["z"]]', [2.4e4, 9.0e4], 2e-2)],
}


@pytest.mark.skipif(not (REPO_ROOT / 'docs').is_dir(), reason='docs/ not present (e.g. sdist/wheel run)')
def test_every_page_with_examples_is_found():
    assert len(PAGES) >= 22
    assert set(WARNINGS) | set(NUMBERS) <= set(PAGES)


@pytest.mark.slow
@pytest.mark.parametrize('page', PAGES)
def test_the_examples_of_a_page_run_in_order(page, tmp_path, monkeypatch):
    blocks = re.findall(r'```python\n(.*?)```', (REPO_ROOT / page).read_text(encoding='utf-8'), re.S)
    assert blocks
    from levisim.simulation.backends import numba_available
    if not numba_available() and any(re.search(r'Simulation\(|\.simulate\(', block) for block in blocks):
        pytest.skip('the simulations of this page take minutes without numba')
    monkeypatch.chdir(tmp_path)
    if any('levisim_fortran' in block for block in blocks):
        if not list((REPO_ROOT / 'fortran' / 'build' / 'lib').glob('liblevisim*')):
            pytest.skip('the Fortran library is not built (make -C fortran)')
        monkeypatch.chdir(REPO_ROOT)      # these examples start from the folder of the repository, and write no files
    import matplotlib.pyplot as plt

    from levisim.core.warnings import LevisimWarning
    namespace = {'__name__': '__main__'}
    try:
        with plt.rc_context(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for number, block in enumerate(blocks, 1):
                exec(compile(block, f'{page}, example {number}', 'exec'), namespace)
            messages = [str(warning.message) for warning in caught if issubclass(warning.category, (LevisimWarning, RuntimeWarning))]
            for expression, value, tolerance in NUMBERS.get(page, []):
                result = eval(expression, namespace)
                result = [result] if not isinstance(value, list) else result
                value = [value] if not isinstance(value, list) else value
                assert list(result) == pytest.approx(value, rel=tolerance, abs=0), expression
    finally:
        plt.close('all')
    expected = WARNINGS.get(page, [])
    unexpected = [message for message in messages if not any(part in message for part in expected)]
    assert not unexpected, unexpected[:3]
    assert all(any(part in message for message in messages) for part in expected), 'the page no longer warns: update WARNINGS'
