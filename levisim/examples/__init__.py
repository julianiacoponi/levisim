"""
The notebooks and the Fortran engine that come with ``pip install levisim``.

``levisim-examples`` copies them to a new folder, where they can be opened, changed and built::

    levisim-examples               # to ./levisim-examples
    levisim-examples my_folder

In the repository they are a part of ``notebooks/`` and ``fortran/``. ``setup.py`` puts the files of `EXAMPLES` into the
package, without the stored outputs of the notebooks: these are 20 MB of figures, and the rest is less than 1 MB.
"""
import argparse
import json
import posixpath
import re
import shutil
import sys
from pathlib import Path

# (setup.py runs this file before levisim is installed, so it needs nothing but the standard library)

__all__ = ['EXAMPLES', 'copy_examples', 'main']

EXAMPLES = (
    'fortran/Makefile',
    'fortran/README.md',
    'fortran/src/*.f90',
    'fortran/tests/*.f90',
    'fortran/python/*.py',
    'fortran/benchmark.ipynb',
    'fortran/high_throughput_phase_maps_and_ensembles.ipynb',
    'notebooks/tutorials/*.ipynb',
    'notebooks/showcase/*.ipynb',
    # what the tutorials and showcases leave out: vector beams, a dark focus, a Paul trap, a magnetic trap, optical binding
    'notebooks/optics/focussing_optics_plots.ipynb',
    'notebooks/papers/optics/2023_almeida_dark_focus_trapping_prl.ipynb',
    'notebooks/papers/paul/2020_conangla_hybrid_paul_optical_trap_nano_lett.ipynb',
    'notebooks/papers/magnetic/2018_slezak_magneto_gravitational_trap_njp.ipynb',
    'notebooks/papers/binding/2022_rieser_tunable_optical_binding_science.ipynb',
)

_HERE = Path(__file__).resolve().parent
_ON_GITHUB = 'https://github.com/julianiacoponi/levisim/blob/main/'
_RELATIVE_LINK = re.compile(r'\]\((?![a-zA-Z][a-zA-Z0-9+.-]*:|#|/)([^)\s#]+)(#[^)\s]*)?\)')


def _example_files():
    """The files by their place in the copy, from the installed package or, in a clone, from the repository"""
    root = _HERE if (_HERE / 'notebooks').is_dir() else _HERE.parents[1]
    files = {}
    for pattern in EXAMPLES:
        found = sorted(root.glob(pattern))
        if not found:
            raise FileNotFoundError(f'{root} has no {pattern}')
        files.update((path.relative_to(root).as_posix(), path) for path in found)
    return files


def _without_outputs(name, text, files):
    """The text of a notebook without its stored outputs, or of a page. Links to files that are not copied lead to GitHub"""
    def link(match):
        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), match[1]))
        return match[0] if target in files else f']({_ON_GITHUB}{target}{match[2] or ""})'

    if not name.endswith('.ipynb'):
        return _RELATIVE_LINK.sub(link, text)
    notebook = json.loads(text)
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell.update(execution_count=None, outputs=[])
        else:
            cell['source'] = _RELATIVE_LINK.sub(link, ''.join(cell['source'])).splitlines(keepends=True)
    return json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'


def _write_examples(folder):
    """Writes the files to `folder` and returns their names (setup.py calls this with a folder of the package it builds)"""
    files = _example_files()
    for name, source in files.items():
        target = Path(folder, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix in ('.ipynb', '.md'):
            target.write_text(_without_outputs(name, source.read_text(encoding='utf-8'), files), encoding='utf-8', newline='\n')
        else:
            shutil.copyfile(source, target)
    return list(files)


def copy_examples(folder='levisim-examples'):
    """Copies the notebooks and the Fortran engine to `folder`, which must not exist yet, and returns their names"""
    if Path(folder).exists():
        raise FileExistsError(f'{folder} exists already: name another folder')
    return _write_examples(folder)


def main(argv=None):
    """Command-line entry point for ``levisim-examples``."""
    parser = argparse.ArgumentParser(
        prog='levisim-examples',
        description='Copy the notebooks and the Fortran engine that come with levisim to a new folder.',
    )
    parser.add_argument('folder', nargs='?', default='levisim-examples', help='the folder to create (default: %(default)s)')
    folder = parser.parse_args(argv).folder
    try:
        names = copy_examples(folder)
    except FileExistsError as error:
        parser.error(str(error))
    sys.stdout.write(
        f'Copied {sum(name.endswith(".ipynb") for name in names)} notebooks and the Fortran engine to {Path(folder).resolve()}\n\n'
        f'To open the notebooks:\n    pip install "levisim[fast,notebooks]"\n    jupyter lab "{folder}"\n\n'
        f'To build the Fortran engine (needs gfortran and LAPACK):\n    make -C "{folder}/fortran"\n')
    return 0
