"""
Executes notebooks and compares what they print with the outputs stored in git.

    python notebooks/check_outputs.py                                 every notebook of smoke_list.txt
    python notebooks/check_outputs.py --prefix tutorials/,showcase/   those whose path starts like this
    python notebooks/check_outputs.py notebooks/tutorials/06_parameter_sweeps.ipynb ...
    python notebooks/check_outputs.py --store notebooks/tutorials/06_parameter_sweeps.ipynb

A stored output is a statement about the code. When the code changes and the notebook is not executed
again, the statement is out of date, and a run that only looks for exceptions does not notice. This
script runs each notebook in a fresh kernel, in its own folder and within its time limit, and fails if
a cell raises, if the time limit passes, or if something printed differs from the stored output:

- The words of a line must be the same. Its numbers may differ by `--rtol` (1e-3) of their value, so
  numbers of up to three digits must be the same too.
- On a line about a difference, a residual or an error, numbers below 1e-9 are round-off and count as
  equal.
- A cell can have its own tolerance, as a tag in its metadata: `rtol=0.05` for results that amplify
  round-off, like a chaotic trajectory, and `atol=1e-9` for round-off that its line does not call so.
- Warnings of levisim (`LevisimWarning`) and of numpy (`RuntimeWarning`) are compared like printed
  lines, so a warning that is new, or that no longer appears, is a difference.
- Figures are counted, not compared.
- Lines about run times and sizes of files are left out, and so are cells with the tag `varies`, whose
  output depends on the machine (time per call, versions). Such a cell should contain an `assert` for
  whatever it shows besides. The script prints how many cells it left out.

`--store` writes the new outputs into the notebooks instead, in the form the repository wants: without
execution counts and local paths. Do that when a change of the code changes a result, and read the diff:
the text of the notebook may quote the old number.

The cells of a Fortran notebook are compiled with gfortran, one program per cell, against the modules
that `make -C fortran lib` builds. Notebooks without stored outputs are only executed.

Needs nbclient and ipykernel (`pip install levisim[notebooks]`).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / 'notebooks'
SMOKE_LIST = NOTEBOOKS / 'smoke_list.txt'
DEFAULT_LIMIT = 600     # [s]
DEFAULT_RTOL = 1e-3

NUMBER = re.compile(r'(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')
IMAGINARY_PART = re.compile(r'(?<=[\d.])(?=[-+][\d.]+(?:[eE][-+]?\d+)?j\b)')      # 1.0+0.0j: without a space its sign is a word
DEPENDS_ON_MACHINE = re.compile(r'run ?time|computation time|wall time|inline GIF|\bms per\b|\bms at\b|(?:steps|solves)/s', re.I)
SECONDS_TAKEN = re.compile(r'\bin \d+(?:\.\d+)? s\b')
WARNING = re.compile(r'\b(?:LevisimWarning|RuntimeWarning): .*')
OBJECT = re.compile(r'^[\[(]*(?:<.* at 0x[0-9a-f]+>|Text\()')      # the value of a cell that ends in a plotting command
ROUND_OFF = re.compile(r'relative|residual|differ|\bdiff\b|deviation|error|agree|drift|singular value|max ?\|', re.I)
ROUND_OFF_LEVEL = 1e-9


####################################################################################################
# Comparison
# --------------------------------------------------------------------------------------------------
def printed_lines(cell):
    """
    What a code cell printed, as a list of lines: its standard output, the text of its results and its
    warnings, without the lines about run times
    """
    lines = []
    for output in cell.get('outputs', []):
        if output['output_type'] == 'stream' and output['name'] == 'stderr':
            lines += WARNING.findall(''.join(output['text']))
        elif output['output_type'] == 'stream':
            lines += ''.join(output['text']).split('\n')
        elif output['output_type'] == 'execute_result':
            lines += [line for line in ''.join(output['data'].get('text/plain', '')).split('\n') if not OBJECT.match(line)]
    return [SECONDS_TAKEN.sub('in … s', line.strip()) for line in lines
            if line.strip() and not DEPENDS_ON_MACHINE.search(line)]


def number_of_figures(cell):
    """
    The number of images among the outputs of a code cell
    """
    return sum(any(kind.startswith('image/') for kind in output.get('data', {})) for output in cell.get('outputs', []))


def same_line(stored, fresh, rtol=DEFAULT_RTOL, atol=0.0):
    """
    True if two printed lines have the same words and, within the tolerances, the same numbers
    """
    stored, fresh = IMAGINARY_PART.sub(' ', stored), IMAGINARY_PART.sub(' ', fresh)
    words = [re.sub(r'\s+', ' ', re.sub(r'([\[(|])\s+', r'\1', NUMBER.sub('#', line))) for line in (stored, fresh)]
    if words[0] != words[1]:
        return False
    round_off = ROUND_OFF_LEVEL if ROUND_OFF.search(stored) else 0.0
    for a, b in zip(NUMBER.findall(stored), NUMBER.findall(fresh)):
        a, b = float(a.replace(',', '')), float(b.replace(',', ''))
        largest = max(abs(a), abs(b))
        if abs(a - b) > max(rtol * largest, atol) and largest >= round_off:
            return False
    return True


def tolerance(tags, name, default):
    """
    The value of a cell's tag such as `rtol=0.05`, or `default` if it has none
    """
    return next((float(tag.partition('=')[2]) for tag in tags if tag.startswith(name + '=')), default)


def compare(stored, fresh, rtol=DEFAULT_RTOL):
    """
    The differences between what two versions of a notebook print, as a list of texts
    """
    differences = []
    for index, (old, new) in enumerate(zip(stored['cells'], fresh['cells'])):
        tags = old.get('metadata', {}).get('tags', [])
        if old['cell_type'] != 'code' or 'varies' in tags:
            continue
        tolerances = tolerance(tags, 'rtol', rtol), tolerance(tags, 'atol', 0.0)
        old_lines, new_lines = printed_lines(old), printed_lines(new)
        differences += [f'cell {index}\n    stored: {a}\n    now:    {b}'
                        for a, b in zip(old_lines, new_lines) if not same_line(a, b, *tolerances)]
        if len(old_lines) != len(new_lines):
            longer, which = (old_lines, 'stored') if len(old_lines) > len(new_lines) else (new_lines, 'now')
            differences.append(f'cell {index}: {len(old_lines)} lines stored, {len(new_lines)} now. The first '
                               f'line without a partner ({which}): {longer[min(len(old_lines), len(new_lines))]}')
        if number_of_figures(old) != number_of_figures(new):
            differences.append(f'cell {index}: {number_of_figures(old)} figures stored, {number_of_figures(new)} now')
    return differences


####################################################################################################
# Execution
# --------------------------------------------------------------------------------------------------
def execute_python(path):
    """
    The notebook at `path` with the outputs of a run in a fresh kernel [dict]
    """
    import nbformat
    from ipykernel.compiler import get_tmp_hash_seed, murmur2_x86
    from nbclient import NotebookClient

    os.environ.pop('MPLBACKEND', None)      # a kernel with another backend does not show the figures
    notebook = nbformat.read(path, as_version=4)
    metadata = [dict(cell.metadata) for cell in notebook.cells]
    NotebookClient(notebook, timeout=None, kernel_name='python3', coalesce_streams=True,
                   resources={'metadata': {'path': str(path.parent)}}).execute()

    # a warning names its cell as /tmp/ipykernel_123/456.py, where 456 is a hash of the source
    cell_of = {str(murmur2_x86(cell.source, get_tmp_hash_seed())): index
               for index, cell in enumerate(notebook.cells) if cell.cell_type == 'code'}
    for cell, kept in zip(notebook.cells, metadata):
        cell.metadata = nbformat.from_dict(kept)
        if cell.cell_type != 'code':
            continue
        cell.execution_count = None
        cell.outputs = [output for output in cell.outputs if not (
            output.output_type == 'execute_result' and set(output.data) == {'text/plain'} and OBJECT.match(output.data['text/plain']))]
        for output in cell.outputs:
            if 'execution_count' in output:
                output.execution_count = None
            if output.output_type == 'stream':
                output.text = re.sub(r'\S*ipykernel_\d+/(\d+)\.py', lambda m: f'<cell {cell_of.get(m[1], "?")}>', output.text)
                output.text = re.sub(r'(?:/[^\s:]*)?/(?:site-packages/|(?=levisim/))', '', output.text)
            elif str(output.data.get('text/plain', '')).startswith('<Figure size'):
                output.data['text/plain'] = '<Figure>'
    return json.loads(nbformat.writes(notebook))


def execute_fortran(path):
    """
    The Fortran notebook at `path` with the outputs of its cells, each compiled as one program [dict]
    """
    build = ROOT / 'fortran' / 'build'
    if not (build / 'mod').is_dir():
        subprocess.run(['make', '-C', str(ROOT / 'fortran'), 'lib'], check=True)
    objects = sorted(str(file) for file in (build / 'obj').glob('*.o') if file.name != 'cli.o')
    notebook = json.loads(path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        with tempfile.TemporaryDirectory() as folder:
            source, program = Path(folder) / 'cell.f90', Path(folder) / 'cell'
            source.write_text(f'program cell\n{"".join(cell["source"])}\nend program cell\n', encoding='utf-8')
            subprocess.run(['gfortran', '-O2', '-std=f2008', f'-I{build / "mod"}', str(source), *objects,
                            '-llapack', '-lblas', '-o', str(program)], check=True)
            text = subprocess.run([str(program)], check=True, capture_output=True, text=True).stdout
        cell['outputs'] = [{'name': 'stdout', 'output_type': 'stream', 'text': text.splitlines(True)}] if text else []
    return notebook


def check(path, rtol=DEFAULT_RTOL, store=False):
    """
    Executes one notebook. Stores its outputs if `store`, and otherwise returns how they differ from
    the stored ones as a list of texts, empty if they agree or if none are stored.
    """
    stored = json.loads(path.read_text(encoding='utf-8'))
    language = stored['metadata'].get('language_info', {}).get('name', 'python')
    fresh = execute_fortran(path) if language == 'fortran' else execute_python(path)
    if store:
        fresh['metadata'] = stored['metadata']
        path.write_text(json.dumps(fresh, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        return []
    has_outputs = any(cell.get('outputs') for cell in stored['cells'])
    return compare(stored, fresh, rtol) if has_outputs else []


####################################################################################################
# Command line
# --------------------------------------------------------------------------------------------------
def smoke_list(prefixes=('',)):
    """
    The notebooks of smoke_list.txt whose path starts with one of the prefixes: list of (path, limit [s])
    """
    entries = []
    for line in SMOKE_LIST.read_text(encoding='utf-8').splitlines():
        name, *limit = line.split('#', 1)[0].split() or ['']
        if name and name.startswith(tuple(prefixes)):
            entries.append(((NOTEBOOKS / name).resolve(), int(limit[0]) if limit else DEFAULT_LIMIT))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('notebooks', nargs='*', type=Path, help='notebooks to run (default: those of smoke_list.txt)')
    parser.add_argument('--prefix', default='', help='comma-separated beginnings of the paths in smoke_list.txt')
    parser.add_argument('--rtol', type=float, default=DEFAULT_RTOL, help='relative tolerance of the printed numbers')
    parser.add_argument('--store', action='store_true', help='write the new outputs instead of comparing them')
    parser.add_argument('--one', action='store_true', help=argparse.SUPPRESS)      # one notebook, in this process
    options = parser.parse_args()

    if options.one:
        differences = check(options.notebooks[0], options.rtol, options.store)
        print('\n'.join(differences))
        sys.exit(2 if differences else 0)

    limits = dict(smoke_list())
    if options.notebooks:
        entries = [(path.resolve(), limits.get(path.resolve(), DEFAULT_LIMIT)) for path in options.notebooks]
    else:
        entries = smoke_list([prefix.strip() for prefix in options.prefix.split(',')])

    failures = 0
    for path, limit in entries:
        start = time.perf_counter()
        command = [sys.executable, str(Path(__file__).resolve()), '--one', str(path), '--rtol', str(options.rtol)]
        try:
            run = subprocess.run(command + ['--store'] * options.store, timeout=limit, capture_output=True, text=True)
            details = run.stdout if run.returncode == 2 else run.stderr
            reason = {0: '', 2: 'does not print what is stored'}.get(run.returncode, 'a cell failed')
        except subprocess.TimeoutExpired:
            details, reason = '', f'took longer than {limit} s'
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        left_out = sum('varies' in cell['metadata'].get('tags', []) for cell in cells)
        name = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f'{"FAIL" if reason else "PASS"}  {name}  ({time.perf_counter() - start:.0f} s'
              + (f'; {left_out} of {sum(cell["cell_type"] == "code" for cell in cells)} cells not compared' if left_out else '')
              + ')', flush=True)
        if reason:
            failures += 1
            print(f'::error file={name}::{reason}' if 'GITHUB_ACTIONS' in os.environ else f'      {reason}')
            print(details.rstrip(), flush=True)

    print(f'\n{len(entries) - failures} of {len(entries)} notebooks passed')
    if failures:
        print('If a result has changed on purpose, execute its notebook again with --store and read the text around the numbers.')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
