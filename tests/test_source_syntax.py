"""
Every source file compiles cleanly with warnings treated as errors.

Invalid escape sequences such as '\\D' in a normal string are a SyntaxWarning since Python 3.12 and
will be a SyntaxError in a future Python, so LaTeX in strings and docstrings must use raw strings.
"""

import ast
import doctest
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_source_files_compile_without_warnings():
    roots = [REPO_ROOT / folder for folder in ('levisim', 'tests', 'docs') if (REPO_ROOT / folder).is_dir()]
    files = sorted(
        path for root in roots for path in root.rglob('*.py')
        if '_build' not in path.parts
    )
    assert len(files) > 40
    failures = []
    for path in files:
        source = path.read_text(encoding='utf-8')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            try:
                compile(source, str(path), 'exec')
            except Exception as exc:
                failures.append(f'{path.relative_to(REPO_ROOT)}: {exc}')
    assert not failures, '\n'.join(failures)


def test_docstrings_parse_as_doctests():
    """`pytest --doctest-modules` can collect levisim: no docstring has a malformed '>>>' line"""
    failures = []
    for path in sorted((REPO_ROOT / 'levisim').rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                docstring = ast.get_docstring(node, clean=False)
                if docstring:
                    try:
                        doctest.DocTestParser().get_examples(docstring, name=str(path))
                    except ValueError as exc:
                        failures.append(f'{path.relative_to(REPO_ROOT)}: {exc}')
    assert not failures, '\n'.join(failures)


def test_every_warning_can_be_filtered_and_points_at_the_line_of_the_user():
    """warnings.warn(message, LevisimWarning, stacklevel=user_stacklevel()): one class to filter, and a line outside levisim"""
    found, others = 0, []
    for path in sorted((REPO_ROOT / 'levisim').rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in ('warnings.warn', 'warn'):
                found += 1
                arguments = {'category': 'UserWarning', 'stacklevel': '1'}
                arguments |= {name: ast.unparse(value) for name, value in zip(('message', 'category', 'stacklevel'), node.args)}
                arguments |= {keyword.arg: ast.unparse(keyword.value) for keyword in node.keywords}
                if (arguments['category'], arguments['stacklevel']) != ('LevisimWarning', 'user_stacklevel()'):
                    others.append((path.relative_to(REPO_ROOT).as_posix(), arguments['category']))
    assert found > 50
    assert others == [('levisim/data/simulation.py', 'DeprecationWarning')]     # the alias Simulation, until levisim 2.0
