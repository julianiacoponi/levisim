"""Compares the browser engine of a web lab with the server's, number by number.

From a generic setting every control is changed once, alone, and both engines have to agree in every number that they return.
A control that one engine ignores, or takes with a wrong factor or sign, then shows up.
"""

import json

import numpy as np
from conftest import node_json


def browser(engine, function, settings):
    """The answers of one engine file (``function`` of the module ``engine``) to a list of settings, in one node process"""
    return node_json(f"""
    import {{ {function} as run }} from {json.dumps(engine.as_uri())};
    console.log(JSON.stringify(JSON.parse(process.argv[1]).map(p => run(p))));
    """, json.dumps(settings))


def numbers(answer, prefix=''):
    """
    {path: array} of every number, truth value and curve of an answer; what does not exist (None) is NaN. The motions of a
    list are named by their labels, and eigenvalues, which each engine finds in its own order, are sorted.
    """
    found = {}
    for key, value in answer.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            if 'label' in value[0]:
                value = {item['label']: item for item in value}
            else:
                value = dict(enumerate(sorted(value, key=lambda λ: [round(λ[part], 6) for part in sorted(λ)])))   # imaginary part first
        if isinstance(value, dict):
            found.update(numbers(value, f'{prefix}{key}.'))
        elif not isinstance(value, str) and not (isinstance(value, list) and value and isinstance(value[0], str)):
            found[prefix + key] = np.atleast_1d(np.array(value, dtype=float))
    return found


def differences(js, py, rounding=1e-14, only_in_the_browser=()):
    """{path: largest relative difference}, point by point, apart from the rounding of the largest number of a curve"""
    js, py = numbers(js), numbers(py)
    alone = {path for path in js.keys() ^ py.keys() if not path.startswith(only_in_the_browser)}
    assert not alone, f'only one engine returns {sorted(alone)}'
    found = {}
    for path in js.keys() & py.keys():
        a, b = js[path], py[path]
        assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)), path
        excess = np.maximum(np.abs(a - b) - rounding * np.nanmax(np.abs(b), initial=0.0), 0.0)
        found[path] = float(np.nanmax(excess / (np.abs(b) + 1e-300), initial=0.0))
    return found


def assert_engines_agree_in_every_control(engine, function, core, setting, changes, rtol, only_in_the_browser=()):
    """Compares both engines at a setting and after each change of it, and checks that every change has an effect"""
    settings = [setting] + [{**setting, **change} for change in changes]
    first = numbers(core(setting))
    for change, p, js in zip([{}] + changes, settings, browser(engine, function, settings), strict=True):
        py = core(p)
        wrong = {path: d for path, d in differences(js, py, only_in_the_browser=only_in_the_browser).items() if d > rtol}
        assert not wrong, (change, sorted(wrong.items(), key=lambda item: -item[1])[:4])
        if change:
            now = numbers(py)
            moved = [first[k].shape != now[k].shape or np.nanmax(np.abs(now[k] - first[k]) / (np.abs(first[k]) + 1e-300), initial=0.0) > 1e-3
                     for k in first.keys() & now.keys()]
            assert any(moved), f'{change} changes nothing'
