"""The documentation lists every keyword of the configuration file."""
import ast
import os
import re

import gsf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(gsf.__file__)))
PARAMS_RST = os.path.join(ROOT, 'docs', 'parameters.rst')


def _accepted_keywords():
    '''Keywords of `Mainbody.config_params`, read from the source.'''
    src = open(os.path.join(ROOT, 'gsf', 'fitting.py')).read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Attribute) and t.attr == 'config_params' for t in node.targets):
            config = ast.literal_eval(node.value)
            return sorted(set(sum(config.values(), [])))
    raise AssertionError('config_params not found in fitting.py')


def _documented_keywords():
    text = open(PARAMS_RST).read()
    return set(re.findall(r'``([^`]+)``', text))


def test_every_keyword_is_documented():
    if not os.path.exists(PARAMS_RST):
        import pytest
        pytest.skip('docs not available (installed package)')
    missing = [key for key in _accepted_keywords() if key not in _documented_keywords()]
    assert not missing, 'Keywords missing from docs/parameters.rst: %s'%missing


def test_keyword_index_is_complete():
    if not os.path.exists(PARAMS_RST):
        import pytest
        pytest.skip('docs not available (installed package)')
    text = open(PARAMS_RST).read()
    index = text[text.index('Keyword index\n'):]
    in_index = set(re.findall(r'``([^`]+)``', index))
    missing = [key for key in _accepted_keywords() if key not in in_index]
    assert not missing, 'Keywords missing from the keyword index (run python docs/make_keyword_index.py): %s'%missing
