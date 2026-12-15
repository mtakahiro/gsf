"""Packaging checks: data-file lookup and consistent dependency lists."""
import os
import re
import tomllib

import pytest

from gsf import paths

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _names(reqs):
    '''Distribution names of requirement strings, normalized (`dust_extinction` == `dust-extinction`).'''
    return {re.split(r'[<>=!~ ;\[]', r.strip(), maxsplit=1)[0].lower().replace('_', '-') for r in reqs if r.strip()}


def test_requirements_txt_matches_pyproject():
    pyproject = os.path.join(REPO, 'pyproject.toml')
    requirements = os.path.join(REPO, 'requirements.txt')
    if not (os.path.exists(pyproject) and os.path.exists(requirements)):
        pytest.skip('not running from a source checkout')
    with open(pyproject, 'rb') as f:
        deps = tomllib.load(f)['project']['dependencies']
    with open(requirements) as f:
        reqs = [line.split('#')[0] for line in f]
    assert _names(reqs) == _names(deps)


def test_config_dir_found_without_gsf_env(monkeypatch):
    monkeypatch.delenv('GSF', raising=False)
    config = paths.get_config_dir()
    assert config.endswith(os.sep)
    for name in ['config.yaml', 'LAFcoeff.txt', 'DLAcoeff.txt', os.path.join('filter', '205.fil')]:
        assert os.path.exists(os.path.join(config, name)), name
    assert os.path.isdir(os.path.join(paths.get_gsf_dir(), 'config'))


def test_config_dir_prefers_gsf_env(monkeypatch, tmp_path):
    (tmp_path / 'config' / 'filter').mkdir(parents=True)
    monkeypatch.setenv('GSF', str(tmp_path))
    assert paths.get_config_dir() == os.path.join(str(tmp_path), 'config', '')
    assert paths.get_gsf_dir() == str(tmp_path)


def test_config_dir_ignores_gsf_env_without_config(monkeypatch, tmp_path):
    # A stale $GSF (no config/ there) falls back to the installed or source-tree data files.
    monkeypatch.setenv('GSF', str(tmp_path))
    assert os.path.isdir(os.path.join(paths.get_config_dir(), 'filter'))
