"""Filter curves: a folder of your own (DIR_FILT) first, then the curves installed with gsf."""
import os

import pytest

from gsf.paths import filter_file, get_config_dir


def test_installed_filter_without_any_setting(monkeypatch):
    monkeypatch.delenv('GSF', raising=False)
    path = filter_file('205')
    assert os.path.isfile(path) and path.endswith(os.path.join('filter', '205.fil'))


def test_own_folder_first_then_installed(tmp_path):
    (tmp_path / '205.fil').write_text('1 10000 1\n2 11000 1\n')   # replaces an installed curve
    (tmp_path / '9999.fil').write_text('1 10000 1\n2 11000 1\n')  # a new curve
    assert filter_file('205', str(tmp_path)) == str(tmp_path / '205.fil')
    assert filter_file(9999, str(tmp_path)) == str(tmp_path / '9999.fil')
    # Not in the folder: the installed one.
    assert filter_file('206', str(tmp_path)) == os.path.join(get_config_dir(), 'filter', '206.fil')


def test_missing_filter_says_how_to_add_it(tmp_path):
    with pytest.raises(FileNotFoundError, match='DIR_FILT'):
        filter_file('no_such_filter', str(tmp_path))
