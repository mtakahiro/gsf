"""Locations of gsf's data files (filter curves, IGM coefficients, config.yaml)."""
import os

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def get_config_dir():
    '''
    Returns the directory that holds gsf's data files (``filter/``, ``LAFcoeff.txt``, ``config.yaml``, ...),
    with a trailing separator.

    Looked up in this order:

    1. ``$GSF/config/``, if the environment variable ``GSF`` is set and that directory exists;
    2. ``config/`` installed inside the package (a regular, non-editable ``pip install``);
    3. ``config/`` at the root of the source tree (an editable install or a plain checkout).
    '''
    candidates = []
    env = os.environ.get('GSF')
    if env:
        candidates.append(os.path.join(os.path.expandvars(os.path.expanduser(env)), 'config'))
    candidates.append(os.path.join(_PKG_DIR, 'config'))
    candidates.append(os.path.join(os.path.dirname(_PKG_DIR), 'config'))

    for path in candidates:
        if os.path.isdir(os.path.join(path, 'filter')):
            return os.path.join(path, '')

    raise FileNotFoundError(
        'gsf could not find its data files (the `config/` directory with `filter/`). Looked in: %s. '
        'Reinstall gsf (`pip install .` in the repository).' % ', '.join(candidates))


def get_gsf_dir():
    '''
    Returns the gsf base directory: ``$GSF`` if set, otherwise the directory that contains ``config/``.
    '''
    env = os.environ.get('GSF')
    if env:
        return os.path.expandvars(os.path.expanduser(env))
    return os.path.dirname(os.path.normpath(get_config_dir()))


def filter_file(name, directory=None):
    '''
    Path of the response curve of filter `name` (``<name>.fil``).

    Looked up first in `directory` (e.g. the input file's ``DIR_FILT``, a folder with your own curves),
    then among the curves installed with gsf. So a folder of your own needs only the curves you add or
    replace.
    '''
    fname = '%s.fil'%str(name).strip()
    tried = []
    if directory:
        path = os.path.join(os.path.expandvars(os.path.expanduser(str(directory))), fname)
        if os.path.isfile(path):
            return path
        tried.append(os.path.dirname(path))
    path = os.path.join(get_config_dir(), 'filter', fname)
    if os.path.isfile(path):
        return path
    tried.append(os.path.dirname(path))
    raise FileNotFoundError('Filter response curve %s not found in %s. Put %s in a folder and give that folder as '
                            'DIR_FILT in the input file.'%(fname, ' or '.join(tried), fname))
