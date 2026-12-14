"""gsf

Package entry point for gsf (Galactic SED Fitting).

This module exposes package metadata and performs minimal runtime
initialization.
"""
import re

try:
    from .version import __version__
except ImportError:  # e.g. running from a source tree that was never built/installed
    try:
        from importlib.metadata import version as _dist_version
        __version__ = _dist_version("gsf")
    except Exception:
        __version__ = "unknown"

# Short git hash, if the version string carries one (e.g. "2.1.0.dev3+g1a2b3c4").
__version_commit__ = ""
_regex_git_hash = re.compile(r".*\+g(\w+)")
_match = _regex_git_hash.match(__version__)
if _match:
    __version_commit__ = _match.group(1)

__author__ = "Takahiro Morishita"
__email__ = "morishita@astr.tohoku.ac.jp"
__credits__ = "Tohoku University"

package = 'gsf'

print('Welcome to %s version %s'%(package,__version__))

import matplotlib as mat
mat.rcParams['font.family'] = 'StixGeneral'
