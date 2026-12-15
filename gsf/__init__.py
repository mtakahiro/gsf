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
        # The distribution is `gsf-sed` on PyPI (the name `gsf` belongs to another project); the import name is `gsf`.
        __version__ = _dist_version("gsf-sed") or "unknown"  # None with stale/broken build metadata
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


import matplotlib as mat
# STIX ships with matplotlib, so figures look the same on every system. Use it for
# math text too; otherwise $...$ labels fall back to DejaVu Sans and mix two typefaces.
mat.rcParams['font.family'] = 'STIXGeneral'
mat.rcParams['mathtext.fontset'] = 'stix'
