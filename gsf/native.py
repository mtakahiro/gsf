'''The optional C++ module of gsf (`gsf._native`, source in `src/native.cpp`).

It computes the broadband fluxes at a new redshift and the IGM transmission of Inoue et al. (2014), which take
most of the time of a fit with a free redshift. Results equal those of the Python code, which is used when the
module was not built (no C++ compiler at installation), or when the environment variable ``GSF_NATIVE`` is 0.
'''
import os

try:
    from . import _native
except ImportError:
    _native = None


def available():
    '''True if the C++ module was built.'''
    return _native is not None


def enabled():
    '''True if the C++ module is to be used.'''
    return available() and os.environ.get('GSF_NATIVE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def band_grid(lam_r, fg, igm=None):
    '''`_native.BandGrid` for the rest-frame grid `lam_r` and the filters of `_ModelProjection._filter_grid`.

    igm : inoue_igm or None
        Coefficients for `BandGrid.transmission`.

    Returns None if the grid is not suitable (e.g. wavelengths that do not increase); use Python then.
    '''
    try:
        grid = _native.BandGrid(lam_r, fg['lam'], fg['w'], [int(n) for n in fg['npts']])
        if igm is not None:
            grid.set_inoue(igm._lam, igm._laf1, igm._laf2, igm._laf3, igm._dla1, igm._dla2,
                           igm._lam_max, igm._scale_tau)
    except ValueError:
        return None
    return grid
