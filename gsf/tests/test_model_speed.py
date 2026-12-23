"""Fast paths of the model projection (no FSPS data needed).

The broadband fluxes from the cached moments (fixed redshift) must equal the direct integration of the
attenuated spectrum over each filter; the redshift-node interpolation (used while sampling zmc) must stay
close to it; and the cache must follow a replaced template library.
"""
import os

import numpy as np
from astropy.cosmology import WMAP9

from gsf.paths import get_config_dir
from gsf.function_class import _ModelProjection
from gsf.function_igm import inoue_igm

CONFIG = get_config_dir()
DIR_FILT = os.path.join(CONFIG, 'filter', '')
FILTS = ['1', '4', '6', '203', '205', '18', '20'] # HST/ACS, WFC3/IR, IRAC; 0.4-8 um
ZGAL = 3.2


class _MB:
    pass


def _make(zgal=ZGAL, ntemp=3):
    '''A library of `ntemp` smooth templates with a break; one broadband row per filter.'''
    MB = _MB()
    MB.config_path = os.path.join(CONFIG, '')
    MB.cosmo = WMAP9
    MB.zgal = zgal
    MB.fzmc = 1
    MB.zmcmin, MB.zmcmax = zgal - 0.5, zgal + 0.5
    MB.filts = FILTS
    MB.DIR_FILT = DIR_FILT
    MB.NRbb_lim = 10000
    MB.x_HI_input = None
    MB.igm_model = 'INOUE'
    MB.dust_model = 0
    MB.Avmin, MB.Avmax = 0., 4.

    lam_r = np.arange(500., 30000., 5.)
    cols = [(lam_r / 1500.)**(0.5 + k) * np.where(lam_r > 4000., 1. + k, 1.) for k in range(ntemp)]
    MB.lib_all = np.c_[np.arange(len(lam_r)), lam_r * (1 + zgal), np.array(cols).T]

    fnc = _ModelProjection()
    fnc.MB = MB
    fnc.AA = np.arange(ntemp)
    fnc.dust_model = 0
    fnc.use_inoue = True
    fnc.cls_inoue = inoue_igm(MB)
    return MB, fnc


def _direct(fnc, cols, amps, zmc, Av):
    sub = fnc._bb_lib('lib')
    lam_r = sub[:,1] / (1. + fnc.MB.zgal)
    spec = sub[:, 2:][:, cols] @ amps
    spec = spec * fnc._igm_transmission(lam_r, zmc) * fnc._dust_factor_direct(lam_r, Av)
    return fnc._band_fluxes(lam_r, spec, zmc)


def _moments(fnc, cols, amps, zmc, Av, ncall):
    out = None
    for _ in range(ncall):
        out = fnc._bb_moments_flux(('lib', cols, amps), zmc, Av, None, True, True)
    return out


def test_fixed_redshift_moments_equal_direct_integration():
    MB, fnc = _make()
    cols = np.arange(3)
    rng = np.random.default_rng(0)
    for Av in (0., 0.4, 1.5, 4., 9.):  # up to the nebular range (Av x 2.27)
        amps = 10**rng.uniform(-2, 1, 3)
        direct = _direct(fnc, cols, amps, ZGAL, Av)
        fast = _moments(fnc, cols, amps, ZGAL, Av, fnc.ZFIX_MIN_REPEATS + 1)
        assert fast is not None
        ok = direct != 0
        assert np.max(np.abs(fast[ok] - direct[ok]) / np.abs(direct[ok])) < 1e-12


def test_steep_dust_curve_is_split_into_sub_bands():
    # SMC law in the rest-frame UV: the dust curve changes too much over a filter for one series.
    MB, fnc = _make(zgal=5.5)
    MB.dust_model = fnc.dust_model = 3
    cols = np.arange(3)
    amps = np.array([1., 0.3, 0.05])
    for Av in (0., 0.4, 1.5, 4., 9.):
        direct = _direct(fnc, cols, amps, 5.5, Av)
        fast = _moments(fnc, cols, amps, 5.5, Av, fnc.ZFIX_MIN_REPEATS + 1)
        ok = direct != 0
        assert ok.any()
        assert np.array_equal(fast != 0, ok)
        assert np.max(np.abs(fast[ok] - direct[ok]) / np.abs(direct[ok])) < 1e-12
    mom = next(iter(fnc._moment_cache.values()))
    assert len(mom['fid']) > len(np.unique(mom['fid'])) # some filters are split


def test_few_calls_at_a_redshift_use_direct_integration():
    MB, fnc = _make()
    cols = np.arange(3)
    amps = np.ones(3)
    # A redshift held for fewer calls than ZFIX_MIN_REPEATS: no moments, direct integration.
    for _ in range(3):
        assert fnc._bb_moments_flux(('lib', cols, amps), ZGAL + 0.01, 1., None, True, True) is None


def test_redshift_nodes_while_sampling(monkeypatch):
    monkeypatch.setenv('GSF_NATIVE', '0') # the C++ module does not use the nodes
    MB, fnc = _make()
    fnc.ztab_active = True
    fnc.ZTAB_MIN_VISITS = 1
    cols = np.arange(3)
    amps = np.array([1., 0.3, 0.05])
    rng = np.random.default_rng(1)
    worst = 0.
    for zq in ZGAL + rng.uniform(-0.02, 0.02, 12):
        out = fnc._bb_moments_flux(('lib', cols, amps), zq, 1.2, None, True, True)
        if out is None:
            continue
        direct = _direct(fnc, cols, amps, zq, 1.2)
        ok = np.abs(direct) > 1e-6 * np.abs(direct).max()
        worst = max(worst, np.max(np.abs(out[ok] - direct[ok]) / np.abs(direct[ok])))
    assert 0 < worst < 1e-4
    # Outside sampling, a changing redshift is always integrated directly.
    fnc.ztab_active = False
    assert fnc._bb_moments_flux(('lib', cols, amps), ZGAL + 0.0137, 1.2, None, True, True) is None


def test_moments_follow_a_replaced_library():
    MB, fnc = _make()
    cols = np.arange(3)
    amps = np.ones(3)
    n = fnc.ZFIX_MIN_REPEATS + 1
    f1 = _moments(fnc, cols, amps, ZGAL, 1., n)
    MB.lib_all = MB.lib_all.copy()
    MB.lib_all[:, 2:] *= 1.7 # as if the templates were remade
    f2 = _moments(fnc, cols, amps, ZGAL, 1., n)
    ok = f1 != 0
    assert np.allclose(f2[ok] / f1[ok], 1.7, rtol=1e-12)
