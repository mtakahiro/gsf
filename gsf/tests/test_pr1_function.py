"""Regression tests for fixes in function.py, templates.py and the logger (no FSPS data needed)."""
import logging
import os

import numpy as np
import astropy.units as u

from gsf.function import get_ews, filconv, get_logU
from gsf.templates import sim_spec
from gsf.Logger.GsfLogger import GsfLogger


def _fake_gsf(z, fobs):
    '''Minimal gsf output with a flat model continuum (f=1) and one band.'''
    wave = np.linspace(3000, 9000, 601)
    model = {'wave': wave * u.AA}
    for p in [16, 50, 84]:
        model['fnu_%d' % p] = np.ones_like(wave) * u.uJy
    obs = {'wave_bb': np.array([5000.]) * u.AA,
           'fnu_bb': np.array([fobs]) * u.uJy,
           'enu_bb': np.array([0.1]) * u.uJy}
    return {'MODEL': model, 'OBS': obs, 'FILTERS': ['F1'],
            'FILTER_RESPONSE': {'F1': {'fwhm': 100.}}}


def test_get_ews_subtracts_continuum():
    z = 0.
    # Continuum ranges (rest frame) on both sides of the band at 5000 AA.
    args = (z, 3500, 4500, 5500, 6500)
    # Flux equal to the continuum: no line, EW = 0.
    _, ews, _, _, _ = get_ews(_fake_gsf(z, 1.0), *args)
    assert np.allclose(ews, 0, atol=1e-6)
    # Twice the continuum over a 100 AA wide filter: EW = 100 AA.
    _, ews, _, _, _ = get_ews(_fake_gsf(z, 2.0), *args)
    assert np.allclose(ews, 100., rtol=1e-4)


def test_filconv_flat_spectrum(tmp_path):
    # A boxcar filter on a 1 AA grid, and a flat f_nu spectrum on a fine (0.01 AA) grid.
    lfil = np.arange(4900., 5101., 1.)
    ffil = np.where((lfil > 4950) & (lfil < 5050), 1., 0.)
    np.savetxt(tmp_path / 'box.fil', np.c_[np.arange(len(lfil)), lfil, ffil])
    l0 = np.arange(4000., 6000., 0.01)
    f0 = np.full_like(l0, 3.)
    lcen, fnu = filconv(['box'], l0, f0, str(tmp_path) + '/')
    assert np.isclose(fnu[0], 3.)
    assert np.isclose(lcen[0], 5000., atol=1.)


def test_filconv_cache_keeps_bands(tmp_path):
    class MB:
        pass
    lfil = np.arange(4900., 5101., 1.)
    ffil = np.where((lfil > 4950) & (lfil < 5050), 1., 0.)
    for name in ['a', 'b']:
        np.savetxt(tmp_path / ('%s.fil' % name), np.c_[np.arange(len(lfil)), lfil, ffil])
    l0 = np.arange(4000., 6000., 1.)
    f0 = np.ones_like(l0)
    mb = MB()
    filconv(['a'], l0, f0, str(tmp_path) + '/', MB=mb, f_regist=True)
    # 'a' is cached, 'b' is not: both must end up in the cache.
    filconv(['a', 'b'], l0, f0, str(tmp_path) + '/', MB=mb, f_regist=False)
    assert 'a' in mb.lfil_lib and 'b' in mb.lfil_lib


def test_sim_spec_numpy2():
    rng_state = np.random.get_state()
    try:
        np.random.seed(0)
        fin = np.array([1., 2., 0.])
        sn = np.array([10., 10., 0.])
        frand, erand = sim_spec(np.arange(3), fin, sn)
    finally:
        np.random.set_state(rng_state)
    assert frand.shape == (3,)
    assert np.allclose(erand[:2], [0.1, 0.2])


def test_get_logU_cgs():
    # Q(H)=1e48 ph/s, n=100 cm^-3, R=1e18 cm: U = Q/(4 pi R^2 n c) ~ 2.65e-2 (with c in cm/s).
    assert np.isclose(get_logU(1e2, 1e48, radius=1e18), np.log10(1e48 / (4 * np.pi * 1e36 * 1e2 * 3e10)))
    assert -1.6 < get_logU(1e2, 1e48, radius=1e18) < -1.55


def test_logger_levels_and_handlers(tmp_path):
    assert GsfLogger.mapLogLevel(0) == logging.WARNING
    assert GsfLogger.mapLogLevel(1) == logging.INFO
    assert GsfLogger.mapLogLevel(3) == logging.DEBUG
    gl = GsfLogger().setLogger(rootPath=str(tmp_path))
    assert gl.getRootLogsDir() == tmp_path / 'logs'
    name = 'gsf_test_logger_dedupe'
    for _ in range(3):
        logger = gl.getLogger(name)
    fhs = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    assert len(fhs) == 1
    assert os.path.dirname(fhs[0].baseFilename) == str(tmp_path / 'logs')
    for h in list(logger.handlers):
        logger.removeHandler(h)
        if isinstance(h, logging.FileHandler):
            h.close()
