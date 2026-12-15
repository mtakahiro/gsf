"""Model projection: IGM and dust averaged over each filter, continuous in redshift (no FSPS data needed)."""
import logging
import os

import numpy as np
import pytest
from astropy.cosmology import WMAP9

import gsf
from gsf.paths import get_config_dir
from gsf.function import filconv, apply_dust
from gsf.function_class import _ModelProjection, IGM_MODELS
from gsf.function_igm import inoue_igm, dijkstra_igm_abs
from gsf.fitting import Mainbody

CONFIG = get_config_dir() # installed package or source tree
DIR_FILT = os.path.join(CONFIG, 'filter', '')
FILTS = ['1', '4', '6', '203', '205', '18', '20'] # HST/ACS, WFC3/IR, IRAC; 0.4-8 um
ZGAL = 6.5


class _MB:
    pass


def _make(zgal=ZGAL, igm_model='INOUE', fzmc=1, dust_model=0, spec=True):
    '''A small library: a smooth spectrum with a break, broadband rows built with filconv as in templates.py.'''
    MB = _MB()
    MB.config_path = os.path.join(CONFIG, '')
    MB.cosmo = WMAP9
    MB.zgal = zgal
    MB.fzmc = fzmc
    MB.zmcmin, MB.zmcmax = zgal - 1., zgal + 1.
    MB.filts = FILTS
    MB.DIR_FILT = DIR_FILT
    MB.NRbb_lim = 10000
    MB.x_HI_input = None
    MB.igm_model = igm_model
    MB.dust_model = dust_model

    lam_r = np.arange(500., 30000., 5.)
    fnu = (lam_r / 1500.)**1.5 * np.where(lam_r > 4000., 2., 1.)
    xx_full = lam_r * (1 + zgal)
    MB.lib_all = np.c_[np.arange(len(lam_r)), xx_full, fnu]

    lcen, fbb = filconv(FILTS, xx_full, fnu, DIR_FILT, MB=MB)
    nr_bb = MB.NRbb_lim + np.arange(len(FILTS))
    rows = [np.c_[nr_bb, lcen, fbb]]
    if spec:
        xs = np.arange(9000., 12000., 20.)
        rows.insert(0, np.c_[np.arange(len(xs)), xs, np.interp(xs, xx_full, fnu)])
    MB.lib = np.concatenate(rows)

    fnc = _ModelProjection()
    fnc.MB = MB
    fnc.dust_model = dust_model
    fnc.use_inoue = _ModelProjection._igm_use_inoue(MB)
    if fnc.use_inoue:
        fnc.cls_inoue = inoue_igm(MB)
    return MB, fnc


def _model(MB, fnc, zmc, Av=0.5, xhi=None, igm=True, dust=True):
    lib = MB.lib
    full = (MB.lib_all[:,1], MB.lib_all[:,2])
    nr, yy, xx = fnc._project(lib[:,0], lib[:,1], lib[:,2], zmc, Av, xhi=xhi, f_apply_igm=igm,
                              f_apply_dust=dust, full=full)
    return nr, yy, xx


def _dist(zmc, zgal=ZGAL):
    """Flux scaling for moving the source from zgal to zmc: (1+z)/D_L^2."""
    d = lambda z: (1 + z) / WMAP9.luminosity_distance(z).value**2
    return d(zmc) / d(zgal)


def test_igm_models():
    assert IGM_MODELS == ('INOUE', 'DIJKSTRA')
    assert _make(igm_model='INOUE')[1].use_inoue
    assert not _make(igm_model='DIJKSTRA')[1].use_inoue


def _band_ref(MB, lam_obs, f):
    """Accurate filter average (R/lambda weighting), on a fine grid with the spectrum linearly interpolated."""
    out = []
    for b in FILTS:
        fd = np.loadtxt(DIR_FILT + '%s.fil'%b)
        lam = np.linspace(fd[:,1].min(), fd[:,1].max(), 100000)
        rr = np.interp(lam, fd[:,1], fd[:,2])
        # Mean over the part of the filter that the spectrum covers, as in filconv.
        sel = (lam >= lam_obs.min()) & (lam <= lam_obs.max())
        lam, rr = lam[sel], rr[sel]
        ff = np.interp(lam, lam_obs, f)
        out.append(np.trapezoid(rr / lam * ff, lam) / np.trapezoid(rr / lam, lam))
    return np.array(out)


def test_broadband_at_zgal_without_attenuation():
    MB, fnc = _make()
    nr, yy, xx = _model(MB, fnc, ZGAL, igm=False, dust=False)
    bb = nr >= MB.NRbb_lim
    assert np.array_equal(xx, MB.lib[:,1])
    assert np.allclose(yy[bb], _band_ref(MB, MB.lib_all[:,1], MB.lib_all[:,2]), rtol=1e-3)
    # Equal to the broadband templates, which filconv makes with the same integral.
    assert np.allclose(yy[bb], MB.lib[bb,2], rtol=1e-12)


@pytest.mark.parametrize('dust_model', [0, 1, 4])
def test_broadband_is_filter_average_of_attenuated_spectrum(dust_model):
    MB, fnc = _make(dust_model=dust_model)
    for zmc in [ZGAL, ZGAL + 0.03, ZGAL - 0.3, ZGAL + 0.8]:
        nr, yy, _ = _model(MB, fnc, zmc, Av=0.7)
        lam_r = MB.lib_all[:,1] / (1 + ZGAL)
        f = MB.lib_all[:,2] * inoue_igm(MB).inoue_igm_abs(lam_r, np.ones_like(lam_r), zmc)[0]
        f = apply_dust(f, lam_r, np.arange(len(f), dtype=float), 0.7, dust_model=dust_model)
        yd = np.empty(len(lam_r))
        yd[f[2].astype(int)] = f[0]
        bb = nr >= MB.NRbb_lim
        ref = _band_ref(MB, lam_r * (1 + zmc), yd) * _dist(zmc)
        assert np.allclose(yy[bb], ref, rtol=1e-3, atol=1e-6 * ref.max())


def test_spectral_pixels_follow_redshift():
    MB, fnc = _make()
    zmc = ZGAL + 0.05
    nr, yy, xx = _model(MB, fnc, zmc, igm=False, dust=False)
    sp = nr < MB.NRbb_lim
    # The model at a data pixel is the template at the rest-frame wavelength of that pixel.
    lam_r = xx[sp] / (1 + zmc)
    expect = np.interp(lam_r, MB.lib_all[:,1] / (1 + ZGAL), MB.lib_all[:,2]) * _dist(zmc)
    # Pixels whose rest-frame wavelength is outside the library spectrum take its edge value.
    inside = lam_r * (1 + ZGAL) >= xx[sp].min()
    assert inside.sum() > 0.9 * len(inside)
    assert np.allclose(yy[sp][inside], expect[inside], rtol=1e-3)


def test_independent_of_template_redshift():
    '''Same model at zmc from templates made at zgal or at zmc (with the distance scaling of templates.py).'''
    zmc = ZGAL + 0.2
    MB1, fnc1 = _make(zgal=ZGAL)
    MB2, fnc2 = _make(zgal=zmc)
    # Templates at zmc: same rest-frame spectrum, fnu scaled by (1+z)/D_L^2.
    MB2.lib_all[:,2] *= _dist(zmc)
    y1 = _model(MB1, fnc1, zmc, Av=0.4)[1]
    lib = MB2.lib
    bb1 = MB1.lib[:,0] >= MB1.NRbb_lim
    y2 = fnc2._project(lib[:,0], lib[:,1], lib[:,2], zmc, 0.4, full=(MB2.lib_all[:,1], MB2.lib_all[:,2]))[1]
    bb2 = lib[:,0] >= MB2.NRbb_lim
    assert np.allclose(y1[bb1], y2[bb2], rtol=1e-3, atol=1e-6 * y1[bb1].max())


def test_continuous_in_redshift():
    '''No jump where the old code switched branches (zgal, zgal +- 0.1).'''
    MB, fnc = _make()
    dz = 1e-4
    steps = []
    for z0 in [ZGAL - 0.1, ZGAL - 0.05, ZGAL, ZGAL + 0.05, ZGAL + 0.1]:
        y1 = _model(MB, fnc, z0 - dz)[1]
        y2 = _model(MB, fnc, z0 + dz)[1]
        ok = y1 > 1e-3 * y1.max()
        steps.append(np.max(np.abs(y2[ok] / y1[ok] - 1)))
    assert max(steps) < 2e-3, steps


def test_igm_averaged_over_band():
    '''A filter that straddles Lyman alpha sees the band-averaged transmission, not that at its centre.'''
    MB, fnc = _make(spec=False)
    nr, yy, xx = _model(MB, fnc, ZGAL, dust=False)
    _, y0, _ = _model(MB, fnc, ZGAL, igm=False, dust=False)
    ib = FILTS.index('6') # F814W: Lyman alpha at z=6.5 is at 9118 A, near the red edge.
    t_band = yy[ib] / y0[ib]
    t_cen = inoue_igm(MB).inoue_igm_abs(np.array([xx[ib] / (1 + ZGAL)]), np.ones(1), ZGAL)[0][0]
    assert 0 < t_band < 1
    assert abs(t_band - t_cen) > 0.05


def test_neutral_fraction_only_in_dijkstra():
    MB, fnc = _make(igm_model='INOUE')
    a = _model(MB, fnc, ZGAL, xhi=-4, dust=False)[1]
    b = _model(MB, fnc, ZGAL, xhi=0, dust=False)[1]
    assert np.array_equal(a, b)

    MB, fnc = _make(igm_model='DIJKSTRA')
    a = _model(MB, fnc, ZGAL, xhi=-4, dust=False)[1]
    b = _model(MB, fnc, ZGAL, xhi=0, dust=False)[1]
    assert np.all(b <= a + 1e-12) and np.any(b < a * 0.99)
    assert MB.x_HI == pytest.approx(1.0)

    # Same transmission as dijkstra_igm_abs on the full grid;
    lam_r = MB.lib_all[:,1] / (1 + ZGAL)
    t = dijkstra_igm_abs(lam_r, np.ones_like(lam_r), ZGAL, cosmo=MB.cosmo, x_HI=1.0)[0]
    assert np.allclose(fnc._igm_transmission(lam_r, ZGAL, xhi=0.), t)


class _Logger:
    def __init__(self):
        self.messages = []
    def warning(self, msg):
        self.messages.append(msg)
    error = warning


def _set_igm(inputs):
    mb = _MB()
    mb.logger = _Logger()
    mb.ndim = 3
    Mainbody.set_igm_model(mb, inputs)
    return mb


def test_set_igm_model():
    mb = _set_igm({})
    assert (mb.igm_model, mb.x_HI_input, mb.fxhi, mb.ndim) == ('INOUE', None, False, 3)
    assert not mb.logger.messages

    # Inoue+14 has no neutral fraction: XHI keys are ignored, with a warning.
    mb = _set_igm({'XHIFIX': '-1', 'F_XHI': '1'})
    assert (mb.igm_model, mb.x_HI_input, mb.fxhi, mb.ndim) == ('INOUE', None, False, 3)
    assert len(mb.logger.messages) == 1

    mb = _set_igm({'IGM_MODEL': 'dijkstra', 'XHIFIX': '-1'})
    assert (mb.igm_model, mb.x_HI_input, mb.fxhi, mb.ndim) == ('DIJKSTRA', -1.0, False, 3)

    mb = _set_igm({'IGM_MODEL': 'DIJKSTRA', 'F_XHI': '1'})
    assert (mb.x_HI_input, mb.fxhi, mb.ndim) == (None, True, 4)

    with pytest.raises(ValueError):
        _set_igm({'IGM_MODEL': 'MADAU'})
