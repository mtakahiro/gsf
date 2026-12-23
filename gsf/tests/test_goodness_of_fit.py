"""Chi-square of the posterior-median model: the same terms as the likelihood of the fit."""
import numpy as np
from lmfit import Parameters
from scipy.stats import norm

from gsf.posterior_flexible import Post, upper_limit_lnlike


class _MB:
    ferr = 0


def _post():
    post = Post.__new__(Post)
    post.mb = _MB()
    return post


def _data():
    # 4 detections (one spectral pixel, three bands) and 2 non-detections (bands), NRbb_lim = 100.
    fy = np.array([1.0, 2.0, 3.0, 4.0, 0.05, 0.02])
    ey = np.array([0.1, 0.2, 0.3, 0.4, 0.1, 0.1])
    wht = 1. / ey**2
    NR = np.array([0, 100, 101, 102, 103, 104])
    model = np.array([1.1, 1.8, 3.3, 4.0, 0.2, 0.0])
    return fy, ey, wht, NR, model


def test_like_terms():
    post = _post()
    fy, ey, wht, NR, model = _data()
    resid = (model - fy) / ey
    chi2, lognorm, chi_nd, n_det, n_nd = post._like_terms(resid, model, fy, ey, wht, NR, 1.0, 100, True, -np.inf)
    det = slice(0, 4)
    assert (n_det, n_nd) == (4, 2)
    assert np.isclose(chi2, np.sum(resid[det]**2))
    assert np.isclose(lognorm, np.sum(np.log(2 * np.pi * ey[det]**2)))
    assert np.isclose(chi_nd, upper_limit_lnlike(model[4:], ey[4:]))

    # Without the upper-limit term, non-detections with positive flux count as detections.
    chi2, _, chi_nd, n_det, n_nd = post._like_terms(resid, model, fy, ey, wht, NR, 1.0, 100, False, -np.inf)
    assert (n_det, n_nd, chi_nd) == (6, 0, 0.0)
    assert np.isclose(chi2, np.sum(resid**2))


def test_goodness_of_fit(monkeypatch):
    post = _post()
    fy, ey, wht, NR, model = _data()
    monkeypatch.setattr(Post, 'residual', lambda self, pars, fy, ey, wht, f_fir, out=False, f_val=False,
                        f_penlize=True: ((model - fy) / ey, model))
    pars = Parameters()
    pars.add('A0', value=0.)
    gof = post.goodness_of_fit(pars, fy, ey, wht, NR, False, ndim=2, SNlim=1.0, NRbb_lim=100, f_chind=True)
    resid = (model - fy) / ey
    chi_nd = upper_limit_lnlike(model[4:], ey[4:])
    lnlike = -0.5 * (np.sum(resid[:4]**2) + np.sum(np.log(2 * np.pi * ey[:4]**2)) - 2 * chi_nd)
    assert np.isclose(gof['chi2'], np.sum(resid[:4]**2))
    assert np.isclose(gof['chi2_nd'], -2 * chi_nd)
    assert (gof['n_det'], gof['n_nd'], gof['dof']) == (4, 2, 4)
    assert np.isclose(gof['chi2nu'], (gof['chi2'] + gof['chi2_nd']) / 4)
    assert np.isclose(gof['lnlike'], lnlike)
    assert np.isclose(gof['bic'], -2 * lnlike + 2 * np.log(6))


def test_upper_limits_follow_snlim():
    # The limit is SNLIM x sigma with the true sigma: a larger SNLIM allows brighter models, never fainter ones.
    sigma, model = np.array([1.0]), np.array([1.5])
    assert np.isclose(upper_limit_lnlike(model, sigma, 2.0), np.log(norm.cdf(0.5)))
    vals = [upper_limit_lnlike(model, sigma, n) for n in (1.0, 2.0, 3.0)]
    assert vals[0] < vals[1] < vals[2] < 0

    post = _post()
    fy, ey, wht, NR, model = _data()
    chi_nd = post._like_terms((model - fy) / ey, model, fy, ey, wht, NR, 2.0, 100, True, -np.inf)[2]
    assert np.isclose(chi_nd, np.sum(norm.logcdf(2.0 - model[4:] / ey[4:])))


def test_chi2_does_not_depend_on_flux_units():
    post = _post()
    fy, ey, wht, NR, model = _data()
    ref = post._like_terms((model - fy) / ey, model, fy, ey, wht, NR, 2.0, 100, True, -np.inf)
    s = 363.
    new = post._like_terms((model - fy) / ey, model * s, fy * s, ey * s, wht / s**2, NR, 2.0, 100, True, -np.inf)
    assert np.isclose(new[0], ref[0]) and np.isclose(new[2], ref[2])


def test_skipfilt_limit_is_the_measured_flux():
    # SKIPFILT bands have flux 0 and their measured flux as the error; SNLIM must not move their limit.
    post = _post()
    fy, ey, wht, NR, model = _data()
    fy, ey = fy.copy(), ey.copy()
    fy[5], ey[5], model[5] = 0.0, 3.0, 2.0
    post.mb.data = {'bb_obs_removed': {'NR': np.array([104])}}
    chi_nd = post._like_terms((model - fy) / ey, model, fy, ey, wht, NR, 2.0, 100, True, -np.inf)[2]
    assert np.isclose(chi_nd, norm.logcdf(2.0 - model[4] / ey[4]) + norm.logcdf(1.0 - model[5] / ey[5]))
