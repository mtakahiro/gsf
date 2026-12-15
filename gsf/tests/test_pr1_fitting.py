"""Regression tests for fitting/posterior fixes (no FSPS data needed)."""
from types import SimpleNamespace

import numpy as np
from lmfit import Parameters
from scipy.special import erf

from gsf.fitting import Mainbody
from gsf.posterior_flexible import Post, upper_limit_lnlike
from gsf.zfit import residual_z


def test_upper_limit_lnlike_matches_erf_form():
    # Where 1 + erf(x) is well resolved, the stable form equals the original expression.
    s = np.array([1.0, 2.0, 0.5])
    model = np.array([0.3, 1.5, 0.9])
    x = (s - model) / (np.sqrt(2) * s)
    ref = np.sum(np.log(np.sqrt(np.pi / 2) * s * (1 + erf(x))))
    assert np.isclose(upper_limit_lnlike(model, s), ref)


def test_upper_limit_lnlike_keeps_penalising_large_violations():
    # Models far above an upper limit must score worse and worse (the term used to be
    # dropped once erf(x) reached -1, so a 10-sigma violation scored like a perfect fit).
    s = np.array([1.0])
    nsig = np.arange(0, 40, 0.5)
    vals = np.array([upper_limit_lnlike(np.array([n]), s) for n in nsig])
    assert np.all(np.isfinite(vals))
    assert np.all(np.diff(vals) < 0)


def test_upper_limit_mask_includes_first_filter():
    # Broadband NR starts at NRbb_lim exactly; the first filter must be treated as an upper limit.
    post = Post.__new__(Post)
    NRbb_lim = 10000
    NR = np.array([5, 6, NRbb_lim, NRbb_lim + 1])
    fy = np.array([0.1, 0.1, 0.1, 0.1])
    ey = np.ones(4)
    wht = np.ones(4)
    _, con_up = post._get_data_masks(fy, ey, wht, NR, 1.0, NRbb_lim)
    assert list(con_up) == [False, False, True, True]


def test_get_shuffle_gives_independent_walkers():
    params = Parameters()
    for ii in range(10):
        params.add('p%d' % ii, value=0.5, min=0, max=1)
    params.add('fixed', value=0.2, vary=False)
    out = SimpleNamespace(params=params)
    mb = SimpleNamespace(nwalk=22, ndim=10)
    pos = Mainbody.get_shuffle(mb, out, amp=1e-2)
    assert pos.shape == (22, 10)
    # emcee requires linearly independent walkers.
    assert np.linalg.matrix_rank(pos - pos.mean(axis=0)) == 10
    assert np.all((pos >= 0) & (pos <= 1))
    # amp=0 keeps the best-fit values.
    pos0 = Mainbody.get_shuffle(mb, out, amp=0)
    assert np.allclose(pos0, 0.5)


def test_residual_z_more_than_three_spectra():
    pars = Parameters()
    pars.add('z', value=1.0)
    for ii in range(3):
        pars.add('Cz%d' % ii, value=1.0)
    data_len = np.array([3, 3, 3, 3])
    NR = np.arange(12)
    xobs = np.linspace(4000, 8000, 12)
    fobs = np.ones(12)
    eobs = np.ones(12) * 0.1
    xm = np.linspace(1000, 5000, 50)
    fm = np.ones(50)
    res = residual_z(pars, xm, fm, xobs, fobs, eobs, NR, data_len)
    assert res.shape == (12,)
    assert np.allclose(res, 0)
