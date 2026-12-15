"""Nested sampling: prior transform and likelihood shared with the MCMC samplers (no FSPS data needed)."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from lmfit import Parameters
from scipy import stats

from gsf.posterior_flexible import Post
from gsf.posterior_nested import PriorTransform, nested_loglike


def _setup(fzmc=1, av_sigma=0.5):
    '''A minimal Mainbody and fit result: A0, AV0 (normal prior) and zmc (tabulated prior).'''
    params = Parameters()
    params.add('A0', value=0.0, min=-2, max=2)
    params.add('fixed', value=1.0, vary=False)
    params.add('AV0', value=0.5, min=0, max=4)
    params.add('zmc', value=2.0, min=1.5, max=2.5)
    out = SimpleNamespace(params=params)

    z_prior = np.arange(0, 5, 0.01)
    p_prior = stats.norm(2.05, 0.1).pdf(z_prior)
    mb = SimpleNamespace(
        age=np.array([0.1]), fzmc=fzmc, z_prior=z_prior, p_prior=p_prior,
        key_params_prior=['AV0'] if av_sigma else [], key_params_prior_sigma=[av_sigma] if av_sigma else [],
        f_Mdyn=False, neb_correlate=False, ferr=0, fit_params=list(params), logger=SimpleNamespace(info=lambda *a: None),
    )
    return mb, out


def test_prior_transform_bounds_and_order():
    mb, out = _setup(fzmc=0, av_sigma=0)
    ptform = PriorTransform(mb, out)
    assert ptform.keys == ['A0', 'AV0', 'zmc']
    assert np.allclose(ptform(np.zeros(3)), [-2, 0, 1.5])
    assert np.allclose(ptform(np.ones(3)), [2, 4, 2.5])
    assert ptform.skip_priors == set()
    u = np.array([0.25, 0.5, 0.75])
    u0 = u.copy()
    ptform(u)
    assert np.array_equal(u, u0)  # dynesty reuses the unit-cube array


def test_prior_transform_reproduces_emcee_priors():
    mb, out = _setup()
    ptform = PriorTransform(mb, out)
    assert ptform.skip_priors == {'zmc', 'key_params'}
    rng = np.random.default_rng(1)
    x = np.array([ptform(u) for u in rng.uniform(size=(4000, 3))])

    # AV0: Post.get_normal_prior is norm.pdf(y * sqrt(2) / sigma), i.e. sigma_eff = sigma/sqrt(2), truncated at 0.
    sig = 0.5 / np.sqrt(2)
    trunc = stats.truncnorm(0, 4 / sig, loc=0, scale=sig)
    assert stats.kstest(x[:, 1], trunc.cdf).pvalue > 1e-3

    # zmc: piecewise constant at the nearest grid value, within [1.5, 2.5].
    zs = x[:, 2]
    assert zs.min() >= 1.5 and zs.max() <= 2.5
    assert abs(np.mean(zs) - 2.05) < 0.01
    assert abs(np.std(zs) - 0.1) < 0.01

    # The transform must be picklable, for a process pool.
    assert np.allclose(pickle.loads(pickle.dumps(ptform))(np.full(3, 0.3)), ptform(np.full(3, 0.3)))


def test_nested_loglike_is_emcee_likelihood_without_transform_priors():
    mb, out = _setup()
    post = Post(mb)
    fy = np.array([1.0, 2.0, 0.1, 0.05])
    ey = np.array([0.1, 0.2, 0.1, 0.1])
    wht = 1 / ey**2
    NR = np.array([0, 1, 10000, 10001])

    def residual(vals, fy, ey, wht, f_fir, out=False, f_val=True, f_penlize=False):
        # A model that depends on every free parameter.
        model = np.array([1.0, 2.0, 0.0, 0.3]) * 10**vals['A0'].value * np.exp(-vals['AV0'].value) * vals['zmc'].value / 2
        return (model - fy) / ey, model
    post.residual = residual

    ptform = PriorTransform(mb, out)
    kw = dict(f_chind=True, SNlim=1.0, NRbb_lim=10000, lnpreject=-np.inf)
    rng = np.random.default_rng(2)
    for u in rng.uniform(size=(20, 3)):
        theta = ptform(u)
        lnl_nest = nested_loglike(theta, post, out, fy, ey, wht, NR, False, skip_priors=tuple(ptform.skip_priors), **kw)
        lnl_emcee = post.lnprob_emcee(theta, out.params, fy, ey, wht, NR, False, out=out, f_like=True, **kw)
        assert np.isclose(lnl_nest, lnl_emcee)
        # The full emcee posterior = likelihood + the priors the transform applies.
        lnp = post.lnprob_emcee(theta, out.params, fy, ey, wht, NR, False, out=out, **kw)
        nz = np.argmin(np.abs(mb.z_prior - theta[2]))
        lnprior = np.log(mb.p_prior[nz]) + np.log(stats.norm().pdf(theta[1] * np.sqrt(2) / 0.5))
        assert np.isclose(lnp, lnl_emcee + lnprior)


def test_dynesty_recovers_gaussian_and_evidence():
    dynesty = pytest.importorskip('dynesty')
    params = Parameters()
    params.add('a', value=0, min=-5, max=5)
    params.add('b', value=0, min=-5, max=5)
    mb = SimpleNamespace(fzmc=0, key_params_prior=[], key_params_prior_sigma=[])
    ptform = PriorTransform(mb, SimpleNamespace(params=params))
    mu, sig = np.array([1.0, -0.5]), np.array([0.3, 0.6])

    def loglike(x):
        return -0.5 * np.sum(((x - mu) / sig)**2) - np.sum(np.log(np.sqrt(2 * np.pi) * sig))

    sampler = dynesty.NestedSampler(loglike, ptform, 2, nlive=200, bound='multi', sample='unif',
                                    rstate=np.random.default_rng(3))
    sampler.run_nested(dlogz=0.1, print_progress=False)
    res = sampler.results
    samples = res.samples_equal(rstate=np.random.default_rng(4))
    assert np.allclose(samples.mean(axis=0), mu, atol=0.1)
    assert np.allclose(samples.std(axis=0), sig, rtol=0.15)
    # Evidence of a normalised Gaussian likelihood under a uniform prior of area 100.
    assert abs(res.logz[-1] - np.log(1 / 100)) < 3 * res.logzerr[-1] + 0.1
