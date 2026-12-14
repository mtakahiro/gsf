"""Regression tests for bug fixes and speed-ups (no FSPS data needed)."""
import os
import numpy as np
from scipy.interpolate import interp1d

import gsf
from gsf.function import interp_nearest, nanpercentile_fast, dust_calz
from gsf.function_igm import inoue_igm
from gsf.function_class import _get_zmc

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(gsf.__file__))), 'config')


def test_version_attributes():
    assert isinstance(gsf.__version__, str)
    # __version_commit__ must be a short git hash (or empty), never the version string itself.
    assert gsf.__version_commit__ != gsf.__version__


def test_interp_nearest_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = rng.integers(2, 40)
        x = np.round(rng.uniform(0, 10, n), 1)  # unsorted, with ties
        y = rng.normal(size=n)
        xn = np.concatenate([rng.uniform(-2, 12, 30), x, (x[:-1] + x[1:]) / 2])
        expected = interp1d(x, y, kind='nearest', fill_value='extrapolate')(xn)
        assert np.array_equal(interp_nearest(x, y, xn), expected)


def test_nanpercentile_fast():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(50, 20))
    assert np.allclose(nanpercentile_fast(a, 16, axis=0), np.nanpercentile(a, 16, axis=0))
    a[3, 4] = np.nan
    assert np.allclose(nanpercentile_fast(a, 84, axis=0), np.nanpercentile(a, 84, axis=0), equal_nan=True)


def test_dust_calz_cache_consistent():
    lm = np.linspace(1000, 30000, 50)
    fl = np.ones_like(lm)
    nr = np.arange(len(lm), dtype=float)
    a = dust_calz(lm, fl, 1.0, nr)[0]
    b = dust_calz(lm * 1.1, fl, 1.0, nr)[0]  # different grid; must not reuse the cache
    c = dust_calz(lm, fl, 1.0, nr)[0]
    assert np.array_equal(a, c)
    assert not np.array_equal(a, b)
    # NaN wavelengths propagate as in the original implementation.
    lm2 = lm.copy(); lm2[3] = np.nan
    assert np.isnan(dust_calz(lm2, fl, 1.0, nr)[0][3])


class _MB:
    config_path = CONFIG + '/'


def test_inoue_igm_follows_redshift():
    igm = inoue_igm(_MB)
    lam_obs = np.linspace(8000, 12000, 400)
    y = np.ones_like(lam_obs)
    igm.inoue_igm_abs(lam_obs / (1 + 7.0), y, 7.0)
    t72, _ = igm.inoue_igm_abs(lam_obs / (1 + 7.2), y, 7.2)
    # The Lyman-alpha break must move with redshift (it used to be cached for |dz| < 3%(1+z)).
    lam_break = lam_obs[np.argmax(t72 > 0.5)]
    assert abs(lam_break - 1215.67 * 8.2) < 30


def test_inoue_igm_matches_reference():
    igm = inoue_igm(_MB)
    rng = np.random.default_rng(2)
    for _ in range(50):
        z = rng.uniform(0, 12)
        lam_obs = np.sort(rng.uniform(500, 40000, 200))
        tau_ref = igm.calculate_general_tau(z, lam_obs)
        assert np.allclose(igm._get_tau(z, lam_obs), tau_ref, rtol=1e-10, atol=1e-12)


def test_get_zmc_accepts_floats_and_parameters():
    from lmfit import Parameters
    p = Parameters()
    p.add('zmc', value=2.5)
    assert _get_zmc(p, 1.0) == 2.5
    assert _get_zmc({'zmc': 3.0}, 1.0) == 3.0
    assert _get_zmc({}, 1.0) == 1.0


def test_emcee_chain_burnin_once():
    # gsf discards burn-in through get_chain(discard=...) only; the flattened chain
    # must not be cut again (that emptied the chain for small NWALK).
    import emcee
    nwalk, ndim, nmc = 20, 8, 200
    sampler = emcee.EnsembleSampler(nwalk, ndim, lambda p: -0.5 * np.sum(p**2))
    sampler.run_mcmc(np.random.default_rng(3).normal(size=(nwalk, ndim)), nmc)
    flat = sampler.get_chain(discard=nmc // 2, thin=10, flat=True)
    assert flat.shape[0] == nwalk * (nmc // 2) // 10
