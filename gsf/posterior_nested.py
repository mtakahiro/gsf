'''
Nested sampling (``MC_SAMP NEST``, dynesty) with the same model and likelihood as the MCMC samplers.

The log-likelihood is ``Post.lnprob_emcee`` (posterior_flexible.py), so nebular/AGN templates, xhi,
upper limits (``USE_UPLIM``, ``SNlim``) and the data masks are identical to emcee/zeus. Priors are split:

- Priors that are separable and have an inverse CDF go into the prior transform: the uniform bounds of
  every free parameter, the tabulated redshift prior (``p_prior`` on ``z_prior``), and the normal or
  lognormal priors in ``key_params_prior`` (e.g. ``AVPRIOR_SIGMA``).
- The other priors (SFH polynomial prior, ``neb_correlate``) stay in the likelihood. The log-evidence is
  then offset by a constant that depends only on the prior settings, so compare evidences only between
  runs with the same prior settings.
'''
import numpy as np
from scipy import stats


# Priors that PriorTransform can take over from Post.lnprob_emcee (see `skip_priors` there).
PRIOR_ZMC = 'zmc'
PRIOR_KEY_PARAMS = 'key_params'


class PriorTransform:
    '''
    Maps a point of the unit cube to parameter values, in the order of the free parameters of `out`
    (the same order as the MCMC chain).

    Parameters
    ----------
    mb : Mainbody
    out : lmfit result
        Its free parameters (``vary``) and their bounds define the parameter space.
    '''
    def __init__(self, mb, out):
        self.keys = []
        self.mins = []
        self.maxs = []
        for key in out.params:
            if out.params[key].vary:
                self.keys.append(key)
                self.mins.append(float(out.params[key].min))
                self.maxs.append(float(out.params[key].max))
        self.mins = np.asarray(self.mins)
        self.maxs = np.asarray(self.maxs)
        if not (np.all(np.isfinite(self.mins)) and np.all(np.isfinite(self.maxs))):
            bad = [k for k, lo, hi in zip(self.keys, self.mins, self.maxs) if not (np.isfinite(lo) and np.isfinite(hi))]
            raise ValueError('Nested sampling needs finite bounds for every free parameter; unbounded: %s'%bad)

        # Per-parameter inverse CDF on [min, max]; None means uniform.
        self._ppf = [None] * len(self.keys)
        self.skip_priors = set()

        # Redshift prior (tabulated);
        if getattr(mb, 'fzmc', 0) == 1 and 'zmc' in self.keys:
            ii = self.keys.index('zmc')
            self._ppf[ii] = _TabulatedPPF(mb.z_prior, mb.p_prior, self.mins[ii], self.maxs[ii])
            self.skip_priors.add(PRIOR_ZMC)

        # Normal (AV*) and lognormal priors; same densities as Post.get_normal_prior / get_lognormal_prior.
        key_params_prior = list(getattr(mb, 'key_params_prior', []))
        if key_params_prior:
            for key_param, sigma in zip(key_params_prior, mb.key_params_prior_sigma):
                if key_param not in self.keys:
                    continue
                ii = self.keys.index(key_param)
                if key_param[:2] == 'AV':
                    # Post.get_normal_prior evaluates norm.pdf((y - mu) * sqrt(2) / sigma), mu = 0.
                    dist = stats.norm(loc=0, scale=sigma / np.sqrt(2))
                else:
                    dist = stats.lognorm(sigma)
                self._ppf[ii] = _TruncatedPPF(dist, self.mins[ii], self.maxs[ii])
            self.skip_priors.add(PRIOR_KEY_PARAMS)

    @property
    def ndim(self):
        return len(self.keys)

    def __call__(self, u):
        '''Unit cube -> parameters. Returns a new array; `u` is not modified (dynesty reuses it).'''
        u = np.asarray(u, dtype=float)
        x = self.mins + u * (self.maxs - self.mins)
        for ii, ppf in enumerate(self._ppf):
            if ppf is not None:
                x[ii] = ppf(u[ii])
        return x


class _TruncatedPPF:
    '''Inverse CDF of the frozen scipy distribution `dist` truncated to [lo, hi]. A class, not a
    closure, so that the prior transform can be pickled for a process pool.'''
    def __init__(self, dist, lo, hi):
        self.dist, self.lo, self.hi = dist, lo, hi
        self.clo, self.chi = dist.cdf(lo), dist.cdf(hi)
        if not self.chi > self.clo:
            raise ValueError('The prior has no probability within [%g, %g].'%(lo, hi))

    def __call__(self, u):
        return float(np.clip(self.dist.ppf(self.clo + u * (self.chi - self.clo)), self.lo, self.hi))


class _TabulatedPPF:
    '''
    Inverse CDF of the density used by Post.lnprob_emcee for the redshift: the value of `prob` at the
    nearest point of `grid`, i.e. piecewise constant on cells centred on the grid points, truncated to [lo, hi].
    '''
    def __init__(self, grid, prob, lo, hi):
        grid = np.asarray(grid, dtype=float)
        prob = np.asarray(prob, dtype=float)
        order = np.argsort(grid)
        grid, prob = grid[order], np.clip(prob[order], 0, None)
        edges = np.concatenate([[-np.inf], (grid[1:] + grid[:-1]) / 2, [np.inf]])
        edges = np.clip(edges, lo, hi)
        mass = prob * np.diff(edges)
        if not np.sum(mass) > 0:
            raise ValueError('The redshift prior has no probability within [%g, %g].'%(lo, hi))
        # Cells without probability have no width in the cdf, so they are never drawn.
        self.cdf = np.concatenate([[0], np.cumsum(mass)]) / np.sum(mass)
        self.edges, self.lo, self.hi = edges, lo, hi

    def __call__(self, u):
        return float(np.clip(np.interp(u, self.cdf, self.edges), self.lo, self.hi))


def nested_loglike(theta, post, out, fy, ey, wht, NR, f_fir, skip_priors=(), **kwargs):
    '''
    Log-likelihood for dynesty: Post.lnprob_emcee with the priors that the prior transform already
    applies left out (`skip_priors`). The remaining priors (SFH, neb_correlate) are included.
    '''
    lnp = post.lnprob_emcee(theta, out.params, fy, ey, wht, NR, f_fir, out=out, f_val=True,
                            skip_priors=skip_priors, **kwargs)
    return lnp
