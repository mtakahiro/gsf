'''
Starting points of the MCMC walkers, and a check that the result does not depend on them.

Different star-formation histories can fit the same photometry about equally well, and the walkers of an ensemble
sampler rarely move from one solution to another. Walkers around one initial fit then return one solution, with errors
that are too small. Here, many fits begin at random parameters, and the walkers are shared among the good ones.
'''
import numpy as np
from scipy.optimize import minimize

# Warn above this median R-hat of the parameters. The median, because single amplitudes of negligible age bins are
# always poorly mixed. In fits of five galaxies, ~1.2 where the MCMC agreed with nested sampling, 1.6-4 elsewhere.
RHAT_WARN = 1.5


def _is_age_amplitude(key):
    return key[0] == 'A' and key[1:].isdigit()


def draw_points(keys, lo, hi, own, n, rng):
    '''
    `n` random points within the bounds. The full range of the (log) amplitudes of the age bins is mostly
    negligible light, so these are drawn around the largest amplitude of `own`; dust from the lower half of its range.
    '''
    lo, hi, own = (np.asarray(x, dtype=float) for x in (lo, hi, own))
    dlo, dhi = lo.copy(), hi.copy()
    ages = np.array([_is_age_amplitude(k) for k in keys], dtype=bool)
    if ages.any():
        top = np.max(own[ages])
        dlo[ages] = np.clip(top - 3., lo[ages], hi[ages])
        dhi[ages] = np.clip(top + 0.5, lo[ages], hi[ages])
    for i, key in enumerate(keys):
        if key[:2] == 'AV' and np.isfinite(hi[i] - lo[i]):
            dhi[i] = lo[i] + 0.5 * (hi[i] - lo[i])
    fixed = ~np.isfinite(dlo) | ~np.isfinite(dhi)
    dlo[fixed] = dhi[fixed] = own[fixed]
    return rng.uniform(dlo, dhi, size=(n, len(keys)))


def find_starts(lnprob, keys, lo, hi, own, nstart, rng, nscreen=200, dlnp=5.):
    '''
    Fits from several starting points.

    Parameters
    ----------
    lnprob : callable
        Log-probability of a parameter vector.
    own : list of arrays
        Parameters of the initial fit(s), always among the starting points.
    nstart : int
        Number of fits. With 1 or less, the best of `own` is returned as it is.
    nscreen : int
        Every other fit begins at the best of this many random points.
    dlnp : float
        Fits within this log-probability of the best are kept.

    Returns
    -------
    points, lnp : arrays, best first
    '''
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    own = [np.clip(np.asarray(x, dtype=float), lo, hi) for x in own]

    def value(x):
        v = float(lnprob(x))
        return v if np.isfinite(v) else -1e10

    def cost(x):
        # Outside of the bounds: the value at the bound and a penalty.
        xc = np.clip(x, lo, hi)
        return -value(xc) + 1e3 * np.sum(np.abs(x - xc))

    vals = [value(x) for x in own]
    best = own[int(np.argmax(vals))]
    if nstart <= 1:
        return np.array([best]), np.array([max(vals)])

    begin = [best]
    for _ in range(nstart - 1):
        pts = draw_points(keys, lo, hi, best, nscreen, rng)
        begin.append(pts[int(np.argmax([value(p) for p in pts]))])
    maxfev = 400 * len(keys)
    points, lnp = list(own), list(vals)
    for x0 in begin:
        res = minimize(cost, x0, method='Nelder-Mead',
                       options={'maxfev': maxfev, 'maxiter': maxfev, 'adaptive': True, 'xatol': 1e-2, 'fatol': 1e-1})
        x = np.clip(res.x, lo, hi)
        points.append(x)
        lnp.append(value(x))
    points, lnp = np.array(points), np.array(lnp)
    order = np.argsort(-lnp, kind='stable')
    order = order[lnp[order] >= lnp[order[0]] - dlnp]
    return points[order], lnp[order]


def walker_positions(points, nwalk, lo, hi, amp, rng):
    '''Walkers shared evenly among `points`, with a scatter `amp`. Returns positions and the point of each walker.'''
    group = np.arange(nwalk) % len(points)
    pos = points[group] + amp * rng.standard_normal((nwalk, points.shape[1]))
    return np.clip(pos, lo, hi), group


def walker_disagreement(chain, keys):
    '''
    Gelman-Rubin statistic (R-hat) of each parameter, with every walker as one chain: about 1 if all walkers cover
    the same range, larger if they stay in different parts of it.

    Parameters
    ----------
    chain : array (steps, walkers, parameters), without burn-in
    '''
    chain = np.asarray(chain, dtype=float)
    n = chain.shape[0]
    if n < 2:
        return {key: np.nan for key in keys}
    within = np.mean(np.var(chain, axis=0, ddof=1), axis=0)
    between = np.var(np.mean(chain, axis=0), axis=0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rhat = np.sqrt((n - 1.) / n + between / within)
    return dict(zip(keys, rhat))
