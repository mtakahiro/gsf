"""Starting points of the MCMC walkers (no FSPS data needed)."""
import numpy as np

from gsf.starts import draw_points, find_starts, walker_positions, walker_disagreement

KEYS = ['A0', 'A1', 'AV0']
LO, HI = np.array([-10., -10., 0.]), np.array([10., 10., 4.])


def _two_peaks(x):
    '''Two solutions; the one at (0.5, -1, 0.3) is better by 3.'''
    a = -0.5 * np.sum(((x - np.array([0.5, -1.0, 0.3])) / 0.05)**2)
    b = -0.5 * np.sum(((x - np.array([-1.0, 0.4, 1.0])) / 0.05)**2) - 3
    return np.logaddexp(a, b)


def test_finds_both_solutions_from_the_worse_one():
    pts, lnp = find_starts(_two_peaks, KEYS, LO, HI, [[-1.0, 0.4, 1.0]], 16, np.random.default_rng(1))
    assert np.allclose(pts[0], [0.5, -1.0, 0.3], atol=0.05)
    assert np.all(np.diff(lnp) <= 0) and np.all(lnp >= lnp[0] - 5)
    assert np.any(np.all(np.abs(pts - [-1.0, 0.4, 1.0]) < 0.1, axis=1)) # the other one is kept too


def test_bad_fits_are_dropped():
    pts, _ = find_starts(lambda x: _two_peaks(x) - 100 * (x[0] < 0), KEYS, LO, HI, [[-1.0, 0.4, 1.0]], 16,
                         np.random.default_rng(1))
    assert np.all(pts[:, 0] > 0)


def test_one_start_is_the_best_initial_fit_unchanged():
    own = [[-1.0, 0.4, 1.0], [0.5, -1.0, 0.3]]
    pts, lnp = find_starts(_two_peaks, KEYS, LO, HI, own, 1, np.random.default_rng(1))
    assert np.array_equal(pts, [own[1]]) and len(lnp) == 1


def test_same_seed_same_starts():
    a, b = (find_starts(_two_peaks, KEYS, LO, HI, [[0., 0., 0.]], 4, np.random.default_rng(3))[0] for _ in range(2))
    assert np.array_equal(a, b)


def test_never_minus_infinity_and_within_bounds():
    # A log-probability that is -inf in part of the parameter space, with its peak at a bound.
    def lnprob(x):
        return -np.inf if x[1] > 5 else -np.sum((x - np.array([0., 0., -1.]))**2)
    pts, lnp = find_starts(lnprob, KEYS, LO, HI, [[0., 6., 1.]], 6, np.random.default_rng(1))
    assert np.all(np.isfinite(lnp)) and np.all((pts >= LO) & (pts <= HI))
    assert pts[0][2] < 0.05


def test_draw_points():
    lo, hi = np.array([-10., -10., 0., -np.inf]), np.array([10., 10., 4., np.inf])
    p = draw_points(KEYS + ['other'], lo, hi, [2.0, -5.0, 0.1, 7.0], 500, np.random.default_rng(1))
    assert p[:, :2].min() > -1.01 and p[:, :2].max() < 2.51 and p[:, :2].max() > 2
    assert p[:, 2].min() >= 0 and p[:, 2].max() <= 2
    assert np.all(p[:, 3] == 7.0) # no finite bounds: not drawn


def test_walkers_are_shared_and_distinct():
    pts = np.array([[0., 0., 0.], [1., 1., 1.], [-2., 1., 3.]])
    pos, group = walker_positions(pts, 20, LO, HI, 1e-2, np.random.default_rng(1))
    assert np.array_equal(np.bincount(group), [7, 7, 6])
    assert np.all(np.abs(pos - pts[group]) < 0.06) and np.all(pos >= LO)
    assert np.linalg.matrix_rank(pos - pos.mean(axis=0)) == 3 # emcee needs independent walkers


def test_walker_disagreement():
    rng = np.random.default_rng(1)
    chain = rng.standard_normal((500, 20, 2))
    chain[:, 10:, 1] += 5 # half of the walkers stay elsewhere
    r = walker_disagreement(chain, ['A0', 'A1'])
    assert abs(r['A0'] - 1) < 0.02 and r['A1'] > 2
