"""filconv: band averages accurate on coarse spectra (no FSPS data needed)."""
import os

import numpy as np

import gsf
from gsf.paths import get_config_dir
from gsf.function import filconv, filconv_fast, filter_grid, band_average

CONFIG = get_config_dir() # installed package or source tree
DIR_FILT = os.path.join(CONFIG, 'filter', '')
FILTS = ['1', '4', '6', '203', '205', '209', '18']


def _reference(band, l0, f0):
    fd = np.loadtxt(DIR_FILT + '%s.fil'%band)
    lam = np.linspace(fd[:,1].min(), fd[:,1].max(), 200000)
    rr = np.interp(lam, fd[:,1], fd[:,2])
    ff = np.interp(lam, l0, f0)
    return np.trapezoid(rr / lam * ff, lam) / np.trapezoid(rr / lam, lam)


def test_filconv_accurate_on_coarse_steep_spectrum():
    # A spectrum with a sharp break, sampled at 60 AA.
    l0 = np.arange(2000., 100000., 60.)
    f0 = np.where(l0 < 3500., 0.05, 1.) * (l0 / 5000.)**2
    _, fnu = filconv(FILTS, l0, f0, DIR_FILT)
    ref = np.array([_reference(b, l0, f0) for b in FILTS])
    assert np.allclose(fnu, ref, rtol=2e-3)


def test_filconv_cached_equals_uncached():
    class MB:
        pass
    mb = MB()
    l0 = np.arange(2000., 100000., 20.)
    f0 = (l0 / 5000.)**-1
    lc1, f1, w1 = filconv(FILTS, l0, f0, DIR_FILT, fw=True, MB=mb, f_regist=True)
    lc2, f2, w2 = filconv(FILTS, l0, f0, DIR_FILT, fw=True, MB=mb, f_regist=False)
    assert np.array_equal(f1, f2) and np.array_equal(lc1, lc2) and np.array_equal(w1, w2)


def test_filconv_fast_matches_filconv():
    l0 = np.arange(2000., 100000., 30.)
    f0 = (l0 / 5000.)**1.5
    band = {}
    for b in FILTS:
        fd = np.loadtxt(DIR_FILT + '%s.fil'%b)
        band['%s_lam'%b], band['%s_res'%b] = fd[:,1], fd[:,2] / fd[:,2].max()
    lc1, f1 = filconv(FILTS, l0, f0, DIR_FILT)
    lc2, f2 = filconv_fast(FILTS, band, l0, f0)
    assert np.allclose(f1, f2, rtol=1e-12) and np.allclose(lc1, lc2)


def test_filconv_unsorted_and_flat():
    l0 = np.arange(2000., 100000., 50.)
    f0 = np.full_like(l0, 3.)
    order = np.random.default_rng(1).permutation(len(l0))
    _, fnu = filconv(FILTS, l0[order], f0[order], DIR_FILT)
    assert np.allclose(fnu, 3.)


def test_narrow_filter_coarser_spectrum():
    # Fewer than two spectral pixels inside the filter: still the interpolated value, not 0.
    lfil = np.linspace(5000., 5020., 21)
    rr = np.ones_like(lfil)
    lam, w = filter_grid(lfil, rr, dlam_spec=100.)
    l0 = np.array([4900., 5100.])
    assert np.isclose(band_average(lam, w, l0, np.array([1., 3.])), 2.1, rtol=1e-3)


def test_partial_coverage_is_mean_over_covered_part():
    lfil = np.linspace(5000., 6000., 101)
    lam, w = filter_grid(lfil, np.ones_like(lfil))
    l0 = np.linspace(5500., 7000., 100)
    assert np.isclose(band_average(lam, w, l0, np.full(100, 2.)), 2.)
    assert band_average(lam, w, np.array([7000., 8000.]), np.ones(2)) == 0.
