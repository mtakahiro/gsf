"""Resampling of the templates to `delwave` steps."""
import re
from pathlib import Path

import numpy as np
import pytest

import gsf
from gsf.function import band_average, filter_grid, resample_mean


def _spectrum(step=1.0):
    # Lines of one native pixel, on a sloped continuum, as in the BPASS nebular templates.
    x = np.arange(1000., 9000., step)
    y = 1.0 - 1e-5 * x
    lines = {4862.: 50., 5008.: 200., 6564.: 150.}
    for x0, f in lines.items():
        y[np.argmin(np.abs(x - x0))] += f / step
    return x, y, lines


@pytest.mark.parametrize('delwave', [0.7, 1., 5., 10., 20., 50.])
def test_line_flux_is_conserved(delwave):
    x, y, lines = _spectrum()
    x_new = np.arange(x.min(), x.max(), delwave)
    y_new = resample_mean(x, y, x_new)
    for x0, f in lines.items():
        con = np.abs(x_new - x0) < 70
        assert np.sum((y_new - (1.0 - 1e-5 * x_new))[con]) * delwave == pytest.approx(f, rel=1e-3)


def test_linear_spectrum_is_unchanged():
    x = np.sort(np.random.default_rng(1).uniform(1000, 2000, 500))
    x_new = np.arange(x.min(), x.max(), 7.)
    np.testing.assert_allclose(resample_mean(x, 3 + 0.1 * x, x_new)[1:-1], (3 + 0.1 * x_new)[1:-1])
    np.testing.assert_allclose(resample_mean(x, np.full(len(x), 2.), x_new), 2.)


def test_outside_of_the_input():
    out = resample_mean([10., 20., 30.], [1., 2., 3.], np.arange(0., 60., 10.))
    np.testing.assert_allclose(out[[0, 4, 5]], [1., 3., 3.])


@pytest.mark.parametrize('delwave', [5., 20.])
def test_band_flux_of_lines(delwave):
    x, y, _ = _spectrum()
    lfil = np.arange(4600., 5400., 5.)
    ffil = np.exp(-0.5 * ((lfil - 5000.) / 130.)**2)

    def band(xx, yy):
        lam, w = filter_grid(lfil, ffil, dlam_spec=xx[1] - xx[0])
        return band_average(lam, w, xx, yy)

    x_new = np.arange(x.min(), x.max(), delwave)
    assert band(x_new, resample_mean(x, y, x_new)) == pytest.approx(band(x, y), rel=0.01)


def test_templates_use_it():
    source = (Path(gsf.__file__).parent / 'templates.py').read_text()
    assert 'resample_mean(lm0_orig' in source
    assert not re.search(r'interp1d\(lm0_orig', source)
