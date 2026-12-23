"""The C++ module (gsf._native) must give the results of the Python code (no FSPS data needed)."""
import os

import numpy as np
import pytest

from gsf import native
from gsf.tests.test_model_speed import _make, ZGAL

needs_native = pytest.mark.skipif(not native.available(), reason='C++ module not built')


def test_module_is_built_when_required():
    # Set in the CI, so that a failed build of the optional module does not go unnoticed.
    if os.environ.get('GSF_REQUIRE_NATIVE') == '1':
        assert native.available()


def test_can_be_turned_off(monkeypatch):
    monkeypatch.setenv('GSF_NATIVE', '0')
    assert not native.enabled()
    MB, fnc = _make()
    assert fnc._native_grid(fnc._bb_lam('lib')) is None


@needs_native
@pytest.mark.parametrize('zmc', [0., 0.3, 1.1, 1.2, 1.9, 2., 3.2, 4.69, 4.7, 5.5, 8., 14.])
def test_igm_transmission(zmc, monkeypatch):
    MB, fnc = _make()
    for lam_r in (np.arange(300., 3000., 1.7), np.geomspace(650., 1e5, 4000), np.arange(2000., 3000., 5.)):
        monkeypatch.setenv('GSF_NATIVE', '0')
        ref = fnc._igm_transmission(lam_r, zmc)
        monkeypatch.setenv('GSF_NATIVE', '1')
        out = fnc._native_grid(lam_r).transmission(zmc)
        assert np.max(np.abs(out - ref)) < 1e-12


@needs_native
def test_band_fluxes(monkeypatch):
    MB, fnc = _make()
    rng = np.random.default_rng(0)
    grids = [np.arange(500., 30000., 5.),
             np.sort(rng.uniform(300., 40000., 3000)),  # irregular; pixels finer and coarser than the filters
             np.linspace(300., 90000., 40),             # a few pixels per filter
             np.arange(1500., 2600., 3.)]               # covers some filters in part, and others not at all
    for lam_r in grids:
        for zmc in (0., 0.013, 1.7, ZGAL, 3.21457, 7.9):
            fnu = rng.lognormal(size=len(lam_r))
            monkeypatch.setenv('GSF_NATIVE', '0')
            ref = fnc._band_fluxes(lam_r, fnu, zmc)
            monkeypatch.setenv('GSF_NATIVE', '1')
            out = fnc._native_grid(lam_r).bands(fnu, zmc)
            assert np.array_equal(out != 0, ref != 0)
            assert np.max(np.abs(out - ref)) < 1e-10 * np.max(np.abs(ref), initial=1.)


@needs_native
def test_unsuitable_grid_uses_python(monkeypatch):
    monkeypatch.setenv('GSF_NATIVE', '1')
    MB, fnc = _make()
    lam_r = np.array([1000., 2000., 2000., 3000.])
    assert fnc._native_grid(lam_r) is None


@needs_native
def test_follows_new_filters_and_grid(monkeypatch):
    monkeypatch.setenv('GSF_NATIVE', '1')
    MB, fnc = _make()
    lam_r = np.arange(500., 30000., 5.)
    g1 = fnc._native_grid(lam_r)
    assert fnc._native_grid(lam_r.copy()) is g1
    # Same length and ends, other wavelengths in between.
    lam2 = lam_r.copy()
    lam2[1:-1] += 1.
    assert fnc._native_grid(lam2) is not g1
    MB.filts = MB.filts[:3]
    assert len(fnc._native_grid(lam_r).bands(np.ones(len(lam_r)), ZGAL)) == 3
