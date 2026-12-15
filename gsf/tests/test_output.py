"""The single output file gsf_<ID>.asdf and its readers (with the files of earlier versions)."""
import pickle

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from gsf.output import (output_file, update_output, read_output, read_params, read_chain, read_zprob,
                        chain_section, DERIVED_SECTIONS)


def _params():
    return {'meta': {'zmc': 1.87, 'NDIM': 8, 'chi2nu': 3.2}, 'comments': {'chi2nu': 'posterior median'},
            'main': {'zmc': np.array([1.86, 1.87, 1.88]), 'AV0': np.array([0.6, 0.7, 0.8])}}


def test_sections_are_merged_and_dropped(tmp_path):
    d = str(tmp_path)
    update_output(d, '1', {'sed': {'CHI2': 1.0}, 'sfh': {'x': 1}})
    update_output(d, '1', {'params': _params()})
    assert set(read_output(d, '1')) == {'sed', 'sfh', 'params'}
    # A new chain drops the results made from the earlier one.
    chain = pd.DataFrame({'A0': np.arange(5.), 'AV0': np.linspace(0, 1, 5)})
    update_output(d, '1', {'chain': chain_section(chain, burnin=0, nwalkers=10)}, drop=DERIVED_SECTIONS + ('params',))
    assert set(read_output(d, '1')) == {'chain'}
    assert output_file(d, '1').endswith('gsf_1.asdf')


def test_read_params_has_the_fits_layout(tmp_path):
    d = str(tmp_path)
    update_output(d, '7', {'params': _params()})
    p = read_params(d, '7')
    assert p[0].header['ZMC'] == 1.87 and p[0].header['ndim'] == 8 # case-insensitive, like FITS
    assert p[1].data['zmc'][1] == 1.87
    assert 'chi2nu' in p[0].header


def test_read_chain_round_trip(tmp_path):
    d = str(tmp_path)
    chain = pd.DataFrame({'zmc': np.linspace(1.8, 1.9, 7), 'A0': np.arange(7.)})
    update_output(d, '2', {'chain': chain_section(chain, burnin=0, nwalkers=50, niter=100, ndim=2)})
    out = read_chain(d, '2')
    assert list(out['chain'].columns) == ['zmc', 'A0'] # parameter order kept
    assert np.allclose(out['chain']['zmc'], chain['zmc'])
    assert out['nwalkers'] == 50 and out['ndim'] == 2


def test_readers_fall_back_to_files_of_earlier_versions(tmp_path):
    d = str(tmp_path)
    # gsf_params_<ID>.fits
    hdr = fits.Header()
    hdr['ZMC'] = 2.5
    hdr['NDIM'] = 3
    cols = fits.ColDefs([fits.Column(name='zmc', format='E', array=np.array([2.4, 2.5, 2.6]))])
    fits.HDUList([fits.PrimaryHDU(header=hdr), fits.BinTableHDU.from_columns(cols)]).writeto(tmp_path / 'gsf_params_9.fits')
    # gsf_chain_<ID>.cpkl
    with open(tmp_path / 'gsf_chain_9.cpkl', 'wb') as f:
        pickle.dump({'chain': pd.DataFrame({'zmc': [2.4, 2.5]}), 'burnin': 0, 'nwalkers': 4}, f, 2)
    # zprob_<ID>.txt
    (tmp_path / 'zprob_9.txt').write_text('# z p(z)\n2.4 0.5\n2.5 1.0\n')

    p = read_params(d, '9')
    assert p[0].header['zmc'] == 2.5 and np.isclose(p[1].data['zmc'][1], 2.5)
    assert list(read_chain(d, '9')['chain']['zmc']) == [2.4, 2.5]
    assert np.allclose(read_zprob(d, '9')['pz'], [0.5, 1.0])


def test_missing_results_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_params(str(tmp_path), 'none')
    with pytest.raises(FileNotFoundError):
        read_chain(str(tmp_path), 'none')
    assert read_zprob(str(tmp_path), 'none') is None


class _FakeMB:
    has_ZFIX = False
    npeak = 2
    ZEVOL = 0
    Zall = np.array([-0.8, -0.4, 0.0])
    init_zloop = False


def _count_runs(monkeypatch, tmp_path, method, init_zloop):
    import lmfit
    from lmfit import Parameters
    from gsf.function import get_leastsq
    calls = []

    class _Out:
        def __init__(self, params):
            self.params = params
            self.chisqr, self.redchi = 1.0, 1.0

    def fake_minimize(fcn, params, args=(), method=None, kws=None, **kw):
        calls.append(method)
        return _Out(params)

    monkeypatch.setattr(lmfit, 'minimize', fake_minimize)
    monkeypatch.chdir(tmp_path)
    MB = _FakeMB()
    MB.init_zloop = init_zloop
    p = Parameters()
    p.add('A0', value=0, min=-5, max=5)
    p.add('A1', value=0, min=-5, max=5)
    p.add('AV0', value=0.5, min=0, max=4)
    p.add('Z0', value=0, min=-0.8, max=0.0)
    out, chi, Zbest = get_leastsq(MB, MB.Zall, method, None, p, None, np.ones(3), np.ones(3), np.ones(3), 'x')
    return calls, Zbest


def test_global_minimizer_runs_once_with_metallicity_free(monkeypatch, tmp_path):
    calls, Zbest = _count_runs(monkeypatch, tmp_path, 'differential_evolution', False)
    assert calls == ['differential_evolution']
    assert Zbest in _FakeMB.Zall


def test_init_zloop_runs_a_global_minimizer_at_each_metallicity(monkeypatch, tmp_path):
    calls, _ = _count_runs(monkeypatch, tmp_path, 'differential_evolution', True)
    assert len(calls) == len(_FakeMB.Zall)


def test_local_minimizer_starts_at_each_metallicity(monkeypatch, tmp_path):
    calls, _ = _count_runs(monkeypatch, tmp_path, 0, False) # 0 = Powell
    assert calls == ['powell'] * len(_FakeMB.Zall)
