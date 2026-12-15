"""Regression tests for class_plot fixes (no FSPS data needed)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import asdf
from astropy.io import fits
from scipy.special import erf

from gsf.class_plot import PLOT, _chi_nondetection, _read_fits, _read_asdf_tree


class MockMB:
    def __init__(self):
        self.age = np.array([0.5, 1.0, 2.0])
        self.has_ZFIX = False
        self.ZEVOL = True
        self.inputs = {'NIMF': 0}
        self.ID = 'test'
        self.f_dust = False
        self.dict = {}


def test_define_axis_sfh_creates_one_figure():
    p = PLOT(MockMB())
    plt.close('all')
    for skip_zhist in [True, False]:
        for f_log_sfh in [True, False]:
            n0 = len(plt.get_fignums())
            axes = p.define_axis_sfh(f_log_sfh=f_log_sfh, skip_zhist=skip_zhist)
            assert len(plt.get_fignums()) == n0 + 1
            assert axes['ax1'].figure is axes['fig']
            plt.close(axes['fig'])
    assert len(plt.get_fignums()) == 0


def test_chi_nondetection_matches_erf_form_and_stays_finite():
    sig = np.array([1.0, 2.0, 0.5])
    model = np.array([0.0, 1.0, 0.7])
    x = (sig - model) / (np.sqrt(2) * sig)
    naive = np.sum(np.log(np.sqrt(np.pi / 2) * sig * (1 + erf(x))))
    assert np.isclose(_chi_nondetection(sig, model), naive)
    # A model far above the limit: erf rounds to -1, but the term must stay finite and keep decreasing.
    far = [_chi_nondetection([1.0], [m]) for m in [5., 10., 20.]]
    assert np.all(np.isfinite(far))
    assert far[0] > far[1] > far[2]


def _setup_chi2(scale=1.0):
    mb = MockMB()
    fy = np.array([10., 20., 30., 0.5]) * scale
    ey = np.array([1., 2., 3., 1.]) * scale
    model = np.array([11., 18., 30., 0.2]) * scale
    mb.dict = {'fy': fy, 'ey': ey, 'x': np.arange(4.), 'x_ex': []}
    return PLOT(mb), model, np.ones(4)


def test_show_chi2_is_sum_of_squared_normalised_residuals():
    p, model, wht = _setup_chi2()
    chi2, conw, con_up, chi_nd, nod, fin_chi2, bic, aic = p.show_chi2(None, model, wht, 1, SNlim=3, f_chind=False)
    fy, ey = p.mb.dict['fy'], p.mb.dict['ey']
    expected = np.sum((((fy - model) / ey)**2)[conw])
    assert np.isclose(chi2, expected)
    assert np.isclose(chi2, 1. + 1. + 0.)


def test_show_chi2_independent_of_flux_units():
    res = []
    for scale in [1.0, 1e-19]:
        p, model, wht = _setup_chi2(scale)
        chi2, conw, con_up, chi_nd, nod, fin_chi2, bic, aic = p.show_chi2(None, model, wht, 1, SNlim=3, f_chind=False)
        res.append((chi2, bic, aic))
    assert np.allclose(res[0], res[1])


def test_read_helpers_return_data_after_closing(tmp_path):
    ffits = str(tmp_path / 't.fits')
    col = fits.Column(name='A0', format='D', array=np.arange(3.))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns([col])]).writeto(ffits)
    hdul = _read_fits(ffits)
    os.remove(ffits)
    assert np.array_equal(hdul[1].data['A0'], np.arange(3.))

    fasdf = str(tmp_path / 't.asdf')
    asdf.AsdfFile({'ML': {'ms_0': np.arange(4.)}}).write_to(fasdf)
    tree = _read_asdf_tree(fasdf)
    os.remove(fasdf)
    assert np.array_equal(tree['ML']['ms_0'], np.arange(4.))


def test_clean_files_without_shell(tmp_path):
    mb = MockMB()
    mb.DIR_OUT = str(tmp_path) + '/'
    (tmp_path / 'gsf_spec_test.fits').write_text('x')
    PLOT(mb)._clean_files()  # other files are missing: must not fail
    assert not (tmp_path / 'gsf_spec_test.fits').exists()


def _setup_bb():
    mb = MockMB()
    mb.dict = {'xbb': np.array([4000., 8000., 15000.]), 'fybb': np.array([10., 20., 0.5]),
               'eybb': np.array([1., 1., 1.]), 'exbb': np.array([100., 200., 300.]), 'NRbb': np.array([10000, 10001, 10002])}
    mb.data = {}
    p = PLOT(mb)
    fig = plt.figure()
    p.axes = {'ax1': fig.add_subplot(111)}
    return p, fig


def test_plot_bb_sed_bbbox():
    for f_bbbox in [True, False]:
        p, fig = _setup_bb()
        _, leng = p.plot_bb_sed(1.0, 3, f_bbbox=f_bbbox)
        assert leng is not None and p.leng == leng
        plt.close(fig)


def test_update_axis_sed_without_photometry():
    p, fig = _setup_bb()
    p.mb.dict['ey'] = np.array([1., 1.])
    # ymax is None when there is no photometry; plotting the filters must be skipped, not crash.
    p.update_axis_sed(5000, 20000, None, 1e-19, 1.0, np.ones(2), f_plot_filter=True)
    plt.close(fig)
