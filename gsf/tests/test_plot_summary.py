import numpy as np
from gsf.plot_summary import param_label, _fmt_err


def test_param_label():
    assert param_label('A3', ages=[0.01, 0.03, 0.1, 0.3]).startswith(r'$\log A$')
    assert '0.3' in param_label('A3', ages=[0.01, 0.03, 0.1, 0.3])
    assert param_label('AV0') == r'$A_V$ [mag]'
    assert param_label('zmc') == r'$z$'
    assert param_label('unknown_par') == r'unknown\_par'


def test_fmt_err():
    assert _fmt_err([0.9, 1.0, 1.1], 2) == r'1.00\pm0.10'
    assert _fmt_err([0.5, 1.0, 2.0], 1) == '1.0^{+1.0}_{-0.5}'
    assert _fmt_err([np.nan, np.nan, np.nan]) is None
