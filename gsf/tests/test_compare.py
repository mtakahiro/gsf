"""gsf-compare: the verdict, the report, and the figure (the fits themselves are not run)."""
import json
import os

import numpy as np
import pytest

from gsf import compare


def _fit(logm, err=0.1, residuals=(0.5, -0.5)):
    m = [10**(logm - err), 10**logm, 10**(logm + err)]
    return {'values': {'MSTEL': m, 'SFR_100MYR': [0.9, 1.0, 1.1], 'T_MW': [0.09, 0.1, 0.11], 'AV0': [0.1, 0.2, 0.3],
                       'ZMC': [5.0, 5.0, 5.0]},
            'bands': [[1.0 + i, r] for i, r in enumerate(residuals)]}


def _fits(nest=(8.0, 8.02), zeus=8.01, emcee=8.0, **kw):
    out = {('NEST', i + 1): _fit(m, **kw) for i, m in enumerate(nest)}
    out.update({('ZEUS', 1): _fit(zeus, **kw), ('EMCEE', 1): _fit(emcee, **kw)})
    return out


def test_consistent():
    fits = _fits()
    res = compare.compare_fits(fits)
    assert res['problems'] == [] and res['bands'] == []
    report = compare.format_report(res, fits)
    assert '\nCONSISTENT' in report and 'Redshift fixed at 5' in report


def test_mcmc_differs_from_nested():
    fits = _fits(zeus=8.6)
    res = compare.compare_fits(fits)
    assert len(res['problems']) == 1
    assert res['problems'][0].startswith('ZEUS: log M* is 0.59 dex higher')
    assert 'Use the nested sampling result' in compare.format_report(res, fits)


def test_nested_runs_differ():
    fits = _fits(nest=(8.0, 8.5), zeus=8.25, emcee=8.25)
    res = compare.compare_fits(fits)
    assert len(res['problems']) == 1 and res['problems'][0].startswith('The nested sampling runs differ')
    assert 'has not converged' in compare.format_report(res, fits)


def test_errors_too_small():
    fits = _fits(err=0.3)
    fits[('EMCEE', 1)] = _fit(8.0, err=0.05)
    problems = compare.compare_fits(fits)['problems']
    assert len(problems) == 1 and problems[0].startswith('EMCEE: the error of log M* is 0.05')


def test_without_nested_sampling():
    fits = {('ZEUS', 1): _fit(8.0), ('EMCEE', 1): _fit(8.5)}
    res = compare.compare_fits(fits)
    assert res['reference'] is None and res['problems'][0].startswith('The fits differ')
    assert 'Add nested sampling' in compare.format_report(res, fits)


def test_no_star_formation_does_not_break_the_logarithm():
    fits = _fits()
    for f in fits.values():
        f['values']['SFR_100MYR'] = [0., 1e-12, 1.0]
    fits[('ZEUS', 1)]['values']['SFR_100MYR'] = [0., 0., 0.]
    assert all(np.all(np.isfinite(list(r['values'].values()))) for r in compare.compare_fits(fits)['rows'])


def test_bands_that_do_not_fit():
    # Only bands that are off in every nested run count.
    fits = _fits(residuals=(4.0, -0.5))
    res = compare.compare_fits(fits)
    assert res['bands'] == [[1.0, 4.0]]
    assert '1.00 micron: data 4.0 sigma above the model' in compare.format_report(res, fits)
    fits[('NEST', 2)]['bands'][0][1] = 1.0
    assert compare.compare_fits(fits)['bands'] == []


def test_run_comparison(monkeypatch, tmp_path, capsys):
    (tmp_path / 'spec_all.asdf').write_text('')
    par = tmp_path / 'my.input'
    par.write_text('ID 1\nNMC 3000\nMC_SAMP EMCEE\nZVIS 1\nDIR_TEMP %s\n' % tmp_path)
    tasks = {}

    def run_fit(task, folder, reuse=False):
        os.makedirs(folder)
        tasks[os.path.basename(folder)] = task
        return None if 'emcee' in folder else folder

    monkeypatch.setitem(__import__('sys').modules, 'dynesty', compare)
    monkeypatch.setattr(compare, '_run_fit', run_fit)
    monkeypatch.setattr(compare, 'read_fit', lambda f: _fit(8.0))
    out = tmp_path / 'out'
    assert compare.main([str(par), '--id', '7', '--z', '5.5', '--out', str(out), '--set', 'SNLIM=2']) == 1
    assert sorted(tasks) == ['emcee_1', 'nest_1', 'nest_2', 'zeus_1']
    assert [tasks[k]['inputs']['NMC'] for k in ('nest_1', 'zeus_1')] == ['1000', '3000']
    assert tasks['nest_1']['inputs']['NEST_SEED'] != tasks['nest_2']['inputs']['NEST_SEED']
    assert all((t['id'], t['z'], t['inputs']['ZVIS'], t['inputs']['SNLIM']) == ('7', 5.5, '0', '2') for t in tasks.values())
    json.dumps(tasks)
    text = (out / 'compare_7.txt').read_text()
    assert 'FAILED, not included: EMCEE' in text and (out / 'compare_7.png').stat().st_size > 0
    assert 'CONSISTENT' in capsys.readouterr().out


def test_missing_templates(tmp_path, capsys):
    par = tmp_path / 'my.input'
    par.write_text('ID 1\nDIR_TEMP %s\n' % tmp_path)
    assert compare.main([str(par), '--samplers', 'EMCEE']) == 1
    assert 'run step 0 first' in capsys.readouterr().err


def test_unknown_sampler(tmp_path):
    with pytest.raises(SystemExit):
        compare.main(['my.input', '--samplers', 'METROPOLIS'])
