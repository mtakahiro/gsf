'''
Fits one object with several samplers and reports whether they agree (command ``gsf-compare``).

    gsf-compare my.input --id 6115 --jobs 4

By default it runs nested sampling twice with different seeds, ZEUS, and EMCEE. Nested sampling is the reference: it
does not begin from an initial fit, and its two runs show its own scatter. ZEUS and EMCEE start from the same initial
fits, so that these two can agree with each other and still miss a solution.

The samplers share the likelihood, templates, and priors, so their agreement does not show that the model is right.
The report therefore also lists the bands that the model does not fit.

The z=0 templates (``spec_all.asdf`` in ``DIR_TEMP``) must exist: run step 0 first. All files go to ``--out``.
'''
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SAMPLERS = ('NEST', 'ZEUS', 'EMCEE')
NAMES = {'NEST': 'Nested sampling', 'ZEUS': 'ZEUS', 'EMCEE': 'EMCEE'}

# Input keywords that hold a path; made absolute, because every fit runs in its own folder.
PATHS = ['CAT_BB', 'CAT_BB_DUST', 'DIR_EXTR', 'DIR_FILT', 'DIR_TEMP', 'DIR_BPASS', 'CONFIG', 'EAZY_PZ']

# Compared quantities: name in the output file, label, unit, whether the logarithm is used, and the smallest
# difference that matters.
QUANTITIES = [('MSTEL', 'log M*', 'dex', True, 0.05), ('SFR_100MYR', 'log SFR(100 Myr)', 'dex', True, 0.05),
              ('T_MW', 'log age/Gyr', 'dex', True, 0.05), ('AV0', 'A_V', 'mag', False, 0.02),
              ('ZMC', 'Redshift', '', False, 0.001)]

# A median is off if it differs from the reference by more than this many quoted errors.
MAX_SHIFT = 0.5
# Errors are too small if they are below this fraction of the reference's.
MIN_WIDTH = 0.5
# Bands farther than this many sigma from the model are listed.
MAX_RESIDUAL = 3.


# --- one process per fit -----------------------------------------------------------------------------------------

def _worker(file_task):
    '''Runs one fit in the current process, in the folder of the task file.'''
    with open(file_task) as f:
        task = json.load(f)
    folder = os.path.dirname(os.path.abspath(file_task))
    os.chdir(folder)
    import matplotlib
    matplotlib.use('Agg')
    from .gsf import run_gsf_all
    np.random.seed(task['seed'])
    run_gsf_all(os.path.join(folder, 'fit.input'), 1, idman=task['id'], zman=task['z'], delwave=task['delwave'])


def _run_fit(task, folder, reuse=False):
    '''Runs one fit in a new process. Returns the output file, or None if it failed.'''
    file_task = os.path.join(folder, 'task.json')
    if reuse and os.path.exists(file_task):
        with open(file_task) as f:
            done = glob.glob(os.path.join(folder, 'out', 'gsf_*.asdf'))
            if json.load(f) == task and len(done) == 1 and os.path.exists(os.path.join(folder, 'finished')):
                return done[0]
    for sub in ('out', 'tmp'):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    for old in glob.glob(os.path.join(folder, 'out', 'gsf_*.asdf')) + glob.glob(os.path.join(folder, 'finished')):
        os.remove(old)
    link = os.path.join(folder, 'tmp', 'spec_all.asdf')
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.join(task['inputs']['DIR_TEMP'], 'spec_all.asdf'), link)
    inputs = dict(task['inputs'], DIR_OUT=os.path.join(folder, 'out', ''), DIR_TEMP=os.path.join(folder, 'tmp', ''))
    with open(os.path.join(folder, 'fit.input'), 'w') as f:
        f.writelines('%s %s\n' % kv for kv in inputs.items())
    with open(file_task, 'w') as f:
        json.dump(task, f)

    # The same gsf as this one; one thread per fit, because the fits run in parallel.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get('PYTHONPATH')] if p]))
    with open(os.path.join(folder, 'log.txt'), 'w') as f:
        res = subprocess.run([sys.executable, '-c', 'import sys; from gsf.compare import _worker; _worker(sys.argv[1])',
                              file_task], env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    done = glob.glob(os.path.join(folder, 'out', 'gsf_*.asdf'))
    if res.returncode != 0 or len(done) != 1:
        return None
    open(os.path.join(folder, 'finished'), 'w').close()
    return done[0]


def read_fit(file_asdf):
    '''Percentiles (16, 50, 84) of the compared quantities, and the residuals of the bands.'''
    import asdf

    from .plot_summary import _value
    with asdf.open(file_asdf, lazy_load=False, memmap=False) as af:
        pars, sed = af['primary_params'], af['sed']
        values = {name: [float(_value(pars['%s_%d' % (name, p)])) for p in (16, 50, 84)]
                  for name, *_ in QUANTITIES if name + '_50' in pars}
        obs, mod = sed['OBS'], sed['MODEL']
        wave, flux, err = (np.atleast_1d(_value(obs[k])) for k in ('wave_bb', 'fnu_bb', 'enu_bb'))
        wave_mod, flux_mod = (np.atleast_1d(_value(mod[k])) for k in ('wave_bb', 'fnu_bb_50'))
    order = np.argsort(wave_mod)
    model = np.interp(wave, wave_mod[order], flux_mod[order])
    use = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    return {'values': values, 'bands': [[float(w / 1e4), float(r)] for w, r in
                                        zip(wave[use], ((flux - model)[use] / err[use]))]}


# --- the comparison ----------------------------------------------------------------------------------------------

def _scaled(fits, name, log):
    '''{run: (p16, p50, p84)}, in log if `log`. Values far below all medians (e.g. no star formation) are clipped.'''
    vals = {k: np.array(f['values'][name], dtype=float) for k, f in fits.items()}
    if not log:
        return vals
    top = max(v[1] for v in vals.values())
    if not top > 0:
        return None
    return {k: np.log10(np.maximum(v, 1e-4 * top)) for k, v in vals.items()}


def compare_fits(fits):
    '''
    Compares the results of the fits.

    Parameters
    ----------
    fits : dict
        ``{(sampler, run): result of read_fit}``.

    Returns
    -------
    dict with
        reference : 'NEST', or None if there is no nested sampling (then the mean of all fits is used).
        rows : for each quantity, its values and the differences from the reference.
        problems : list of sentences; empty if the samplers agree.
        bands : [wavelength in micron, (data - model)/sigma] of the bands farther than `MAX_RESIDUAL`.
    '''
    ref = [k for k in fits if k[0] == 'NEST']
    others = [s for s in SAMPLERS if s != 'NEST' and any(k[0] == s for k in fits)]
    base = ref or list(fits)
    rows, problems = [], []
    for name, label, unit, log, tiny in QUANTITIES:
        if not all(name in f['values'] for f in fits.values()):
            continue
        vals = _scaled(fits, name, log)
        if vals is None or not np.all(np.isfinite(list(vals.values()))):
            continue
        width = {k: (v[2] - v[0]) / 2. for k, v in vals.items()}
        center, err = np.mean([vals[k][1] for k in base]), np.mean([width[k] for k in base])
        row = {'name': name, 'label': label, 'unit': unit, 'values': {k: v.tolist() for k, v in vals.items()},
               'center': float(center), 'error': float(err), 'fixed': bool(max(width.values()) < 1e-6)}
        rows.append(row)
        if row['fixed']:
            continue
        unit = ' ' + unit if unit else ''
        limit = max(MAX_SHIFT * err, tiny)
        med = [vals[k][1] for k in base]
        row['scatter'] = float(max(med) - min(med))
        if len(base) > 1 and row['scatter'] > limit:
            who = 'The nested sampling runs' if ref else 'The fits'
            problems.append('%s differ in %s by %.2g%s (quoted error %.2g).'
                            % (who, label, row['scatter'], unit, err))
        for s in others if ref else []:
            sel = [k for k in vals if k[0] == s]
            shift = np.mean([vals[k][1] for k in sel]) - center
            wid = np.mean([width[k] for k in sel])
            # The scatter of the nested runs is not the fault of the other sampler.
            if abs(shift) > limit + row['scatter'] / 2.:
                problems.append('%s: %s is %.2g%s %s than with nested sampling (quoted error %.2g).'
                                % (NAMES[s], label, abs(shift), unit, 'higher' if shift > 0 else 'lower', wid))
            elif wid < MIN_WIDTH * err and err - wid > tiny:
                problems.append('%s: the error of %s is %.2g%s, but %.2g with nested sampling.'
                                % (NAMES[s], label, wid, unit, err))
    # Bands that stay off in every reference fit, with their mean residual.
    res = np.array([[r for _, r in fits[k]['bands']] for k in base])
    wave = [w for w, _ in fits[base[0]]['bands']]
    bands = [[w, float(np.mean(r))] for w, r in zip(wave, res.T) if np.all(np.abs(r) > MAX_RESIDUAL)]
    return {'reference': 'NEST' if ref else None, 'rows': rows, 'problems': problems, 'bands': bands}


def _run_name(key, fits):
    return NAMES[key[0]] + (', run %d' % key[1] if sum(k[0] == key[0] for k in fits) > 1 else '')


def format_report(result, fits, title=''):
    '''The comparison as text.'''
    lines = [title, ''] if title else []
    rows = [r for r in result['rows'] if not r['fixed']]
    lines.append('%-24s' % 'Median (-/+ error)' + ''.join('%22s' % r['label'] for r in rows))
    for k in fits:
        lines.append('%-24s' % _run_name(k, fits) + ''.join(
            '%22s' % ('%.2f (-%.2f/+%.2f)' % (v[1], v[1] - v[0], v[2] - v[1])) for v in (r['values'][k] for r in rows)))
    for r in result['rows']:
        if r['fixed']:
            lines.append('%s fixed at %.4g' % (r['label'], r['center']))
    lines.append('')
    if len(fits) < 2:
        lines.append('Only one fit: nothing to compare.')
    elif not result['problems']:
        lines.append('CONSISTENT: the medians agree within %g x the quoted errors.' % MAX_SHIFT)
    else:
        lines.append('NOT CONSISTENT:')
        lines += ['- ' + p for p in result['problems']]
        if any(p.startswith('The nested') for p in result['problems']):
            lines.append('Nested sampling has not converged: use more live points (--nlive) or steps (NEST_STEPS).')
        elif result['reference']:
            lines.append('Use the nested sampling result.')
        else:
            lines.append('Add nested sampling (--samplers NEST ...) to see which one is right.')
    if result['bands']:
        lines.append('')
        lines.append('The model does not fit these bands (more than %g sigma off), whichever sampler is used:' % MAX_RESIDUAL)
        lines += ['- %.2f micron: data %.1f sigma %s the model' % (w, abs(r), 'above' if r > 0 else 'below')
                  for w, r in result['bands']]
    return '\n'.join(lines)


def plot_comparison(result, fits, file_out, title=''):
    '''One row per fit, one panel per quantity; the grey band is the reference.'''
    import matplotlib
    import matplotlib.ticker
    from matplotlib.figure import Figure

    from .plot_summary import COL_DATA, COL_META, COL_MODEL, COL_SFR, STYLE
    colors = {'NEST': COL_DATA, 'ZEUS': COL_MODEL, 'EMCEE': COL_SFR}
    markers = {'NEST': 'o', 'ZEUS': 's', 'EMCEE': 'D'}
    rows = [r for r in result['rows'] if not r['fixed']]
    if not rows:
        return None
    with matplotlib.rc_context(dict(STYLE, **{'xtick.top': False, 'xtick.minor.visible': False})):
        fig = Figure(figsize=(2.0 * len(rows) + 1.4, 0.32 * len(fits) + 1.3))
        axes = fig.subplots(1, len(rows), sharey=True, squeeze=False)[0]
        for ax, r in zip(axes, rows):
            for i, k in enumerate(fits):
                v = r['values'][k]
                ax.plot([v[0], v[2]], [i, i], color=colors[k[0]], lw=1.8, solid_capstyle='round')
                ax.plot(v[1], i, markers[k[0]], color=colors[k[0]], ms=6, mec='white')
            ref = [r['values'][k] for k in fits if k[0] == 'NEST'] or list(r['values'].values())
            ax.axvspan(np.mean([v[0] for v in ref]), np.mean([v[2] for v in ref]), color='#EEEEEE', lw=0, zorder=0)
            ax.set_xlabel(r['label'].replace('M*', '$M_*/M_\\odot$').replace('A_V', '$A_V$ (mag)'))
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.tick_params(axis='y', which='both', length=0)
            for side in ('top', 'left', 'right'):
                ax.spines[side].set_visible(False)
        axes[0].set_ylim(len(fits) - 0.4, -0.6)
        axes[0].set_yticks(range(len(fits)), [_run_name(k, fits) for k in fits])
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.42 / fig.get_figheight()))
        fig.text(0.01, 0.99, title, ha='left', va='top', fontsize=11)
        fig.text(0.01, 0.99 - 0.2 / fig.get_figheight(), 'Median and 16\u201384%% range; grey: %s.' % (
            'mean range of nested sampling' if result['reference'] else 'mean range of all fits'),
            ha='left', va='top', fontsize=8, color=COL_META)
        fig.savefig(file_out)
    return file_out


def run_comparison(parfile, idman=None, zman=None, samplers=SAMPLERS, nest_runs=2, nlive=1000, jobs=2, delwave=1.,
                   out=None, replace=None, reuse=False, verbose=True):
    '''
    Fits one object with several samplers, and compares the results.

    Parameters
    ----------
    parfile : str
        gsf input file. Its ``MC_SAMP`` is ignored; ``NMC`` and ``NWALK`` are used for ZEUS and EMCEE.
    idman, zman : str, float, optional
        Object ID and redshift, instead of those in the input file.
    samplers : list of str
        Any of 'NEST', 'ZEUS', and 'EMCEE'.
    nest_runs : int
        Number of nested sampling runs, with different seeds.
    nlive : int
        Live points of nested sampling.
    jobs : int
        Fits at the same time.
    delwave : float
        Wavelength step of the templates, in Angstrom.
    out : str, optional
        Output folder. Default: ``compare_<ID>``.
    replace : dict, optional
        Keywords of the input file to replace.
    reuse : bool
        Keep the finished fits of an earlier run in `out` that had the same settings.

    Returns
    -------
    dict
        Output of `compare_fits`, with ``fits``, ``report``, and ``failed`` (names of the fits that failed).
    '''
    from .function import read_input
    say = (lambda s: print(s, flush=True)) if verbose else (lambda s: None)
    samplers = [s.upper() for s in samplers]
    unknown = [s for s in samplers if s not in SAMPLERS]
    if unknown or not samplers:
        raise ValueError('Samplers must be from %s, not %s' % (', '.join(SAMPLERS), ', '.join(unknown) or 'none'))
    if 'NEST' in samplers:
        try:
            import dynesty  # noqa: F401
        except ImportError:
            raise ImportError('Nested sampling needs dynesty: pip install "gsf-sed[nested]"') from None
    inputs = dict(read_input(parfile), **(replace or {}))
    for key in PATHS:
        if key in inputs:
            path = os.path.abspath(os.path.expandvars(os.path.expanduser(inputs[key])))
            inputs[key] = os.path.join(path, '') if os.path.isdir(path) else path
    if not os.path.exists(os.path.join(inputs.get('DIR_TEMP', ''), 'spec_all.asdf')):
        raise FileNotFoundError('spec_all.asdf not found in DIR_TEMP (%s); run step 0 first.' % inputs.get('DIR_TEMP'))
    name = str(idman if idman is not None else inputs['ID'])
    inputs.update(ZVIS='0', NCPU='0') # no questions; the fits already run in parallel
    out = os.path.abspath(out or 'compare_%s' % name)

    # The slow ones first.
    keys = [(s, i) for s in SAMPLERS if s in samplers for i in range(1, (nest_runs if s == 'NEST' else 1) + 1)]
    t0 = time.time()

    def run(key):
        sampler, i = key
        own = dict(inputs, MC_SAMP=sampler)
        if sampler == 'NEST':
            own.update(NMC=str(int(nlive)), NEST_SEED=str(i))
        task = dict(inputs=own, id=None if idman is None else name, z=None if zman is None else float(zman), seed=i,
                    delwave=float(delwave))
        folder = os.path.join(out, '%s_%d' % (sampler.lower(), i))
        file_fit = _run_fit(task, folder, reuse=reuse)
        say('  %-18s %s (%.1f min)' % (_run_name(key, keys), 'done' if file_fit else 'FAILED: see %s' % os.path.join(
            folder, 'log.txt'), (time.time() - t0) / 60.))
        return file_fit

    say('Fitting %s: %d fits, %d at a time. Nested sampling can take 10 minutes or more.' % (name, len(keys), jobs)
        if 'NEST' in samplers else 'Fitting %s: %d fits, %d at a time.' % (name, len(keys), jobs))
    with ThreadPoolExecutor(max(1, int(jobs))) as pool:
        files = dict(zip(keys, pool.map(run, keys)))
    fits = {k: read_fit(f) for k, f in files.items() if f}
    failed = [_run_name(k, keys) for k in keys if not files[k]]
    if not fits:
        raise RuntimeError('All fits failed; see the log.txt files in %s' % out)

    result = compare_fits(fits)
    report = format_report(result, fits, title='gsf-compare: %s' % name)
    if failed:
        report += '\n\nFAILED, not included: %s' % '; '.join(failed)
    result.update(fits=fits, report=report, failed=failed)
    with open(os.path.join(out, 'compare_%s.txt' % name), 'w') as f:
        f.write(report + '\n')
    file_plot = plot_comparison(result, fits, os.path.join(out, 'compare_%s.png' % name), title='ID %s' % name)
    say('\n' + report + '\n')
    say('Files: %s%s' % (out, '' if file_plot is None else ' (plot: %s)' % os.path.basename(file_plot)))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(prog='gsf-compare', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='gsf input file')
    ap.add_argument('--id', help='object ID, instead of the one in the input file')
    ap.add_argument('--z', type=float, help='redshift, instead of the one in the input file')
    ap.add_argument('--samplers', nargs='+', default=list(SAMPLERS), metavar='SAMPLER', type=str.upper,
                    choices=SAMPLERS, help='any of NEST, ZEUS, EMCEE (default: all)')
    ap.add_argument('--nest-runs', type=int, default=2, help='nested sampling runs, with different seeds (default 2)')
    ap.add_argument('--nlive', type=int, default=1000, help='live points of nested sampling (default 1000)')
    ap.add_argument('--jobs', type=int, default=2, help='fits at the same time; each takes ~1-7 GB (default 2)')
    ap.add_argument('--delwave', type=float, default=1., help='wavelength step of the templates in Angstrom (default 1)')
    ap.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE', help='replace keywords of the input file')
    ap.add_argument('--out', help='output folder (default ./compare_<ID>)')
    ap.add_argument('--reuse', action='store_true', help='keep the finished fits of an earlier run with the same settings')
    args = ap.parse_args(argv)
    if any('=' not in kv for kv in args.set):
        ap.error('--set needs KEY=VALUE')
    try:
        result = run_comparison(args.input, idman=args.id, zman=args.z, samplers=args.samplers,
                                nest_runs=args.nest_runs, nlive=args.nlive, jobs=args.jobs, delwave=args.delwave,
                                out=args.out, replace=dict(kv.split('=', 1) for kv in args.set), reuse=args.reuse)
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        print('gsf-compare: %s' % e, file=sys.stderr)
        return 1
    return 1 if result['failed'] else 0


if __name__ == '__main__':
    sys.exit(main())
