#!/usr/bin/env python
'''
Development check: does a fit give the same answer from different starting points, and from two versions of gsf?

The unit tests check that the code computes the right numbers. This runs complete fits, to see whether the answer is
stable. It is not installed with gsf and not part of the test suite. For one input file, it

1. makes several starting points: the walkers of gsf itself (or its best initial fit, with --other), and single
   minimizations that begin at random parameters;
2. with --other, evaluates the log-probability of the same parameter sets with both versions, which must agree;
3. samples from every starting point, with several random seeds (and with both versions, from the same points);
4. prints and plots the medians of the main quantities.

Reading the result:
- log-probabilities differ between versions: the likelihood changed.
- versions agree, starting points differ by much more than the seeds: the chains have not converged. The quoted
  errors are too small. The walkers of gsf itself start from many fits (INIT_NSTART), so they can be right where a
  single starting point is not; nested sampling (MC_SAMP NEST) is the independent check.

The z=0 templates (spec_all.asdf in DIR_TEMP) must exist; run step 0 first. Examples:

    python tools/check_fits.py my.input --jobs 6
    python tools/check_fits.py my.input --other ../gsf-master --set MC_SAMP=EMCEE NMC=2000 --jobs 12

--other is the folder of another checkout of gsf (e.g. `git worktree add ../gsf-master master`). If it has the C++
module, build it there first (`python setup.py build_ext --inplace`). Files go to --out; nothing is written elsewhere.
'''
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Input keywords that hold a path; made absolute, because every fit runs in its own folder.
PATHS = ['CAT_BB', 'CAT_BB_DUST', 'DIR_EXTR', 'DIR_FILT', 'DIR_TEMP', 'DIR_BPASS', 'CONFIG', 'EAZY_PZ']
# Quantities to compare: name in the output file, label, and whether to use the logarithm.
QUANTITIES = [('MSTEL', 'log M*', True), ('SFR_100MYR', 'log SFR(100 Myr)', True), ('T_MW', 'Age (Gyr)', False),
              ('AV0', 'A_V', False), ('ZMC', 'Redshift', False)]


# --- one process per fit -----------------------------------------------------------------------------------------

def prepare_input(inputs, folder):
    '''Folder and input file of one fit, with its own output folder and template folder.'''
    for sub in ('out', 'tmp'):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    link = os.path.join(folder, 'tmp', 'spec_all.asdf')
    if not os.path.lexists(link):
        os.symlink(os.path.join(inputs['DIR_TEMP'], 'spec_all.asdf'), link)
    inputs = dict(inputs, DIR_OUT=os.path.join(folder, 'out', ''), DIR_TEMP=os.path.join(folder, 'tmp', ''))
    file_in = os.path.join(folder, 'fit.input')
    with open(file_in, 'w') as f:
        f.writelines('%s %s\n' % kv for kv in inputs.items())
    return file_in


def random_start(mb, post, out, keys, lo, hi, rng, ntry):
    '''Best of `ntry` Nelder-Mead minimizations that begin at random parameters.'''
    from lmfit import minimize
    best = None
    for _ in range(ntry):
        par = out.params.copy()
        for key, l, h in zip(keys, lo, hi):
            if key[0] == 'A' and key[1:].isdigit():
                l, h = max(l, -2), min(h, 1) # log amplitudes; the full range is mostly negligible light
            par[key].value = rng.uniform(l, h)
        res = minimize(post.residual, par, method='nelder',
                       args=(mb.dict['fy'], mb.dict['ey'], mb.dict['wht2'], mb.f_dust))
        if best is None or res.chisqr < best.chisqr:
            best = res
    return [float(best.params[k].value) for k in keys]


def worker(file_task):
    '''Runs gsf up to the sampling step, where it does the task: 'starts', 'lnprob', or 'fit'.'''
    with open(file_task) as f:
        task = json.load(f)
    os.chdir(task['folder'])
    import matplotlib
    matplotlib.use('Agg')
    import emcee
    import zeus
    import gsf
    import gsf.gsf as pipeline
    from gsf.fitting import Mainbody
    print('gsf from', os.path.dirname(gsf.__file__))

    class Done(BaseException):
        pass

    get_pool, main = Mainbody._get_pool, Mainbody.main

    # The last step before sampling; it receives the log-probability function and its arguments.
    def hook(self, ncpu, fn, args, kwargs):
        post, out = fn.__self__, kwargs['out']
        keys, lo, hi = post._get_vary(out)
        own = [float(out.params[k].value) for k in keys]

        def lnprob(points):
            return [float(fn(np.array(p), *args, **kwargs)) for p in points]

        if task['do'] == 'starts':
            starts = [own] + [random_start(self, post, out, keys, lo, hi, np.random.default_rng(i), task['ntry'])
                              for i in range(1, task['starts'])]
            rng = np.random.default_rng(0)
            width = hi - lo
            near = [np.clip(rng.normal(s, 0.02 * width), lo, hi).tolist() for s in starts
                    for _ in range(task['points'] // (2 * len(starts)))]
            wide = rng.uniform(lo, hi, size=(task['points'] - len(near), len(keys))).tolist()
            points = starts + near + wide
            result = {'keys': keys, 'starts': starts, 'points': points, 'lnprob': lnprob(points)}
        elif task['do'] == 'lnprob':
            result = {'keys': keys, 'lnprob': lnprob(task['points'])}
        else:
            if list(keys) != task['keys']:
                raise ValueError('Free parameters differ: %s and %s' % (list(keys), task['keys']))
            rng = np.random.default_rng(task['seed'])
            pos0 = np.clip(rng.normal(task['start'], 1e-2, size=(self.nwalk, len(keys))), lo, hi)
            used = [True] if task['own_walkers'] else []
            for cls in (emcee.EnsembleSampler, zeus.EnsembleSampler):
                def run_mcmc(sampler, pos, *a, _run=cls.run_mcmc, **k):
                    # Only the first call: zeus runs the burn-in and then goes on from its last positions.
                    if not used:
                        used.append(True)
                        pos = pos0
                    return _run(sampler, pos, *a, **k)
                cls.run_mcmc = run_mcmc
            if not task['own_walkers']:
                np.random.seed(task['seed'])
            return get_pool(self, ncpu, fn, args, kwargs)
        with open(task['result'], 'w') as f:
            json.dump(result, f)
        raise Done

    Mainbody._get_pool = hook
    # Fixed number of steps, for a fair comparison.
    Mainbody.main = lambda self, *a, **k: main(self, *a, **dict(k, check_converge=False))
    np.random.seed(task.get('seed', 0))
    try:
        pipeline.run_gsf_all(prepare_input(task['inputs'], task['folder']), 2)
    except Done:
        return
    if task['do'] == 'fit':
        import asdf
        with asdf.open(os.path.join('out', 'gsf_%s.asdf' % task['inputs']['ID'])) as af:
            pars = af['primary_params']
            result = {}
            for name, _, _ in QUANTITIES:
                if name + '_50' in pars:
                    result[name] = [float(str(getattr(v, 'value', v)).split()[0])
                                    for v in (pars[name + q] for q in ('_16', '_50', '_84'))]
        with open(task['result'], 'w') as f:
            json.dump(result, f)


# --- the comparison ----------------------------------------------------------------------------------------------

def run_task(task, repo):
    '''Runs one task in a new process, with the installed gsf or the one in `repo`. Returns its result or None.'''
    os.makedirs(task['folder'], exist_ok=True)
    task['result'] = os.path.join(task['folder'], 'result.json')
    if os.path.exists(task['result']):
        os.remove(task['result'])
    file_task = os.path.join(task['folder'], 'task.json')
    with open(file_task, 'w') as f:
        json.dump(task, f)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if repo:
        env['PYTHONPATH'] = os.pathsep.join([repo] + env.get('PYTHONPATH', '').split(os.pathsep)).rstrip(os.pathsep)
    log = os.path.join(task['folder'], 'log.txt')
    with open(log, 'w') as f:
        subprocess.run([sys.executable, os.path.abspath(__file__), '--worker', file_task], env=env, stdout=f,
                       stderr=subprocess.STDOUT)
    if not os.path.exists(task['result']):
        print('FAILED: see %s' % log)
        return None
    with open(task['result']) as f:
        return json.load(f)


def compare_lnprob(a, b):
    '''Largest relative difference of two lists of log-probabilities, and the number with different finiteness.'''
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a - b)[ok] / np.maximum(np.abs(a[ok]), 1.)
    return float(np.max(diff, initial=0.)), int(np.sum(np.isfinite(a) != np.isfinite(b)))


def spreads(values):
    '''Spread of the medians between starting points, seeds, and versions, in units of the quoted error.

    values : dict of (version, start, seed) -> (p16, p50, p84)
    '''
    err = np.median([(v[2] - v[0]) / 2. for v in values.values()])
    err = err if err > 0 else np.nan

    def spread(which, fixed):
        '''Largest range over `which` of the mean medians, among runs that share the elements `fixed`.'''
        out = [0.]
        for group in {tuple(k[i] for i in fixed) for k in values}:
            sel = [k for k in values if tuple(k[i] for i in fixed) == group]
            means = [np.mean([values[k][1] for k in sel if k[which] == w]) for w in {k[which] for k in sel}]
            out.append(max(means) - min(means))
        return max(out) / err

    return {'error': err, 'starts': spread(1, [0]), 'seeds': spread(2, [0, 1]), 'versions': spread(0, [1])}


def plot(fits, versions, file_out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(zip(versions, ['#257de0', '#f47230']))
    names = [q for q in QUANTITIES if all(q[0] in r for r in fits.values())]
    starts = sorted({k[1] for k in fits})
    fig, axes = plt.subplots(1, len(names), figsize=(2.7 * len(names) + 1, 0.22 * len(fits) + 0.3 * len(starts) + 1.5),
                             sharey=True, squeeze=False)
    y, ticks = 0., []
    for start in starts:
        y0 = y
        for key in sorted((k for k in fits if k[1] == start), key=lambda k: (versions.index(k[0]), k[2])):
            for ax, (name, _, log) in zip(axes[0], names):
                v = np.log10(fits[key][name]) if log else fits[key][name]
                ax.plot([v[0], v[2]], [y, y], color=colors[key[0]], lw=2)
                ax.plot(v[1], y, 'o', color=colors[key[0]], ms=6, mec='w')
            y += 1
        ticks.append((y0 + y - 1) / 2.)
        y += 1
    for ax, (_, label, _) in zip(axes[0], names):
        ax.set_xlabel(label)
        ax.grid(axis='x', color='#e4e4e4')
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[0, 0].set_ylim(y - 1.5, -0.5)
    axes[0, 0].set_yticks(ticks, ['initial fit' if s == 0 else 'random start %d' % s for s in starts])
    if len(versions) > 1:
        fig.legend(handles=[plt.Line2D([], [], color=colors[v], lw=2, label=v) for v in versions], loc='upper right',
                   ncol=2, frameon=False)
    fig.suptitle('Median and 16-84% range, one line per fit', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(file_out, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='gsf input file')
    ap.add_argument('--id', help='object ID, instead of the one in the input file')
    ap.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE', help='replace keywords of the input file')
    ap.add_argument('--other', help='folder of another checkout of gsf to compare with')
    ap.add_argument('--starts', type=int, default=3, help='number of starting points (default 3)')
    ap.add_argument('--seeds', type=int, default=2, help='random seeds per starting point (default 2)')
    ap.add_argument('--ntry', type=int, default=4, help='minimizations per random starting point (default 4)')
    ap.add_argument('--points', type=int, default=300, help='parameter sets for the log-probability test (default 300)')
    ap.add_argument('--jobs', type=int, default=2, help='fits at the same time; each takes ~1-7 GB (default 2)')
    ap.add_argument('--out', default='check_fits', help='output folder (default ./check_fits)')
    args = ap.parse_args()

    from gsf.function import read_input
    inputs = read_input(args.input)
    inputs.update(kv.split('=', 1) for kv in args.set)
    if args.id:
        inputs['ID'] = args.id
    for key in PATHS:
        if key in inputs:
            path = os.path.abspath(os.path.expandvars(os.path.expanduser(inputs[key])))
            inputs[key] = os.path.join(path, '') if os.path.isdir(path) else path
    if inputs.get('MC_SAMP', 'EMCEE').upper().startswith('NEST'):
        sys.exit('Nested sampling has no starting point; use --set MC_SAMP=EMCEE or ZEUS.')
    if not os.path.exists(os.path.join(inputs.get('DIR_TEMP', ''), 'spec_all.asdf')):
        sys.exit('spec_all.asdf not found in DIR_TEMP (%s); run step 0 first.' % inputs.get('DIR_TEMP'))
    repos = {'this': None}
    if args.other:
        repos['other'] = os.path.abspath(args.other)
        if not os.path.exists(os.path.join(repos['other'], 'gsf', '__init__.py')):
            sys.exit('No gsf in %s' % repos['other'])
    out = os.path.abspath(args.out)

    print('Making %d starting points...' % args.starts)
    base = run_task(dict(do='starts', inputs=inputs, folder=os.path.join(out, 'starts'), starts=args.starts,
                         ntry=args.ntry, points=args.points), None)
    if base is None:
        sys.exit(1)
    for i, lnp in enumerate(base['lnprob'][:args.starts]):
        print('  %-15s ln P = %.2f' % ('initial fit' if i == 0 else 'random start %d' % i, lnp))
    bad = False
    if args.other:
        res = run_task(dict(do='lnprob', inputs=inputs, folder=os.path.join(out, 'lnprob_other'),
                            points=base['points']), repos['other'])
        if res is None or res['keys'] != base['keys']:
            sys.exit('The other version could not be compared (failed, or other free parameters).')
        diff, nbad = compare_lnprob(base['lnprob'], res['lnprob'])
        bad = diff > 1e-6 or nbad > 0
        print('Log-probability of %d parameter sets: largest relative difference %.1e, %d finite in one version only%s'
              % (len(base['points']), diff, nbad, '  <-- DIFFERENT' if bad else ''))

    keys = [(v, i, s) for v in repos for i in range(args.starts) for s in range(1, args.seeds + 1)]

    def run_fit(key):
        version, i, seed = key
        # The walkers of gsf itself for the first starting point; the same points for both versions with --other.
        own = i == 0 and not args.other
        task = dict(do='fit', inputs=inputs if own else dict(inputs, INIT_NSTART='1'), keys=base['keys'], own_walkers=own,
                    folder=os.path.join(out, '%s_start%d_seed%d' % key), start=base['starts'][i], seed=seed)
        return run_task(task, repos[version])

    print('Running %d fits, %d at a time...' % (len(keys), args.jobs))
    with ThreadPoolExecutor(args.jobs) as pool:
        res = pool.map(run_fit, keys)
        fits = {k: r for k, r in zip(keys, res) if r is not None}
    if not fits:
        sys.exit(1)

    print('\nMedians, and their largest spread in units of the quoted error '
          '(starts: * if above 0.5 and above the seeds; needs two or more seeds)')
    print('%-18s %9s %9s  %7s %7s %9s' % ('', 'lowest', 'highest', 'starts', 'seeds', 'versions'))
    for name, label, log in QUANTITIES:
        if not all(name in r for r in fits.values()):
            continue
        vals = {k: np.log10(r[name]) if log else np.array(r[name]) for k, r in fits.items()}
        s = spreads(vals)
        med = [v[1] for v in vals.values()]
        if not np.isfinite(s['error']):
            print('%-18s %9.3f %9.3f   (fixed)' % (label, min(med), max(med)))
            continue
        flag = '*' if args.seeds > 1 and s['starts'] > 0.5 and s['starts'] > s['seeds'] else ''
        print('%-18s %9.3f %9.3f  %6.2f%1s %7.2f %9s' % (label, min(med), max(med), s['starts'], flag, s['seeds'],
                                                       '%.2f' % s['versions'] if args.other else '-'))
    file_plot = os.path.join(out, 'check_fits_%s.png' % inputs['ID'])
    plot(fits, list(repos), file_plot)
    print('Plot: %s' % file_plot)
    sys.exit(1 if bad or len(fits) < len(keys) else 0)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(sys.argv[2])
    else:
        main()
