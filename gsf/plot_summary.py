'''
Summary figures of a gsf fit, drawn from the output file ``gsf_<ID>.asdf``.

These figures need only that file, so they can be redrawn at any time without refitting::

    from gsf.plot_summary import plot_sed_summary, plot_sfh_summary
    plot_sed_summary('output/gsf_43114.asdf')
    plot_sfh_summary('output/gsf_43114.asdf')

The style is set inside a ``matplotlib.rc_context``, so it does not change the caller's settings.
'''
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# Colours: one strong hue for the model, black for the data, greys for context.
# All distinguishable in greyscale and for colour-blind readers.
COL_DATA = '#111111'
COL_MODEL = '#2166AC'
COL_MODEL_BAND = '#9EC3E6'
COL_INTRINSIC = '#8C8C8C'
COL_FILTER = '#D9D9D9'
COL_META = '#6B6B6B'
COL_SFR = '#B2182B'
COL_SFR_BAND = '#F4A582'

STYLE = {
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.minor.size': 2,
    'ytick.minor.size': 2,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'legend.frameon': False,
    'legend.handlelength': 1.6,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.04,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}


def _value(x):
    '''Plain float/array from an astropy Quantity, numpy scalar or string.'''
    if hasattr(x, 'value'):
        x = x.value
    if isinstance(x, str):
        try:
            return float(x)
        except ValueError:
            return np.nan
    return np.asarray(x, dtype=float) if np.ndim(x) else float(x)


def _get(d, *keys, default=None):
    '''First key present in the dict, trying each name in upper and lower case.'''
    for k in keys:
        for kk in (k, k.upper(), k.lower()):
            if kk in d:
                return d[kk]
    return default


def read_summary(file_asdf):
    '''Read the parts of ``gsf_<ID>.asdf`` that the summary figures use.'''
    import asdf
    with asdf.open(file_asdf, lazy_load=False, memmap=False) as af:
        tree = af.tree
        sed = tree['sed']
        sfh = tree['sfh']
        par = tree.get('primary_params', {})
        obs = _get(sed, 'OBS')
        mod = _get(sed, 'MODEL')
        out = {
            'id': str(_get(sed, 'ID', default='')),
            'z': _value(_get(sed, 'REDSHIFT', default=np.nan)),
            'obs': {
                'wave': _value(obs['wave_bb']), 'fnu': _value(obs['fnu_bb']), 'enu': _value(obs['enu_bb']),
            },
            'model': {
                'wave': _value(mod['wave']),
                'fnu': [_value(mod['fnu_%d'%p]) for p in (16, 50, 84)],
                'fnu_noattn': _value(mod['fnu_noattn_50']) if 'fnu_noattn_50' in mod else None,
                'wave_bb': _value(mod['wave_bb']),
                'fnu_bb': _value(mod['fnu_bb_50']),
            },
            'spec': [],
            'filters': {},
            'params': {},
            'fit': {},
            'sfh': {},
        }
        for ii in range(3):
            if 'fg%d'%ii in obs:
                out['spec'].append((_value(obs['wg%d'%ii]), _value(obs['fg%d'%ii]), _value(obs['eg%d'%ii])))
        resp = _get(sed, 'FILTER_RESPONSE', default=None)
        if resp is not None and 'filters' in resp:
            for key, f in resp['filters'].items():
                out['filters'][str(key)] = (_value(f['wave']), _value(f['response']))
        for key in ('ZMC', 'MSTEL', 'AV0', 'T_MW', 'T_LW', 'Z_MW', 'SFR_100MYR'):
            vals = [_value(_get(par, '%s_%d'%(key, p), default=np.nan)) for p in (16, 50, 84)]
            out['params'][key] = vals
        for key in ('CHI2', 'REDUCED-CHI2', 'NO-OF-EFFECTIVE-DATA-POINTS', 'NO-OF-NONDETECTIOIN', 'NO-OF-PARAMS'):
            out['fit'][key] = _value(_get(sed, key, default=np.nan))
        s = _get(sfh, 'SFH')
        for key in ('time', 'time_l', 'time_u', 'SFR16', 'SFR50', 'SFR84', 'Mstel16', 'Mstel50', 'Mstel84',
                    'logZ16', 'logZ50', 'logZ84'):
            if key in s:
                out['sfh'][key] = _value(s[key])
    return out


def _fmt_err(v, ndig=2):
    '''"x.xx +a -b" (or "x.xx ± a") from 16/50/84 percentiles, in mathtext.'''
    lo, med, hi = v
    if not np.isfinite(med):
        return None
    up, dn = hi - med, med - lo
    f = '%%.%df'%ndig
    if not (np.isfinite(up) and np.isfinite(dn)):
        return f%med
    if abs(up - dn) <= 0.15 * max(up, dn, 10**-ndig):
        return (f + r'\pm' + f)%(med, max(up, dn, 10**-ndig))
    return (f + '^{+' + f + '}_{-' + f + '}')%(med, up, dn)


def _wave_ticks(ax, axis='x'):
    '''Readable ticks (0.3, 0.5, 1, 2, ...) on a log wavelength axis in micron.'''
    nice = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 200, 500, 1000])
    lo, hi = ax.get_xlim() if axis == 'x' else ax.get_ylim()
    ticks = nice[(nice >= lo) & (nice <= hi)]
    if len(ticks) > 8:
        ticks = ticks[::2]
    a = ax.xaxis if axis == 'x' else ax.yaxis
    a.set_major_locator(ticker.FixedLocator(ticks))
    a.set_major_formatter(ticker.FuncFormatter(lambda x, _: '%g'%x))
    a.set_minor_formatter(ticker.NullFormatter())


def limit_residual(enu, fnu_model, nsigma_limit=1.0):
    '''
    Upper limits in the residual panel: (limit - model)/sigma, with the limit at `nsigma_limit` sigma.
    Positive when the model is below the limit, so the panel agrees with the SED panel above it.
    '''
    enu = np.asarray(enu, dtype=float)
    return (nsigma_limit * enu - np.asarray(fnu_model, dtype=float)) / enu


def plot_sed_summary(file_asdf, file_out=None, snlim=1.0, nsigma_limit=1.0, show_filters=True,
                     show_intrinsic=True, wave_range=None, figsize=(7.2, 4.6)):
    '''
    The observed SED with the posterior model and the residuals.

    Parameters
    ----------
    file_asdf : str
        ``gsf_<ID>.asdf`` written by gsf.
    file_out : str, optional
        Output image. Default: ``gsf_spec_<ID>.png`` next to the input file.
    snlim : float
        Bands with S/N at or below this are drawn as upper limits (gsf's ``SNLIM``).
    nsigma_limit : float
        Upper limits are drawn at this many sigma.
    wave_range : (float, float), optional
        Observed wavelength range in micron. Default: the observed bands with some margin.
    '''
    d = read_summary(file_asdf)
    z = d['z']
    if file_out is None:
        file_out = os.path.join(os.path.dirname(os.path.abspath(file_asdf)), 'gsf_spec_%s.png'%d['id'])

    o, m = d['obs'], d['model']
    wo = o['wave'] / 1e4
    fo, eo = o['fnu'], o['enu']
    good = np.isfinite(fo) & np.isfinite(eo) & (eo > 0)
    det = good & (fo / np.where(eo > 0, eo, np.inf) > snlim)
    lim = good & ~det

    wm = m['wave'] / 1e4
    f16, f50, f84 = m['fnu']
    order = np.argsort(m['wave_bb'])
    wbb = m['wave_bb'] / 1e4

    with matplotlib.rc_context(STYLE):
        fig, (ax, axr) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                      gridspec_kw={'height_ratios': [3.2, 1], 'hspace': 0.0})

        # x range: the observed bands, with margin.
        if wave_range is None:
            wsel = wo[good] if good.any() else wm
            xlo, xhi = wsel.min() / 1.35, wsel.max() * 1.35
        else:
            xlo, xhi = wave_range
        inx = (wm > xlo) & (wm < xhi)

        # y range (log): from the detections and the model within the x range.
        ypos = []
        if det.any():
            ypos += list(fo[det] - eo[det]) + list(fo[det] + eo[det])
        ypos += list(f50[inx][f50[inx] > 0])
        ypos = np.array([y for y in ypos if y > 0])
        ytop = np.nanmax(ypos) * 2.2
        ybot = max(np.nanmin(ypos[ypos > ytop * 1e-4]) / 2.5, ytop * 1e-3) if len(ypos) else ytop * 1e-3
        if det.any():
            ybot = min(ybot, np.nanmin(fo[det]) / 2.0)

        # Filter curves along the bottom of the panel.
        if show_filters and d['filters']:
            yf0 = ybot
            yf1 = ybot * (ytop / ybot)**0.12
            for key, (wf, rf) in d['filters'].items():
                if len(wf) == 0 or np.nanmax(rf) <= 0:
                    continue
                r = rf / np.nanmax(rf)
                ax.fill_between(wf / 1e4, yf0, yf0 * (yf1 / yf0)**r, color=COL_FILTER, lw=0, zorder=0)
                ax.plot(wf / 1e4, yf0 * (yf1 / yf0)**r, color='#BDBDBD', lw=0.4, zorder=0)

        # Model: 16-84 band, median, intrinsic.
        ax.fill_between(wm, f16, f84, color=COL_MODEL_BAND, lw=0, alpha=0.8, zorder=1)
        ax.plot(wm, f50, color=COL_MODEL, lw=1.0, zorder=2)
        if show_intrinsic and m['fnu_noattn'] is not None:
            ax.plot(wm, m['fnu_noattn'], color=COL_INTRINSIC, lw=0.8, ls=(0, (4, 2)), zorder=1.5)

        # Spectra, if any.
        for ws, fs, es in d['spec']:
            ok = np.isfinite(fs) & np.isfinite(es) & (es > 0)
            ax.fill_between(ws[ok] / 1e4, fs[ok] - es[ok], fs[ok] + es[ok], color='#BDBDBD', lw=0, zorder=2.5, step='mid')
            ax.step(ws[ok] / 1e4, fs[ok], where='mid', color='#4D4D4D', lw=0.6, zorder=2.6)

        # Model in each band.
        ax.plot(wbb[order], m['fnu_bb'][order], ls='', marker='s', ms=6.5, mfc='white', mec=COL_MODEL, mew=1.0, zorder=3)

        # Data.
        ax.errorbar(wo[det], fo[det], yerr=eo[det], ls='', marker='o', ms=4.5, color=COL_DATA, mfc=COL_DATA,
                    mec='white', mew=0.5, elinewidth=1.0, capsize=0, zorder=5)
        inlim = lim & (np.where(lim, eo * nsigma_limit, np.inf) < ytop)
        if inlim.any():
            yl = eo[inlim] * nsigma_limit
            ax.errorbar(wo[inlim], yl, yerr=yl * 0.45, uplims=True, ls='', marker='_', ms=7, mew=1.2,
                        color=COL_DATA, elinewidth=1.0, capsize=2.5, zorder=5)

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ybot, ytop)
        ax.set_ylabel(r'Flux density $f_\nu$ [$\mu$Jy]')
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '%g'%y))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())

        # AB magnitudes on the right.
        ax.tick_params(axis='y', which='both', right=False)
        sec = ax.secondary_yaxis('right', functions=(lambda f: 23.9 - 2.5 * np.log10(np.clip(f, 1e-30, None)),
                                                     lambda mag: 10**(-0.4 * (mag - 23.9))))
        sec.set_ylabel('AB magnitude')
        sec.yaxis.set_major_locator(ticker.MultipleLocator(1 if np.log10(ytop / ybot) < 2.5 else 2))
        sec.yaxis.set_minor_locator(ticker.MultipleLocator(0.5))
        sec.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: '%g'%x))
        sec.yaxis.set_minor_formatter(ticker.NullFormatter())

        # Rest-frame wavelength on top.
        ax.tick_params(axis='x', which='both', top=False)
        if np.isfinite(z):
            top = ax.secondary_xaxis('top', functions=(lambda w: w / (1 + z), lambda w: w * (1 + z)))
            top.set_xlabel(r'Rest-frame wavelength [$\mu$m]')
            lo_r, hi_r = xlo / (1 + z), xhi / (1 + z)
            nice = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 20, 50, 100])
            tk = nice[(nice >= lo_r) & (nice <= hi_r)]
            if len(tk) > 8:
                tk = tk[::2]
            top.xaxis.set_major_locator(ticker.FixedLocator(tk))
            top.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: '%g'%x))
            top.xaxis.set_minor_formatter(ticker.NullFormatter())

        # Residuals in units of sigma.
        fbb_obs = np.interp(o['wave'], m['wave_bb'][order], m['fnu_bb'][order])
        chi = (fo - fbb_obs) / np.where(eo > 0, eo, np.nan)
        axr.axhspan(-1, 1, color='#EEEEEE', lw=0, zorder=0)
        axr.axhline(0, color=COL_MODEL, lw=0.8, zorder=1)
        axr.plot(wo[det], chi[det], ls='', marker='o', ms=4.5, color=COL_DATA, mec='white', mew=0.5, zorder=3)
        cmax = np.nanmax(np.abs(chi[det])) if det.any() else 3
        if lim.any():
            chi_lim = limit_residual(eo[lim], fbb_obs[lim], nsigma_limit)
            cmax = np.nanmax(np.append(np.abs(chi_lim), cmax))
        # The range always holds every point, so no point is drawn at the edge as a marker.
        ylimr = max(3.0, np.ceil(cmax * 1.15))
        axr.set_ylim(-ylimr, ylimr)
        if lim.any():
            axr.errorbar(wo[lim], chi_lim, yerr=0.25 * ylimr, uplims=True, ls='', marker='_', ms=7, mew=1.2,
                         color=COL_DATA, elinewidth=1.0, capsize=2.5, zorder=3)
        axr.set_ylabel('(Obs. $-$ model)/$\\sigma$', fontsize=8)
        axr.yaxis.set_major_locator(ticker.MaxNLocator(3, symmetric=True, integer=True))
        axr.set_xlabel(r'Observed wavelength [$\mu$m]')
        axr.set_xscale('log')
        axr.set_xlim(xlo, xhi)
        _wave_ticks(axr)

        # Legend above the panel; parameters in the header.
        handles = [
            Line2D([], [], ls='', marker='o', ms=4.5, color=COL_DATA, mec='white', mew=0.5, label='Observed'),
            Line2D([], [], ls='', marker='s', ms=6, mfc='white', mec=COL_MODEL, mew=1.0, label='Model in each band'),
            (Patch(color=COL_MODEL_BAND, lw=0), Line2D([], [], color=COL_MODEL, lw=1.0)),
        ]
        labels = ['Observed', 'Model in each band', 'Model (median, 16–84%)']
        if inlim.any() or lim.any():
            handles.insert(1, Line2D([], [], ls='', marker=r'$\downarrow$', ms=8, color=COL_DATA))
            labels.insert(1, r'Upper limit (%g$\sigma$)'%nsigma_limit)
        if show_intrinsic and m['fnu_noattn'] is not None:
            handles.append(Line2D([], [], color=COL_INTRINSIC, lw=0.8, ls=(0, (4, 2))))
            labels.append('Model without dust')
        lx = np.log10(wm[inx])
        third = (lx.max() - lx.min()) / 3
        left_peak = np.nanmax(f50[inx][lx < lx.min() + third], initial=0)
        right_peak = np.nanmax(f50[inx][lx > lx.max() - third], initial=0)
        loc_leg = 'upper left' if left_peak <= right_peak else 'upper right'
        ax.legend(handles, labels, loc=loc_leg, ncol=len(labels) if len(labels) <= 3 else 3,
                  fontsize=8, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.4)

        _sed_header(fig, ax, d)
        fig.savefig(file_out)
        plt.close(fig)
    return file_out


def _sed_header(fig, ax, d):
    '''Two-line header: target and redshift, then the key parameters.'''
    p = d['params']
    title = 'ID %s'%d['id']
    zs = _fmt_err(p.get('ZMC', [np.nan] * 3), 3)
    if zs:
        title += r'    $z = %s$'%zs
    items = []
    ms = p.get('MSTEL')
    if ms is not None and np.all(np.asarray(ms) > 0):
        s = _fmt_err(np.log10(ms), 2)
        if s:
            items.append(r'$\log M_*/M_\odot = %s$'%s)
    s = _fmt_err(p.get('AV0', [np.nan] * 3), 2)
    if s:
        items.append(r'$A_V = %s$ mag'%s)
    s = _fmt_err(p.get('Z_MW', [np.nan] * 3), 2)
    if s:
        items.append(r'$\log Z_*/Z_\odot = %s$'%s)
    s = _fmt_err(p.get('T_MW', [np.nan] * 3), 2)
    if s:
        items.append(r'$t_\mathrm{MW} = %s$ Gyr'%s)
    chi = d['fit'].get('REDUCED-CHI2', np.nan)
    if np.isfinite(chi):
        items.append(r'$\chi^2/\nu = %.2f$'%chi)
    _header(fig, ax, title, '      '.join(items))


def _header(fig, ax, line1, line2=None):
    '''Header lines above everything drawn on top of the axes (top axis labels included).'''
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    top = max(a.get_tightbbox(r).y1 for a in fig.axes)
    y = fig.transFigure.inverted().transform((0, top))[1] + 0.015
    x0 = ax.get_position().x0
    if line2:
        t2 = fig.text(x0, y, line2, ha='left', va='bottom', fontsize=9, color='#333333')
        fig.canvas.draw()
        y = fig.transFigure.inverted().transform((0, t2.get_window_extent(r).y1))[1] + 0.012
    fig.text(x0, y, line1, ha='left', va='bottom', fontsize=10)


def plot_sfh_summary(file_asdf, file_out=None, cosmo=None, floor_dex=3.0, figsize=(7.2, 2.9)):
    '''
    The posterior star formation history: SFR and stellar mass against lookback time
    (and metallicity, when it varies between age bins).

    Parameters
    ----------
    file_asdf : str
        ``gsf_<ID>.asdf`` written by gsf.
    file_out : str, optional
        Output image. Default: ``gsf_sfh_<ID>.png`` next to the input file.
    cosmo : astropy.cosmology instance, optional
        Used for the age of the Universe and the redshift axis. Default: WMAP9, as in gsf.
    floor_dex : float
        The y axes of SFR and mass reach this many dex below their maximum.
    '''
    if cosmo is None:
        from astropy.cosmology import WMAP9 as cosmo
    d = read_summary(file_asdf)
    s = d['sfh']
    z = d['z']
    if file_out is None:
        file_out = os.path.join(os.path.dirname(os.path.abspath(file_asdf)), 'gsf_sfh_%s.png'%d['id'])

    t, tl, tu = s['time'], s['time_l'].copy(), s['time_u']
    srt = np.argsort(t)
    t, tl, tu = t[srt], tl[srt], tu[srt]
    # Bin edges on a log axis: the youngest bin starts at 0, so extend it geometrically.
    if tl[0] <= 0:
        tl[0] = tu[0] / (tu[1] / tu[0]) if len(tu) > 1 else tu[0] / 3
    edges = np.append(tl, tu[-1])

    age_uni = cosmo.age(z).value if np.isfinite(z) else np.inf
    zlog = np.any(np.ptp(np.vstack([s.get('logZ16', [0]), s.get('logZ84', [0])]), axis=0) > 0.01) \
        or np.ptp(s.get('logZ50', [0])) > 0.01
    npan = 3 if zlog else 2
    if zlog:
        figsize = (figsize[0], figsize[1])

    with matplotlib.rc_context(STYLE):
        fig, axes = plt.subplots(1, npan, figsize=figsize, gridspec_kw={'wspace': 0.32})
        xlo, xhi = edges[0], edges[-1] * 1.15

        # SFR: one step per age bin, with its 16-84% range.
        ax = axes[0]
        sfr = [s['SFR16'][srt], s['SFR50'][srt], s['SFR84'][srt]]
        ymax = np.nanmax(sfr[2]) * 2.5
        ymin = ymax / 10**(floor_dex + 0.4)
        for i in range(len(t)):
            lo, hi = max(sfr[0][i], ymin), max(sfr[2][i], ymin)
            if hi > ymin:
                ax.fill_between([edges[i], edges[i + 1]], lo, hi, color=COL_SFR_BAND, lw=0, alpha=0.85, zorder=1)
        med = np.clip(sfr[1], ymin / 100, None)
        ax.stairs(med, edges, color=COL_SFR, lw=1.3, zorder=2, baseline=None)
        ax.set_yscale('log')
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel(r'SFR [$M_\odot\,\mathrm{yr}^{-1}$]')
        _log_y_labels(ax)

        # Stellar mass already formed at each lookback time.
        ax = axes[1]
        ms = [s['Mstel16'][srt], s['Mstel50'][srt], s['Mstel84'][srt]]
        mtop = np.nanmax(ms[2]) * 2.5
        mbot = mtop / 10**(floor_dex + 0.4)
        ax.fill_between(t, np.clip(ms[0], mbot / 100, None), np.clip(ms[2], mbot / 100, None), color=COL_MODEL_BAND, lw=0, alpha=0.85, zorder=1)
        ax.plot(t, np.clip(ms[1], mbot / 100, None), color=COL_MODEL, lw=1.3, marker='o', ms=3.5, mec='white', mew=0.5, zorder=2)
        ax.set_yscale('log')
        ax.set_ylim(mbot, mtop)
        ax.set_ylabel(r'Stellar mass [$M_\odot$]')
        _log_y_labels(ax)

        if zlog:
            ax = axes[2]
            zz = [s['logZ16'][srt], s['logZ50'][srt], s['logZ84'][srt]]
            for i in range(len(t)):
                ax.fill_between([edges[i], edges[i + 1]], zz[0][i], zz[2][i], color='#C2C2C2', lw=0, zorder=1)
            ax.stairs(zz[1], edges, color='#333333', lw=1.3, zorder=2, baseline=None)
            ax.set_ylabel(r'$\log Z_*/Z_\odot$')
            ax.margins(y=0.15)

        for ax in axes:
            ax.set_xscale('log')
            ax.set_xlim(xlo, xhi)
            ax.set_xlabel('Lookback time [Gyr]')
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: '%g'%x))
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            if age_uni < xhi:
                ax.axvspan(age_uni, xhi, color='#E6E6E6', lw=0, zorder=0)
                ax.axvline(age_uni, color=COL_META, lw=0.6, ls=':', zorder=0.5)
            ax.tick_params(axis='x', which='both', top=False)
            _redshift_axis(ax, z, cosmo, xlo, xhi)

        line2 = 'Median and 16–84% range. Lookback time from the observed redshift'
        if age_uni < xhi:
            line2 += '; grey: older than the Universe (%.2f Gyr at $z = %.2f$)'%(age_uni, z)
        _header(fig, axes[0], 'ID %s    $z = %.3f$    Star formation history'%(d['id'], z), line2 + '.')
        fig.savefig(file_out)
        plt.close(fig)
    return file_out


def _log_y_labels(ax):
    '''Powers of ten as 10^n, every decade if there is room.'''
    lo, hi = ax.get_ylim()
    ndec = np.log10(hi / lo)
    step = 1 if ndec <= 5 else 2
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0,), numticks=12))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda y, _: (r'$10^{%d}$'%np.round(np.log10(y))) if (np.round(np.log10(y)) % step == 0) else ''))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def _redshift_axis(ax, z, cosmo, xlo, xhi):
    '''Top axis: the redshift at which each lookback time (from the target's redshift) falls.'''
    if not np.isfinite(z):
        return
    age0 = cosmo.age(z).value
    cand = np.array([0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20])
    cand = cand[cand > z * 1.02]
    span = np.log10(xhi / xlo)
    tk, lb = [], []
    for zc in cand:
        tt = age0 - cosmo.age(zc).value
        if not (xlo <= tt <= min(xhi, age0)):
            continue
        if tk and np.log10(tt / tk[-1]) / span < 0.09:
            continue
        tk.append(tt)
        lb.append('%g'%zc)
    top = ax.twiny()
    top.set_xscale('log')
    top.set_xlim(ax.get_xlim())
    top.xaxis.set_major_locator(ticker.FixedLocator(tk))
    top.xaxis.set_major_formatter(ticker.FixedFormatter(lb))
    top.xaxis.set_minor_locator(ticker.NullLocator())
    top.set_xlabel('Redshift', labelpad=3)
    top.tick_params(axis='x', labelsize=8)


def param_label(name, ages=None):
    '''Readable label for a gsf fit parameter, e.g. A3 -> log A (0.3 Gyr).'''
    import re
    mt = re.fullmatch(r'(A|Z|AGE|TAU)(\d+)', name)
    if mt:
        kind, i = mt.group(1), int(mt.group(2))
        age = ''
        if ages is not None and i < len(ages):
            age = r'$_{\,%g\,\mathrm{Gyr}}$'%float('%.2g'%ages[i])
        return {'A': r'$\log A$', 'Z': r'$\log Z/Z_\odot$', 'AGE': r'$\log t$', 'TAU': r'$\log\tau$'}[kind] + age
    return {
        'AV0': r'$A_V$ [mag]', 'AV': r'$A_V$ [mag]', 'zmc': r'$z$', 'ZMC': r'$z$', 'logf': r'$\ln f$',
        'xhi': r'$x_\mathrm{HI}$', 'logU': r'$\log U$', 'Aneb': r'$\log A_\mathrm{neb}$',
        'Aagn': r'$\log A_\mathrm{AGN}$', 'TDUST': r'$T_\mathrm{dust}$', 'MDUST': r'$\log M_\mathrm{dust}$',
    }.get(name, name.replace('_', r'\_'))


def plot_chain(chain, names, file_out, nburn=0, ages=None):
    '''
    Walker traces. ``chain`` has shape (nstep, nwalker, ndim), as from ``emcee``'s ``get_chain()``.
    '''
    chain = np.asarray(chain)
    nstep, nwalk, ndim = chain.shape
    with matplotlib.rc_context(STYLE):
        fig, axes = plt.subplots(ndim, 1, figsize=(7.2, 0.62 * ndim + 0.7), sharex=True,
                                 gridspec_kw={'hspace': 0.08})
        axes = np.atleast_1d(axes)
        step = np.arange(nstep)
        for i, ax in enumerate(axes):
            ax.plot(step, chain[:, :, i], color='#333333', alpha=max(0.04, min(0.3, 6 / nwalk)), lw=0.5,
                    rasterized=True)
            ax.plot(step, np.median(chain[:, :, i], axis=1), color=COL_MODEL, lw=1.0)
            if nburn > 0:
                ax.axvspan(0, nburn, color='#EEEEEE', lw=0, zorder=0)
            ax.set_xlim(0, nstep - 1)
            ax.set_ylabel(param_label(names[i], ages), rotation=0, ha='right', va='center', fontsize=8)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.tick_params(labelsize=7)
        axes[-1].set_xlabel('Step')
        title = 'Walker traces (%d walkers); blue: median across walkers'%nwalk
        if nburn > 0:
            title += '; grey: burn-in (%d steps), discarded'%nburn
        axes[0].set_title(title, loc='left', fontsize=8, color='#333333')
        fig.savefig(file_out)
        plt.close(fig)
    return file_out


def plot_corner(samples, names, file_out, truths=None, ages=None, color=COL_MODEL):
    '''
    Corner plot of the posterior: 1 and 2 sigma contours, the median and 16-84% range in each title.
    ``samples`` is a DataFrame or a dict of arrays keyed by ``names``.
    '''
    import logging
    import corner
    x = np.column_stack([np.asarray(samples[n], dtype=float) for n in names])
    ndim = x.shape[1]
    rng = []
    for j in range(ndim):
        lo, hi = np.nanmin(x[:, j]), np.nanmax(x[:, j])
        rng.append((lo - 0.5, hi + 0.5) if not hi > lo else 0.999)
    labels = [param_label(n, ages) for n in names]
    size = min(max(1.25 * ndim, 4.0), 14)
    fs = 11 if ndim <= 6 else 10
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.ERROR)  # corner warns on the root logger when a panel has too few points for contours
    try:
        with matplotlib.rc_context({**STYLE, 'xtick.minor.visible': False, 'ytick.minor.visible': False,
                                    'xtick.top': False, 'ytick.right': False,
                                    'xtick.labelsize': fs - 2, 'ytick.labelsize': fs - 2}):
            fig = plt.figure(figsize=(size, size))
            corner.corner(x, fig=fig, labels=labels, range=rng, bins=25, smooth=1.0, smooth1d=1.0,
                          levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)),
                          quantiles=(0.16, 0.5, 0.84), show_titles=True, title_fmt='.2f', titles=[''] * ndim,
                          title_kwargs={'fontsize': fs - 1}, label_kwargs={'fontsize': fs},
                          plot_datapoints=True, data_kwargs={'alpha': 0.05, 'ms': 1.5, 'color': color},
                          fill_contours=True, plot_density=False, color=color,
                          contour_kwargs={'colors': color, 'linewidths': 0.8},
                          hist_kwargs={'color': color, 'lw': 1.0},
                          truths=truths, truth_color='#888888', max_n_ticks=3, labelpad=0.08)
            for ax in fig.axes:
                ax.tick_params(direction='in', length=3)
            # Titles hold only the value (the label is already on the axis below).
            for j in range(ndim):
                ax = fig.axes[j * ndim + j]
                ax.set_title(ax.get_title().lstrip(' ='), fontsize=fs - 1)
            fig.text(0.98, 0.98, 'Contours: 1 and 2$\\sigma$. Dashed: 16, 50, 84%.' + (
                     '\nGrey lines: best fit.' if truths is not None else ''), ha='right', va='top', fontsize=fs - 1, color='#333333')
            fig.savefig(file_out)
            plt.close(fig)
    finally:
        root.setLevel(level)
    return file_out
