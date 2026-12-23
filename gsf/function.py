# from scipy import asarray as ar,exp
import numpy as np
import sys,glob,asdf
import matplotlib.pyplot as plt
try:
    from scipy.integrate import simps
except:
    from scipy.integrate import simpson as simps
import pickle as cPickle
import os
import scipy.interpolate as interpolate
from scipy.interpolate import interp1d
import logging
_logger = logging.getLogger('gsf.function')
from .paths import filter_file
from colorama import Fore, Back, Style
from datetime import datetime

from astropy import units as u
from astropy.constants import G, h, k_B
from astropy.constants import c as _c
from astropy.cosmology import WMAP9
from dust_extinction.averages import G03_SMCBar
from astropy.modeling.polynomial import Chebyshev1D
from specutils.fitting import continuum 
try:
    from specutils.spectra.spectrum import Spectrum
except ImportError: # specutils < 2.0
    from specutils.spectra.spectrum1d import Spectrum1D as Spectrum
from astropy.io import ascii


def interp_nearest(x, y, x_new, assume_sorted=False):
    '''
    Fast equivalent of
    ``scipy.interpolate.interp1d(x, y, kind='nearest', fill_value="extrapolate")(x_new)``.

    It reproduces scipy's tie-breaking and edge (extrapolation) behaviour exactly,
    without the overhead of constructing an interpolator object on every call.
    '''
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.inexact):
        y = y.astype(float)
    if not assume_sorted:
        ind = np.argsort(x, kind='mergesort')
        x = x[ind]
        y = y[ind]
    x_bds = x / 2.0
    x_bds = x_bds[1:] + x_bds[:-1]
    idx = np.searchsorted(x_bds, x_new, side='left')
    idx = np.clip(idx, 0, len(x)-1)
    return y[idx]


def resample_mean(x, y, x_new):
    '''
    Resamples a spectrum by averaging it over each new pixel, so that the flux of narrow lines is conserved.

    Taking the nearest input pixel instead either misses a line that is narrower than the new pixels, or
    gives it the full width of a new pixel.

    Parameters
    ----------
    x, y : float array
        Wavelength (increasing) and flux density per unit wavelength.
    x_new : float array
        Centres of the new pixels (increasing). The pixel edges are halfway between the centres.

    Returns
    -------
    float array
        Mean of `y`, interpolated linearly, over the part of each new pixel that `x` covers. New pixels
        outside `x` get the flux density of the nearest end.
    '''
    x, y, x_new = (np.asarray(a, dtype=float) for a in (x, y, x_new))
    if len(x_new) < 2:
        return np.interp(x_new, x, y)
    mid = (x_new[1:] + x_new[:-1]) / 2.
    edges = np.concatenate([[1.5*x_new[0] - 0.5*x_new[1]], mid, [1.5*x_new[-1] - 0.5*x_new[-2]]])
    edges = np.clip(edges, x[0], x[-1])
    # Integral of y from x[0] to each edge.
    dx = np.diff(x)
    cum = np.concatenate([[0.], np.cumsum((y[1:] + y[:-1]) / 2. * dx)])
    ii = np.clip(np.searchsorted(x, edges, side='right') - 1, 0, len(x) - 2)
    dd = edges - x[ii]
    integral = cum[ii] + y[ii] * dd + (y[ii+1] - y[ii]) / dx[ii] * dd**2 / 2.
    width = np.diff(edges)
    covered = width > 0
    out = np.interp(x_new, x, y)
    out[covered] = np.diff(integral)[covered] / width[covered]
    return out


def nanpercentile_fast(a, q, axis=None, **kwargs):
    '''
    ``np.nanpercentile``, but uses the (much faster) ``np.percentile`` when the input has no NaN.
    '''
    a = np.asarray(a)
    if a.dtype.kind == 'f' and not np.isnan(a).any():
        return np.percentile(a, q, axis=axis, **kwargs)
    return np.nanpercentile(a, q, axis=axis, **kwargs)


################
# Line library
################
LN0 = ['Mg2', 'Ne5', 'O2', 'Htheta', 'Heta', 'Ne3', 'Hdelta', 'Hgamma', 'Hbeta', 'O3L', 'O3H', 'Mgb', 'Halpha', 'S2L', 'S2H']
LW0 = [2800, 3347, 3727, 3799, 3836, 3869, 4102, 4341, 4861, 4960, 5008, 5175, 6563, 6717, 6731]
fLW = np.zeros(len(LW0), dtype='int') # flag.
c = 3.e18 # A/s


def convert_cloudy_to_flux_density(wl, fl):
    ''''''
    fl_new = np.zeros(len(fl), dtype='float')
    for ii in range(len(fl)):
        if ii == 0:
            _delwl = (wl[ii+1]-wl[ii])
        elif ii == len(fl)-1:
            _delwl = (wl[ii]-wl[ii-1])
        else:
            _delwl = (wl[ii+1] - wl[ii-1])/2.
        fl_new[ii] = fl[ii] / np.abs(_delwl)
    return wl, fl_new


def get_line_flux(wl_obs, fl_obs, z_obs, ndata=10, delta_lam=15, 
                  lines={'H1_1215.67':1215.67, 'He2_1640.41':1640.41, 'He2_4685.68':4685.68, 'H1_4861.32':4861.32, 'H1_6562.80':6562.80}, 
                  results=None, plot=False, fl_noline=None, verbose=True):
    '''
    fl_obs : float array
        flux density, in erg/s/cm2/A
    '''
    # plot = True
    if results is None:
        results = {}
    for key in lines.keys():
        wl_line_b = (1+z_obs)*lines[key] - delta_lam * (1+z_obs)
        wl_line_r = (1+z_obs)*lines[key] + delta_lam * (1+z_obs)
        wl_cont_b_b = (1+z_obs)*lines[key] - delta_lam * (1+z_obs) * 2.5
        wl_cont_b_r = (1+z_obs)*lines[key] - delta_lam * (1+z_obs) * 1.25
        wl_cont_r_b = (1+z_obs)*lines[key] + delta_lam * (1+z_obs) * 1.25
        wl_cont_r_r = (1+z_obs)*lines[key] + delta_lam * (1+z_obs) * 2.5
        con_line = (wl_obs>wl_line_b) & (wl_obs<wl_line_r)
        con_cont = ((wl_obs>wl_cont_b_b) & (wl_obs<wl_cont_b_r)) | ((wl_obs>wl_cont_r_b) & (wl_obs<wl_cont_r_r))
        if verbose:
            if len(wl_obs[con_line])<ndata:
                _logger.debug('Emission line flux of %s is measured from a small number of pixels (N=%d)'%(key, len(wl_obs[con_line])))
            if len(wl_obs[con_cont])<ndata:
                _logger.debug('Continuum flux of %s is measured from a small number of pixels (N=%d)'%(key, len(wl_obs[con_cont])))
        
        delta_lam_model = np.abs(np.nanmedian(np.diff(wl_obs[con_line])))
        _fluxdens = np.nanmean(fl_obs[con_line])
        _cont = np.nanmean(fl_obs[con_cont])
        if fl_noline is not None:
            _cont = np.nanmean(fl_noline[con_cont])
        _flux = np.nansum(fl_obs[con_line] - _cont)*delta_lam_model
        _ew0 = _flux / _cont / (1+z_obs)
        _wl_line_obs = np.nanmean(wl_obs[con_line])

        # print(key, _flux)

        if key not in results:
            results[key] = {'wl_line_obs':[_wl_line_obs], 'flux':[_flux], 'continuum':[_cont], 'ew0':[_ew0], 'delta_lam':[delta_lam]}
        else:
            results[key]['flux'].append(_flux)
            results[key]['continuum'].append(_cont)
            results[key]['ew0'].append(_ew0)
            results[key]['delta_lam'].append(delta_lam)
            results[key]['wl_line_obs'].append(_wl_line_obs)

        if plot:
            import matplotlib.pyplot as plt
            plt.close()
            plt.plot(wl_obs, fl_obs, color='r', ls='-', lw=0.5)
            plt.scatter(wl_obs[con_line], fl_obs[con_line], c='r')
            plt.scatter(wl_obs[con_cont], fl_obs[con_cont], c='b')
            plt.scatter(_wl_line_obs, _cont, c='b', marker='+')
            # plt.xlim((lines[key]*(1+z_obs)-500), (lines[key]*(1+z_obs)+500))
            plt.xlim(wl_cont_b_b-100, wl_cont_r_r+100)
            plt.yscale('log')
            plt.show()
            print(key, _fluxdens, _cont, _flux, delta_lam_model)

    return results


def get_radius_from_Qh(nH, QH, logU, c=3e10):
    '''
    nH in cm^-3, QH in ph/s, c in cm/sec; returns the radius in cm.
    '''
    radius = np.sqrt(QH/(4*np.pi*c*nH)/10**logU)
    return radius

def get_logU(nH, QH, radius=1e18, c=3e10):
    '''
    QH : float
        in ph/s
    radius : float
        in cm
    c : float
        in cm/sec
    '''
    logU = np.log10(QH / (4 * np.pi * radius**2 * c * nH))
    return logU


def get_Qh(wave_model, fnu_model, z, cosmo=None):
    ''''''
    nu = _c.to('cm/s')/wave_model.to('cm')
    ergs = nu * h.to('erg s') * (1+z)# in erg s Hz
    con_ion = (ergs >= 2.17896e-11 * u.erg) # > 13.6eV
    flam_model = fnutolam(wave_model, fnu_model, has_unit=True)
    dL = cosmo.luminosity_distance(z).value * (1 * u.Mpc).to('cm') # Luminositydistance in cm
    photons = flam_model / ergs * 4 * np.pi * dL**2 # ph/s/AA
    # plt.plot(wave_model.value, photons)
    # plt.show()
    Qh = np.nansum(photons[con_ion][:-1] * np.diff(wave_model[con_ion])) # ph/s
    # print('Ionizing photon number is:', Qh)         
    return Qh


def lamtonu(lam):
    '''
    lam : float array
        in AA
    '''
    return c/lam


def nutolam(nu):
    '''
    nu : float array
        in Hz, or 1/s
    '''
    return c/nu


def get_lognorm(t, ltau0, T0=-10):
    A = 1
    tau0 = 10**ltau0
    SFR = t * 0 + 1e-20
    conlogn = (t>0)
    SFR[conlogn] = A / np.sqrt(2*np.pi*tau0**2) * np.exp(-(np.log(t[conlogn])-T0)**2/(2*tau0**2)) / t[conlogn]
    return SFR


def get_property_table(file_out=None, dir_gsf_output='./gsf_output/', is_latex=False):
    ''''''
    # New file;
    # print('%s/gsf_%s.tex'%(dir_out,key_drop))
    # fw = open('%s/gsf_%s.tex'%(dir_out,key_drop),'w')
    if is_latex:
        raise NotImplementedError('`is_latex=True` is not supported in this version.')
    if file_out is None:
        file_out = './gsf_properties.txt'
    fw_asc = open(file_out,'w')

    # One output file per object, gsf_<ID>.asdf (files of earlier versions, e.g. gsf_params_<ID>.asdf, are skipped).
    old_prefixes = ('gsf_params_', 'gsf_chain_', 'gsf_spec_', 'gsf_sfh_')
    files_gsf = sorted(f for f in glob.glob('%s/gsf_*.asdf'%(dir_gsf_output))
                       if not os.path.basename(f).startswith(old_prefixes))

    ids_str = ''
    ntot = 0
    header = True
    for ii, file_gsf in enumerate(files_gsf):

        idobj = os.path.basename(file_gsf)[len('gsf_'):-len('.asdf')]

        if os.path.exists(file_gsf):
            # gsf;
            fd_gsf = asdf.open(file_gsf)
            fd_sed = fd_gsf['sed']
            fd_sfh = fd_gsf['sfh']
            if 'TSETS_SFR' not in fd_sfh:
                continue
            TSETs_SFR = [float(s)*1e3 for s in fd_sfh['TSETS_SFR'].split(',')] #* 1e3 # Myr

            if header:
                fw_asc.write('# id z z_err_l z_err_u Muv Muv_err_l Muv_err_u uvbeta uvbeta_err_l uvbeta_err_u uvbetaobs uvbetaobs_err_l uvbetaobs_err_u logMs logMs_err_l logMs_err_u logSFRUV logSFRUV_err_l logSFRUV_err_u logSFRUV_STEL logSFRUV_STEL_err_l logSFRUV_STEL_err_u logT logT_err_l logT_err_u logZ logZ_err_l logZ_err_u Av Av_err_l Av_err_u chi2 chi2red')
                for t in range(len(TSETs_SFR)):
                    fw_asc.write(' logSFR_%dMYR logSFR_%dMYR_err_l logSFR_%dMYR_err_u'%(TSETs_SFR[t],TSETs_SFR[t],TSETs_SFR[t]))
                fw_asc.write('\n')
                header = False

            ubbeta50 = fd_sed['UVBETA_50']
            ubbeta16 = np.abs(fd_sed['UVBETA_16']-fd_sed['UVBETA_50'])
            ubbeta84 = np.abs(fd_sed['UVBETA_50']-fd_sed['UVBETA_84'])
            sfruv50 = fd_sed['SFRUV_50'].value
            sfruv16 = fd_sed['SFRUV_16'].value
            sfruv84 = fd_sed['SFRUV_84'].value
            sfruv_nl_50 = fd_sed['SFRUV_STEL_50']#.value
            sfruv_nl_16 = fd_sed['SFRUV_STEL_16']#.value
            sfruv_nl_84 = fd_sed['SFRUV_STEL_84']#.value
            ubbetaobs50 = fd_sed['UVBETA_OBS_50']
            ubbetaobs16 = np.abs(fd_sed['UVBETA_OBS_16']-fd_sed['UVBETA_OBS_50'])
            ubbetaobs84 = np.abs(fd_sed['UVBETA_OBS_50']-fd_sed['UVBETA_OBS_84'])
            chi2 = fd_sed['CHI2']
            chi2red = fd_sed['REDUCED-CHI2']

            # c = SkyCoord(ra[iimas]*u.deg, dec[iimas]*u.deg, frame='icrs', unit='deg')
            # radec = c.to_string('hmsdms',sep=':', precision=2).split(' ')

            if is_latex:
                z_str = '$%.1f_{-%.1f}^{+%.1f}$'%(fd_pz['z50'][ii], fd_pz['z50'][ii]-fd_pz['z16'][ii], fd_pz['z84'][ii]-fd_pz['z50'][ii])

                fw.write('%s-%s & %s & %s & $%.1f\\pm%.1f$ & %s & $%.1f_{-%.1f}^{+%.1f}$ & $%.1f_{-%.1f}^{+%.1f}$ & $%.1f_{-%.1f}^{+%.1f}$ & $%.1f_{-%.1f}^{+%.1f}$\\\\\n'\
                    %(fid_new, idmas, radec[0], radec[1], muv, emuv, \
                    z_str, \
                    fd_gsf['MUV50'], fd_gsf['MUV16']-fd_gsf['MUV50'], fd_gsf['MUV50']-fd_gsf['MUV84'], \
                    ubbeta50, ubbeta16, ubbeta84,\
                    float(fd_sfh['Mstel_50']), float(fd_sfh['Mstel_50'])-float(fd_sfh['Mstel_16']), float(fd_sfh['Mstel_84'])-float(fd_sfh['Mstel_50']),
                    np.log10(sfruv50), np.log10(sfruv50)-np.log10(sfruv16), np.log10(sfruv84)-np.log10(sfruv50),\
                    #(float(fd_sfh['T_MW_50'])), (float(fd_sfh['T_MW_50']))-(float(fd_sfh['T_MW_16'])), (float(fd_sfh['T_MW_84']))-(float(fd_sfh['T_MW_50'])),
                    #float(fd_sfh['Z_MW_50']), float(fd_sfh['Z_MW_50'])-float(fd_sfh['Z_MW_16']), float(fd_sfh['Z_MW_84'])-float(fd_sfh['Z_MW_50']),
                    #float(fd_sfh['AV_50']), float(fd_sfh['AV_50'])-float(fd_sfh['AV_16']), float(fd_sfh['AV_84'])-float(fd_sfh['AV_50']),
                    ))
                # & $%.1f_{-%.1f}^{+%.1f}$ & $%.1f_{-%.1f}^{+%.1f}$ & $%.1f_{-%.1f}^{+%.1f}$

            try:
                AV50, eAV_l, eAV_u = float(fd_sfh['AV_50'].value), float(fd_sfh['AV_50'].value)-float(fd_sfh['AV_16'].value), float(fd_sfh['AV_84'].value)-float(fd_sfh['AV_50'].value)
            except:
                AV50, eAV_l, eAV_u = float(fd_sfh['AV0_50'].value), float(fd_sfh['AV0_50'].value)-float(fd_sfh['AV0_16'].value), float(fd_sfh['AV0_84'].value)-float(fd_sfh['AV0_50'].value),

            fw_asc.write('%s %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f'\
                %(idobj, \
                float(fd_sfh['ZMC_50']), float(fd_sfh['ZMC_50'])-float(fd_sfh['ZMC_16']), float(fd_sfh['ZMC_84'])-float(fd_sfh['ZMC_50']), \
                fd_sed['MUV_50'], fd_sed['MUV_16']-fd_sed['MUV_50'], fd_sed['MUV_50']-fd_sed['MUV_84'], \
                ubbeta50, ubbeta16, ubbeta84,\
                ubbetaobs50, ubbetaobs16, ubbetaobs84,\
                np.log10(float(fd_sfh['MSTEL_50'].value)), np.log10(float(fd_sfh['MSTEL_50'].value))-np.log10(float(fd_sfh['MSTEL_16'].value)), np.log10(float(fd_sfh['MSTEL_84'].value))-np.log10(float(fd_sfh['MSTEL_50'].value)),
                np.log10(sfruv50), np.log10(sfruv50)-np.log10(sfruv16), np.log10(sfruv84)-np.log10(sfruv50),\
                np.log10(sfruv_nl_50), np.log10(sfruv_nl_50)-np.log10(sfruv_nl_16), np.log10(sfruv_nl_84)-np.log10(sfruv_nl_50),\
                (float(fd_sfh['T_MW_50'].value)), (float(fd_sfh['T_MW_50'].value))-(float(fd_sfh['T_MW_16'].value)), (float(fd_sfh['T_MW_84'].value))-(float(fd_sfh['T_MW_50'].value)),
                float(fd_sfh['Z_MW_50']), float(fd_sfh['Z_MW_50'])-float(fd_sfh['Z_MW_16']), float(fd_sfh['Z_MW_84'])-float(fd_sfh['Z_MW_50']),
                AV50, eAV_l, eAV_u,
                chi2, chi2red,
                ))

            for t in range(len(TSETs_SFR)):
                fw_asc.write(' %.3f %.3f %.3f'%(np.log10(float(fd_sfh['SFR_%dMYR_50'%(TSETs_SFR[t])].value)), np.log10(float(fd_sfh['SFR_%dMYR_50'%(TSETs_SFR[t])].value))-np.log10(float(fd_sfh['SFR_%dMYR_16'%(TSETs_SFR[t])].value)), np.log10(float(fd_sfh['SFR_%dMYR_84'%(TSETs_SFR[t])].value))-np.log10(float(fd_sfh['SFR_%dMYR_50'%(TSETs_SFR[t])].value))))

            fw_asc.write('\n')
            ids_str+='%s,'%idobj
            ntot += 1

        else:
            # if idmas == 14412:
            # print(idmas, snuv, fd_pz['chi2_peak_high'][ii]-fd_pz['chi2_peak_low'][ii]<-4, fd_pz['z50'][ii], fd_pz['phigh'][ii])
            None

    _logger.info('%d sources found'%ntot)
    # print('writing in','%s/gsf_%s.tex'%(dir_out,key_drop))

    # fw.close()
    fw_asc.close()

    return ascii.read(file_out)


def get_sed_plot(file, ax=None, unit='uJy', show_bb=True, show_obs=True,
                 kwargs_plt={'color':'k', 'ls':'-', 'lw':0.5, 'label':''},
                 snlim=2, fix_ylim=False, fs_leg=12, ylim_use_broad=True,
                 show_flam=False
                 ):
    ''''''
    import matplotlib.pyplot as plt
    import asdf
    if ax == None:
        fig = plt.figure(figsize=(6,3))
        fig.subplots_adjust(top=.97, bottom=0.16,left=0.19,right=0.96,hspace=0,wspace=0)
        ax = fig.add_subplot(111)

    if fix_ylim:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax)

    # Copy, so the caller's (or the default) dict is never modified.
    kwargs_plt = dict(kwargs_plt)
    with asdf.open(file) as fd:
        ax = _plot_sed_asdf(fd, ax, unit, show_bb, show_obs, kwargs_plt, snlim, fs_leg, ylim_use_broad, show_flam)
    return ax


def _plot_sed_asdf(fd, ax, unit, show_bb, show_obs, kwargs_plt, snlim, fs_leg, ylim_use_broad, show_flam):
    '''Draws the SED stored in an open gsf asdf file; see get_sed_plot.'''
    fd_model = fd['sed']['MODEL']
    fd_obs = fd['sed']['OBS']

    if kwargs_plt.get('label') is None:
        kwargs_plt['label'] = '$z=%.2f (\\chi^2=%.2f)$'%(float(fd['sed']['REDSHIFT']),float(fd['sed']['CHI2']))

    if show_flam:
        fd_model_show = fnutolam(fd_model['wave'], fd_model['fnu_50'], m0set=23.9)
    else:
        fd_model_show = fd_model['fnu_50']

    ax.plot(fd_model['wave'], fd_model_show, **kwargs_plt)
    # ax.fill_between(fd_pz['z'], fd_pz['pz']*0, fd_pz['pz'], color='k', alpha=0.2)

    # bb;
    if show_flam:
        fd_obs_show = fnutolam(fd_obs['wave_bb'], fd_obs['fnu_bb'], m0set=23.9)
        ed_obs_show = fnutolam(fd_obs['wave_bb'], fd_obs['enu_bb'], m0set=23.9)
        fd_model_bb = fnutolam(fd_model['wave_bb'], fd_model['fnu_bb_50'], m0set=23.9)
    else:
        fd_obs_show = fd_obs['fnu_bb']
        ed_obs_show = fd_obs['enu_bb']
        fd_model_bb = fd_model['fnu_bb_50']

    if show_bb:
        ax.scatter(fd_model['wave_bb'], fd_model_bb, edgecolor=kwargs_plt.get('color', 'k'), facecolor='None', marker='d', label='', s=50, zorder=kwargs_plt.get('zorder', 2))
    if show_obs:
        con = (ed_obs_show>0) & (fd_obs_show/ed_obs_show>=snlim)
        ax.errorbar(fd_obs['wave_bb'][con], fd_obs_show[con], yerr=ed_obs_show[con], color='r', marker='None', label='', ls='None', zorder=3)
        ax.scatter(fd_obs['wave_bb'][con], fd_obs_show[con], edgecolor='none', facecolor='r', marker='o', label='', s=30, zorder=4)
        con = (ed_obs_show>0) & (fd_obs_show/ed_obs_show<snlim)
        # ymin_tmp,ymax_tmp = ax.get_ylim()
        # length = (ymax_tmp-0)*0.03 * ed_obs_show[0].unit
        # ax.errorbar(fd_obs['wave_bb'][con], ed_obs_show[con]*snlim, yerr=ed_obs_show[con] * 0 + length, uplims=ed_obs_show[con]*snlim, color='r', marker='None', capsize=3, label='', ls='None', zorder=3)
        ax.errorbar(fd_obs['wave_bb'][con], ed_obs_show[con]*snlim, yerr=ed_obs_show[con], uplims=ed_obs_show[con]*snlim, color='r', marker='None', capsize=3, label='', ls='None', zorder=3)

    # set y lim using broadband;
    if ylim_use_broad:
        con = (ed_obs_show>0) & (fd_obs_show/ed_obs_show>=snlim)
        ymax = np.nanmax(fd_obs_show[con]+ed_obs_show[con]).value
        ymin, _ = ax.get_ylim()
        ax.set_ylim(ymin, ymax)

    ax.set_ylabel('$f_\\nu$ [%s]'%unit)
    ax.set_xlabel('Wavelength [$\\mathrm{\\AA}$]')
    ax.legend(loc=2, fontsize=fs_leg)

    return ax


def get_ews_model(fd_gsf, wl_b, wl_r, wl_cont_b_b, wl_cont_b_r, wl_cont_r_b, wl_cont_r_r, 
            percs=[16,50,84], norder_cont=1, snlim=1, stellar_only=False, return_lines=False,
            return_continuum=False,
            plot=False):
    '''
    Parameters
    ----------
    wl_cont_b_b, wl_cont_b_r, wl_cont_r_b, wl_cont_r_r : float
        Rest-frame wavelengths that define the range of continuum flux.
    '''
    z = float(fd_gsf['sed']['REDSHIFT'])
    flux_key = 'fnu'
    if stellar_only:
        flux_key = 'fnu_noline'

    ews = np.zeros(3, float)
    els = np.zeros(3, float)
    unit = fd_gsf['sed']['MODEL']['%s_%d'%(flux_key, 50)].unit
    if unit == 'uJy':
        m0set = 8.9 + 2.5*np.log10(10**6) #31.4
    elif unit == 'nJy':
        m0set = 8.9 + 2.5*np.log10(10**9) #31.4
    else:
        _logger.warning('Unknown unit for flux density; using uJy.')
        m0set = 8.9 + 2.5*np.log10(10**6)
        
    for ii in range(len(percs)):
        flux_model = fd_gsf['sed']['MODEL']['%s_%d'%(flux_key, percs[ii])].value
        wave_model = fd_gsf['sed']['MODEL']['wave'].value
        mask = ((wave_model>wl_cont_b_b*(1+z)) & ((wave_model<wl_cont_b_r*(1+z)))) | ((wave_model>wl_cont_r_b*(1+z)) & ((wave_model<wl_cont_r_r*(1+z))))

        spec_unit = u.MJy
        obs_200 = Spectrum(spectral_axis=wave_model[mask]*u.AA, flux=flux_model[mask]*spec_unit)
        continuum_200 = continuum.fit_generic_continuum(obs_200, model=Chebyshev1D(norder_cont))

        obs_200 = Spectrum(spectral_axis=wave_model*u.AA, flux=flux_model*spec_unit)
        flux_model_cont = continuum_200(obs_200.spectral_axis).value #  # erg/s/cm2/pixel

        mask_emi = (wave_model>wl_b*(1+z)) & (wave_model<wl_r*(1+z))
        flux_emi = np.nansum((flux_model-flux_model_cont)[mask_emi]) # erg/s/cm2

        # fint = interpolate.interp1d(wave_model, flux_model_cont, kind='nearest', fill_value="extrapolate")
        # flux_model_cont_resamp = fint(wave_obs[con_obs]) # This us flam
        delm = np.nanmedian(np.diff(wave_model[mask_emi])) # AA per pixel
        continuum_mean = np.nanmean(flux_model_cont[mask_emi])
        ews[ii] = flux_emi / continuum_mean * delm

        # print(m0set)
        flux_lam = fnutolam(wave_model, flux_model-flux_model_cont, m0set=m0set, m0=-48.6)
        flux_model_cont_lam = fnutolam(wave_model, flux_model_cont, m0set=m0set, m0=-48.6)
        continuum_lam_mean = np.nanmean(flux_model_cont_lam[mask_emi])
        els[ii] = np.nansum((flux_lam)[mask_emi]) * delm # erg/s/cm2

    if plot:
        import matplotlib.pyplot as plt
        plt.plot(wave_model, flux_model,color='k')
        # plt.plot(wave_model, flux_model_cont,color='r')
        print(wl_cont_b_b*(1+z), wl_cont_b_r*(1+z), wl_cont_r_b*(1+z),wl_cont_r_r*(1+z))
        con = ((wave_model>wl_cont_b_b*(1+z)) & (wave_model<wl_cont_b_r*(1+z))) 
        plt.plot(wave_model[con], flux_model[con], color='orange', alpha=1, ls='--')
        con = ((wave_model>wl_cont_r_b*(1+z)) & (wave_model<wl_cont_r_r*(1+z)))
        plt.plot(wave_model[con], flux_model[con], color='orange', alpha=1, ls='--')

        plt.xlim((wl_cont_b_b-100)*(1+z), (wl_cont_r_r+100)*(1+z))
        plt.show()
        print(ews/(1+z))

    if return_lines:
        if return_continuum:
            return ews/(1+z), els, continuum_lam_mean, 'flam'
        return ews/(1+z), els
    
    return ews/(1+z)


def get_ews(fd_gsf, z, wl_cont_b_b, wl_cont_b_r, wl_cont_r_b, wl_cont_r_r, 
            percs=[16,50,84], norder_cont=1, snlim=1):
    '''
    Parameters
    ----------
    wl_cont_b_b, wl_cont_b_r, wl_cont_r_b, wl_cont_r_r : float
        Rest-frame wavelengths that define the range of continuum flux.
    '''
    wave_obs = fd_gsf['OBS']['wave_bb'].value
    flux_obs = fd_gsf['OBS']['fnu_bb'].value
    fluxerr_obs = fd_gsf['OBS']['enu_bb'].value
    filters = np.asarray(fd_gsf['FILTERS'])

    con_obs = (fluxerr_obs > 0) & (wave_obs>wl_cont_b_r *(1+z)) & (wave_obs<wl_cont_r_b *(1+z))
    if len(wave_obs[con_obs]) == 0:
        _logger.debug('No observed data found within the range')
        return np.zeros(1,float), np.zeros((1,3),float), '0', np.zeros(1,float), '0'
    cont_obs = (fluxerr_obs > 0) & (flux_obs/fluxerr_obs > snlim) & (((wave_obs>wl_cont_b_b *(1+z)) & (wave_obs<wl_cont_b_r *(1+z))) | ((wave_obs>wl_cont_r_b *(1+z)) & (wave_obs<wl_cont_r_r *(1+z))))
    
    ews = np.zeros((len(wave_obs[con_obs]),3), float)
    for ii in range(len(percs)):
        flux_model = fd_gsf['MODEL']['fnu_%d'%percs[ii]].value
        wave_model = fd_gsf['MODEL']['wave'].value
        mask = ((wave_model>wl_cont_b_b*(1+z)) & ((wave_model<wl_cont_b_r*(1+z)))) | ((wave_model>wl_cont_r_b*(1+z)) & ((wave_model<wl_cont_r_r*(1+z))))
        # flux_cont = np.nanmedian(flux_model)

        spec_unit = u.MJy
        obs_200 = Spectrum(spectral_axis=wave_model[mask]*u.AA, flux=flux_model[mask]*spec_unit)
        continuum_200 = continuum.fit_generic_continuum(obs_200, model=Chebyshev1D(norder_cont))

        obs_200 = Spectrum(spectral_axis=wave_model*u.AA, flux=flux_model*spec_unit)
        flux_model_cont = continuum_200(obs_200.spectral_axis).value

        fint = interpolate.interp1d(wave_model, flux_model_cont, kind='nearest', fill_value="extrapolate")
        flux_model_cont_resamp = fint(wave_obs[con_obs]) # This us flam

        if False:#True:#
            plt.close()
            plt.scatter(wave_model[mask], flux_model[mask], marker='x')
            plt.scatter(wave_obs[con_obs], flux_obs[con_obs], marker='d')
            plt.scatter(wave_obs[con_obs], flux_model_cont_resamp, marker='s')
            plt.plot(wave_model, flux_model)
            plt.plot(wave_model, flux_model_cont)
            plt.show()

        for jj in range(len(wave_obs[con_obs])):
            ifilt = filters[con_obs][jj]
            fwhm_filt = fd_gsf['FILTER_RESPONSE'][ifilt]['fwhm']

            if flux_obs[con_obs][jj]>0:
                # EW from the flux excess over the continuum: (f_obs - f_cont) / f_cont * W_filter.
                ews[jj,ii] = (flux_obs[con_obs][jj] - flux_model_cont_resamp[jj]) * fwhm_filt / flux_model_cont_resamp[jj]
            elif flux_obs[con_obs][jj]==0 and fluxerr_obs[con_obs][jj]>0:
                # e.g., when bb is specified as SKIPFILT;
                ews[jj,ii] = fluxerr_obs[con_obs][jj] * fwhm_filt / flux_model_cont_resamp[jj]
            else:
                ews[jj,ii] = -99

    if len(wave_obs[cont_obs])==0:
        return wave_obs[con_obs], ews/(1+z), filters[con_obs], [0], [0]
    else:
        return wave_obs[con_obs], ews/(1+z), filters[con_obs], wave_obs[cont_obs], filters[cont_obs]


def get_imf_str(nimf, bpass=False):
    '''
    from https://dfm.io/python-fsps/current/stellarpop_api/:
    0: Salpeter (1955)
    1: Chabrier (2003)
    2: Kroupa (2001)
    3: van Dokkum (2008)
    4: Dave (2008)
    5: tabulated piece-wise power law IMF, specified in imf.dat file located in the data directory
    '''
    if nimf == 0:
        imf = 'Salpeter'
    elif nimf == 1:
        imf = 'Chabrier'
    elif nimf == 2:
        imf = 'Kroupa'
    elif nimf == 3:
        imf = 'van Dokkum'
    elif nimf == 4:
        imf = 'Dave'
    elif nimf == 5:
        imf = 'tabulated piece-wise power law IMF'
    else:
        _logger.warning('IMF %s is not found in the fsps library.'%nimf)
        imf = ''
    return imf


def print_err(msg, exit=False, details=None):
    '''
    Report an error through the gsf logger; exit the program if `exit` is True.

    Parameters
    ----------
    msg : str
        Error message.
    exit : bool
        If True, exits with status 1 after logging the message.
    details : tuple, optional
        ``sys.exc_info()`` of an exception, logged with its traceback.
    '''
    if details is not None:
        _logger.error(msg, exc_info=details)
    else:
        _logger.error(msg)
    if exit:
        sys.exit(1)


def str2bool(v):
    '''
    '''
    import argparse
    if isinstance(v, bool):
       return v
    if type(v) != str:
        v = '%s'%v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def get_uvbeta(lm, flam, zbes, lam_blue=1650, lam_red=2300, 
               elam=[],
               return_results=False, get_error=False,
               degree=1):
    '''
    Purpose
    -------
    get UV beta_lambda slope.

    Parameters
    ----------
    lm : float array
        observed-frame wavelength, in lambda
    flam : float array
        in flambda 
    '''
    con_uv = (lm/(1.+zbes)>lam_blue) & (lm/(1.+zbes)<lam_red)
    try:
        if len(elam) == len(flam):

            if get_error:
                import random
                nmc = 1000
                betas = np.zeros(nmc, float)
                flam_err = np.zeros((len((flam)), nmc), float)
                for ii in range(len((flam))):
                    if not con_uv[ii]:
                        continue
                    for n in range(nmc):
                        flam_err[:,n][ii] = random.gauss(flam[ii], elam[ii])
                    # print('SN = ',flam[ii]/elam[ii], lm[ii]/(1.+zbes))

                for n in range(nmc):
                    fit_results = np.polyfit(np.log10(lm/(1.+zbes))[con_uv], np.log10(flam_err[:,n])[con_uv], degree, w=1/np.square(elam[con_uv]))
                    betas[n] = fit_results[0]
                    # print(fit_results)
                return betas

            else:
                fit_results = np.polyfit(np.log10(lm/(1.+zbes))[con_uv], np.log10(flam)[con_uv], degree, w=1/np.square(elam[con_uv]))
                beta = fit_results[0]
        else:
            fit_results = np.polyfit(np.log10(lm/(1.+zbes))[con_uv], np.log10(flam)[con_uv], degree) #, w=flam[con_uv])
            beta = fit_results[0]

        if np.isnan(beta):
            beta = -99
    except:
        _logger.debug('get_uvbeta failed')
        beta = -99

    if return_results:
        return fit_results
    return beta


def func_tmp(xint,eobs,fmodel):
    '''
    '''
    int_tmp = np.exp(-0.5 * ((xint-fmodel)/eobs)**2)
    return int_tmp


def get_chi2(fy, ey, wht3, ysump, ndim_eff, SNlim=1.0, f_chind=True, f_exclude=False, xbb=None, x_ex=None):
    '''
    '''
    from scipy import special
    if f_chind:
        conw = (wht3>0) & (ey>0) & (fy/ey>SNlim)
    else:
        conw = (wht3>0) & (ey>0)

    resid = fy-ysump
    chi2 = sum((np.square(resid) * np.sqrt(wht3))[conw])

    chi_nd = 0.0
    if f_chind:
        f_ex = np.zeros(len(fy), 'int')
        for ii in range(len(fy)):
            if f_exclude:
                if xbb[ii] in x_ex:
                    f_ex[ii] = 1

        con_up = (ey>0) & (fy/ey<=SNlim) & (f_ex == 0)
        # As gsf.posterior_flexible.upper_limit_lnlike;
        chi_nd = np.sum(special.log_ndtr(SNlim - ysump[con_up] / ey[con_up]))

    # Number of degree;
    con_nod = (wht3>0) & (ey>0) #& (fy/ey>SNlim)
    nod = int(len(wht3[con_nod])-ndim_eff)
    if nod>0:
        fin_chi2 = (chi2 - 2 * chi_nd) / nod
    else:
        fin_chi2 = -99

    return chi2,fin_chi2


def get_ind(wave,flux):
    '''
    Gets Lick index for input

    Returns
    -------
    equivalent width
    '''    
    lml     = [4268, 5143, 5233, 5305, 5862, 4828, 4628, 4985, 5669, 5742, 4895, 4895, 5818, 6068]
    lmcl    = [4283, 5161, 5246, 5312, 5879, 4848, 4648, 5005, 5689, 5762, 5069, 5154, 5938, 6191]
    lmcr    = [4318, 5193, 5286, 5352, 5911, 4877, 4668, 5925, 5709, 5782, 5134, 5197, 5996, 6274]
    lmr     = [4336, 5206, 5318, 5363, 5950, 4892, 4688, 5945, 5729, 5802, 5366, 5366, 6105, 6417]

    W = np.zeros(len(lml), dtype='float')
    for ii in range(len(lml)):
        con_cen = (wave>lmcl[ii]) & (wave<lmcr[ii])
        con_sid = ((wave<lmcl[ii]) & (wave>lml[ii])) | ((wave<lmr[ii]) & (wave>lmcr[ii]))

        Ic = np.mean(flux[con_cen])
        Is = np.mean(flux[con_sid])

        delam = lmcr[ii] - lmcl[ii]

        if ii < 10:
            W[ii] = (1. - Ic/Is) * delam
        elif 1. - Ic/Is > 0:
            W[ii] = -2.5 * np.log10(1. - Ic/Is)
        else:
            W[ii] = -99

    return W


_PROGRESS_STATE = {}

def printProgressBar (iteration, total, prefix='', suffix='', decimals=1, length=100, fill='█', printEnd="\r", emojis=['']):
    '''
    Call in a loop to create terminal progress bar.

    The bar is redrawn in place only when the shown percentage changes. When the output is not
    a terminal (e.g. redirected to a file), nothing is printed until the loop completes.

    Parameters
    ----------
    iteration : int 
        current iteration
    total : int 
        total iterations
    prefix : str
        prefix string
    suffix : str
        suffix string
    decimals : int
        positive number of decimals in percent complete
    length : int
        character length of bar
    fill : str
        bar fill character
    printEnd : str 
        end character
    '''
    if total <= 0:
        return
    key = (prefix, total)
    percent = 100 * (iteration / float(total))
    shown = round(percent, decimals)
    done = iteration >= total

    if not sys.stdout.isatty():
        if done:
            print(f'{prefix} done ({total}/{total})'.strip())
            _PROGRESS_STATE.pop(key, None)
        return

    if _PROGRESS_STATE.get(key) == shown and not done:
        return
    _PROGRESS_STATE[key] = shown

    if fill is None:
        fill = '█'
    length = min(length, 40)
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print(f'\r{prefix} |{bar}| {shown:.{decimals}f}% {suffix} ({iteration}/{total})'.replace('  ', ' '), end=printEnd, flush=True)
    # Print New Line on Complete
    if done:
        print()
        _PROGRESS_STATE.pop(key, None)


def get_input():
    '''
    Gets a default dictionary for input params.

    '''
    inputs = {'ID':'10000', 'PA':'00', 'ZMC':0.01, 'CZ0':1.0, 'CZ1':1.0, 'BPASS':0,
    'DIR_OUT':'./output/', 'DIR_TEMP':'./templates/', 'DIR_FILT':'./filter/',
    'NIMF':0, 'NMC':100, 'NWALK':50, 'NMCZ':30, 'NWALKZ':20,
    'ZEVOL':0, 'ZVIS':0, 'FNELD':'differential_evolution', 'MC_SAMP':'EMCEE'}

    return inputs


def read_input(parfile):
    '''
    Gets info from param file.

    Returns
    -------
    inputs : dict
        Input dictionary.

    '''
    input0 = []
    input1 = []
    file = open(parfile,'r')
    while 1:
        line = file.readline()
        if not line:
            break
        else:
            cols = str.split(line)
            if len(cols)>1 and cols[0][0] != '#':
                input0.append(cols[0])
                input1.append(cols[1])
    file.close()
    inputs = {}
    for i in range(len(input0)):
        inputs[input0[i]]=input1[i]

    return inputs


def write_input(inputs, file_out='gsf.input'):
    '''
    Gets an ascii format param file.    

    Returns
    -------
    file_out
    '''
    import gsf
    fw = open(file_out, 'w')
    fw.write('# gsf ver %s\n'%(gsf.__version__))
    for key in inputs.keys():
        fw.write('%s %s\n'%(key,inputs[key]))
    return True


def loadcpkl(cpklfile):
    """
    Load cpkl files.
    """
    import pickle
    # msg = 'cpkl will be deprecated from gsf. Rerun your fit with the latest version, so your sampler will be saved in asdf.'
    # print_err(msg)

    if not os.path.isfile(cpklfile): raise ValueError(' ERR: cannot find the input file')
    f = open(cpklfile, 'rb') #, encoding='ISO-8859-1')

    if sys.version_info.major == 2:
        data = pickle.load(f)
    elif sys.version_info.major == 3:
        data = pickle.load(f, encoding='latin-1')

    f.close()
    return data


# lmfit methods that search the whole parameter range (see get_leastsq).
_GLOBAL_MINIMIZERS = ('differential_evolution', 'basinhopping', 'ampgo', 'shgo', 'dual_annealing', 'brute')


def get_leastsq(MB, ZZtmp, fneld, age, fit_params, residual, fy, ey, wht, ID0, 
    chidef=None, Zbest=0, f_keep=False, f_only_spec=False):
    '''
    Get initial parameters at various Z
    '''
    from lmfit import Model, Parameters, minimize, fit_report, Minimizer

    if len(fy)<2:
        _logger.warning('Not enough data for the quick fit.')
        return False

    file = 'Z_' + ID0 + '.cat'
    fwz = open(file, 'w')
    fwz.write('# ID Zini chi/nu AA Av Zbest\n')

    if fneld == 1:
        fit_name = 'nelder'
    elif fneld == 0:
        fit_name = 'powell'
    elif fneld == 2:
        fit_name = 'leastsq'
    else:
        fit_name = fneld

    fwz.write('# minimizer: %s\n' % fit_name)

    if MB.has_ZFIX:
        ZZtmp = [MB.ZFIX]

    # A global minimizer searches the whole parameter range, metallicity included when it is free,
    # without using the starting values; one run is enough. INIT_ZLOOP 1 restores one run per
    # metallicity of the grid (the default for local minimizers, which cannot move between grid values).
    single = False
    zfree = any(fit_params[k].vary for k in fit_params if k[:1] == 'Z' and k[1:].isdigit())
    if str(fit_name).lower() in _GLOBAL_MINIMIZERS and zfree and len(ZZtmp) > 1 and not getattr(MB, 'init_zloop', False):
        ZZtmp = [ZZtmp[0]]
        single = True

    import time as _time
    nZ = len(ZZtmp)
    if nZ > 1:
        _logger.info('Initial fit at %d metallicities (%s)...'%(nZ, fit_name))
    elif single:
        _logger.info('Initial fit (%s, metallicity free)...'%(fit_name))
    for zz in range(len(ZZtmp)):
        ZZ = ZZtmp[zz]
        _t0 = _time.perf_counter()
        for aa in range(MB.npeak):
            if MB.ZEVOL == 1 or aa == 0:
                fit_params['Z'+str(aa)].value = ZZ

        f_fir = False
        out_tmp = minimize(residual, fit_params, args=(fy, ey, wht, f_fir), 
            method=fit_name, kws={'f_only_spec':f_only_spec})
            
        csq = out_tmp.chisqr
        rcsq = out_tmp.redchi
        fitc = [csq, rcsq] # Chi2, Reduced-chi2

        fwz.write('%s %.2f %.5f'%(ID0, ZZ, fitc[1]))
        if nZ > 1:
            _logger.info('  log Z/Zsun = %5.2f (%d/%d): chi2/nu = %.2f (%.1f s)'%(ZZ, zz + 1, nZ, fitc[1], _time.perf_counter() - _t0))

        AA_tmp = np.zeros(MB.npeak, dtype='float')
        ZZ_tmp = np.zeros(MB.npeak, dtype='float')
        for aa in range(MB.npeak):
            AA_tmp[aa] = out_tmp.params['A'+str(aa)].value
            fwz.write(' %.5f'%(AA_tmp[aa]))

        Av_tmp = out_tmp.params['AV0'].value
        fwz.write(' %.5f'%(Av_tmp))
        for aa in range(MB.npeak):
            if MB.ZEVOL == 1 or aa == 0:
                ZZ_tmp[aa] = out_tmp.params['Z'+str(aa)].value
                fwz.write(' %.5f'%(ZZ_tmp[aa]))

        fwz.write('\n')
        if single:
            # Metallicity was a free parameter: report the grid value the model used.
            zall = np.asarray(MB.Zall, dtype=float)
            ZZ = float(zall[np.argmin(np.abs(zall - out_tmp.params['Z0'].value))])
        if chidef==None:
            chidef = fitc[1]
            out = out_tmp
            Zbest = ZZ
        elif fitc[1]<chidef:
            chidef = fitc[1]
            out = out_tmp
            Zbest = ZZ

    fwz.close()

    if not f_keep:
        os.system('rm %s'%file)
    
    return out,chidef,Zbest


def check_rejuv(age,SF,MS,SFMS_50,lm_old=10.0,delMS=0.2):
    '''
    A Function to check rejuvenation.

    Parameters
    ----------
    delMS : float
        Scatter around the Main Sequence. 0.2 dex, in default.
    '''
    age_set = 1.0
    con_old = (age>=age_set)
    con_mid = (age<age_set) & (age>np.min(age))

    f_quen  = 0
    f_rejuv = 0.
    t_quench= 10.0
    t_rejuv = np.min(age)
    if np.max(MS[con_old])>lm_old:

        # Set the most recent quenching;
        #for ii in range(len(age)-1,-1,-1): # 4 to 0.01
        for ii in range(len(age)): # 0.01 to 4
            #if (age[ii]<age_set) and (age[ii]>np.min(age)) and SF[ii,2]<SFMS_50[ii]-delMS:
            if (age[ii]<age_set) and (age[ii]>np.min(age)) and SF[ii,2]<SFMS_50[ii]-delMS and f_rejuv == 0:
                if ii>0 and f_quen==0:
                    t_rejuv = age[ii-1]
                f_quen  = 1
            if f_quen==1 and SF[ii,2]>SFMS_50[ii]-delMS:
                    t_quench = age[ii-1] # Time the most recent quenching has set.
                    f_rejuv  = 1
                    break

    #print(f_rejuv,t_quench,t_rejuv)
    return f_rejuv,t_quench,t_rejuv


def get_SFMS(red,age,mass,IMF=1,get_param=False, ylim=-99):
    '''
    Gets SFMS at age ago from z=red.

    Parameters
    ----------
    red : float
        Observed redshift
    age : array
        lookback time, in Gyr.
    mass : array
        stellar mass (array) at each age, in Msun (not logM). 

    Returns
    -------
    SFR, in logMsun/yr.

    Notes
    -----
    From Speagle+14 Eq28.
    Chabrier IMF, in default
    '''
    cosmo = WMAP9

    CIMF = 0
    if IMF == 0:#
        CIMF = 0.23
        _logger.debug('SFMS is shifted to the Salpeter IMF.')
    elif IMF == 2:
        CIMF = 0.04
        _logger.debug('SFMS is shifted to the Kroupa IMF.')

    x = np.log10(mass) - CIMF #np.arange(6,13,0.1)
    tz = cosmo.age(z=red).value - age # in Gyr
    alp = (0.84 - 0.026*tz)
    beta = - (6.51 - 0.11*tz)
    y1 = alp * x + beta # in log Msun/yr
    con = (y1<=ylim)
    y1[con] = -10
    if get_param:
        return y1, [alp,beta]
    return y1


def fit_spec(lm, fobs, eobs, ftmp):
    '''
    Fitting. (Not sure)
    '''
    s = np.sum(fobs*ftmp/eobs**2)/np.sum(ftmp**2/eobs**2)
    chi2 = np.sum(((fobs-s*ftmp)/eobs)**2)
    return chi2, s


def fit_specphot(lm, fobs, eobs, ftmp, fbb, ebb, ltmp_bb, ftmp_bb):
    I1   = np.sum(fobs*ftmp/eobs**2) + np.sum(fbb*ftmp_bb/ebb**2)
    I2   = np.sum(ftmp**2/eobs**2)   + np.sum(ftmp_bb**2/ebb**2)
    s    = I1/I2
    chi2 = np.sum(((fobs-s*ftmp)/eobs)**2) + np.sum(((fbb-s*ftmp_bb)/ebb)**2)
    return chi2, s


def SFH_del(t0, tau, A, tt=None, minsfr = 1e-10):
    '''
    SFH
    '''
    try:
        if tt is None:
            tt = np.arange(0.,10,0.1)
    except:
        pass
    sfr = np.zeros(len(tt), dtype='float')+minsfr
    sfr[:] = A * (tt[:]-t0) * np.exp(-(tt[:]-t0)/tau)
    con = (tt[:]-t0<0)
    sfr[:][con] = minsfr
    return sfr


def SFH_dec(t0, tau, A, tt=None, minsfr = 1e-10):
    '''
    '''
    try:
        if tt is None:
            tt = np.arange(0.,10,0.1)
    except:
        pass
    sfr = np.zeros(len(tt), dtype='float')+minsfr
    sfr[:] = A * (np.exp(-(tt[:]-t0)/tau))
    con = (tt[:]-t0<0)
    sfr[:][con] = minsfr
    return sfr


def SFH_cons(t0, tau, A, tt=None, minsfr = 1e-10):
    '''
    '''
    try:
        if tt is None:
            tt = np.arange(0.,10,0.1)
    except:
        pass
    sfr = np.zeros(len(tt), dtype='float')+minsfr
    sfr[:] = A #* (np.exp(-(tt[:]-t0)/tau))
    con = (tt[:]<t0) | (tt[:]>tau)
    sfr[:][con] = minsfr
    return sfr


def get_Fint(lmtmp, ftmp, lmin=1400, lmax=1500):
    '''
    Parameters
    ----------
    lmtmp : 
        Rest frame wave (AA)
    ftmp :
        Fnu ()

    Returns
    -------
    integrated flux.
    '''
    
    con = (lmtmp>lmin) & (lmtmp<lmax) & (ftmp>0)
    if len(lmtmp[con])>0:
        lamS,spec = lmtmp[con], ftmp[con] # Two columns with wavelength and flux density
        # Equivalent to the following;
        I1 = simps(spec*lamS*1.,lamS)
        I2 = simps(lamS*1.,lamS)
        fnu = I1
    return fnu


def get_Fuv(lmtmp, ftmp, lmin=1400, lmax=1500):
    '''Get RF UV (or any wavelength) flux density.

    Parameters
    ----------
    lmtmp : float array
        Rest-frame wavelength, in AA.
    ftmp : float array
        Fnu
    
    Returns
    -------
    Flux density estimated over lmin:lmax. Not integrated sum.
    '''
    con = (lmtmp>lmin) & (lmtmp<lmax) & (ftmp>0)
    if len(lmtmp[con])>0:
        lamS,spec = lmtmp[con], ftmp[con] # Two columns with wavelength and flux density
        I1 = simps(spec*lamS*1.,lamS)
        I2 = simps(lamS*1.,lamS)
        fnu = I1/I2
    else:
        fnu = None
    return fnu


def data_int(lmobs, lmtmp, ftmp):
    '''

    Parameters
    ----------
    lmobs : 
        Observed wavelength.
    lmtmp, ftmp: 
        Those to be interpolated.
    '''
    ftmp_int  = np.interp(lmobs,lmtmp,ftmp) # Interpolate model flux to observed wavelength axis.
    return ftmp_int


def fnutonu(fnu, m0set=25.0, m0input=-48.6, has_unit=False):
    '''
    Converts from Fnu (cgs) to Fnu (m0=m0set)
    
    Parameters
    ----------
    fnu : float array
        flux in cgs, with magnitude zero point of m0input.
    m0set : float
        Target mag zero point.
    m0input : float
        Original value for magzp. If erg/s/cm2/Hz, -48.6.
    '''
    Ctmp = 10**((m0set-m0input)/2.5)
    fnu_new = fnu * Ctmp
    return fnu_new


def flamtonu(lam, flam, m0set=25.0, m0=-48.6, has_unit=False):
    '''
    Converts from Flam to Fnu, with mag zeropoint of m0set.
    
    '''
    if has_unit:
        flux_nu = flam.to(u.erg/u.s/u.cm**2/u.Hz, u.spectral_density(lam))
        return flux_nu
    Ctmp = lam**2/c * 10**((m0set-m0)/2.5) #/ delx_org
    fnu = flam * Ctmp
    return fnu


def fnutolam(lam, fnu, m0set=25.0, m0=-48.6, has_unit=False):
    '''
    Converts from Fnu to Flam, from mag zeropoint of m0set (to -48.6).

    Parameters
    ----------
    m0set : float
        current magzp.
    m0 : float
        target magzp. The default, -48.6, is for flam (erg/s/cm2/lambda).
    '''
    if has_unit:
        flux_lam = fnu.to(u.erg/u.s/u.cm**2/u.AA, u.spectral_density(lam))
        return flux_lam

    Ctmp = lam**2/c * 10**((m0set-m0)/2.5)
    flam = fnu / Ctmp
    return flam


def delta(x,A):
    '''
    '''
    yy = np.zeros(len(x),float)
    iix = np.argmin(np.abs(x))
    if len(x)%2 == 0:
        _logger.warning('Input array has an even number of elements.')
        yy[iix] = A/2.
        yy[iix+1] = A/2.
    else:
        yy[iix] = A
    return yy


def gauss(x,A,sig):
    return A * np.exp(-0.5*x**2/sig**2)


def moffat(xx, A, x0, gamma, alp):
    yy = A * (1. + (xx-x0)**2/gamma**2)**(-alp)
    return yy


def get_fit(x, y, xer, yer, nsfh:str = 'Del.'):
    '''
    '''
    from lmfit import Model, Parameters, minimize, fit_report, Minimizer

    fit_params = Parameters()
    #fit_params.add('t0', value=1., min=0, max=np.max(tt))
    fit_params.add('t0', value=.5, min=0, max=14)
    fit_params.add('tau', value=.1, min=0, max=100)
    fit_params.add('A', value=1, min=0, max=5000)

    def residual_tmp(pars):
        vals = pars.valuesdict()
        t0_tmp, tau_tmp, A_tmp = vals['t0'],vals['tau'],vals['A']

        if nsfh == 'Del.':
            model = SFH_del(t0_tmp, tau_tmp, A_tmp, tt=x)
        elif nsfh == 'Decl.':
            model = SFH_dec(t0_tmp, tau_tmp, A_tmp, tt=x)
        elif nsfh == 'Cons.':
            model = SFH_cons(t0_tmp, tau_tmp, A_tmp, tt=x)

        con = (model>0)
        resid = (np.log10(model[con]) - y[con]) / yer[con]
        return resid

    out = minimize(residual_tmp, fit_params, method='powell')
    _logger.debug(fit_report(out))

    t0 = out.params['t0'].value
    tau = out.params['tau'].value
    A = out.params['A'].value
    param = [t0, tau, A]

    keys = fit_report(out).split('\n')
    for key in keys:
        if key[4:7] == 'chi':
            skey = key.split(' ')
            csq  = float(skey[14])
        if key[4:7] == 'red':
            skey = key.split(' ')
            rcsq = float(skey[7])

    return param, rcsq


def savecpkl(data, cpklfile, verbose=True):
    """
    Save data into cpklfile.
    """
    _logger.debug('Saved %s'%cpklfile)
    f = open(cpklfile,'wb')
    cPickle.dump(data, f, 2)
    f.close()


def apply_dust(yy, xx, nr, Av, dust_model=0):
	'''
	xx : float array
		RF Wavelength
	'''
	if dust_model == 0:
		yyd, xxd, nrd = dust_calz(xx, yy, Av, nr)
	elif dust_model == 1:
		yyd, xxd, nrd = dust_mw(xx, yy, Av, nr)
	elif dust_model == 2: # LMC
		yyd, xxd, nrd = dust_gen(xx, yy, Av, nr, Rv=4.05, gamma=-0.06, Eb=2.8)
	elif dust_model == 3: # SMC
		yyd, xxd, nrd = dust_smc(xx, yy, Av, nr, Rv=2.74, x0=4.6, gamma=1.00, f_Alam=False)
	elif dust_model == 4: # Kriek&Conroy with gamma=-0.2
		yyd, xxd, nrd = dust_kc(xx, yy, Av, nr, Rv=4.05, gamma=-0.2)
	else:
		yyd, xxd, nrd = dust_calz(xx, yy, Av, nr)
	return yyd, xxd, nrd


def dust_smc(lm, fl, Av, nr, Rv=2.74, x0=4.6, gamma=1.0, f_Alam=False):
    '''
    Dust law for SMC (Gordon+03).

    Parameters
    ----------
    lm : float array
        wavelength in AA, at RF.
    fl : float array
        fnu
    Av : float
        in mag
    nr : int array
        index, to be used for sorting.
    Rv : 
        from Calzetti+00
    gamma :
        gamma.
    '''
    # # Validation;
    # if any(np.diff(lm)<0):
    #     print('Something is wrong in lm: dust_smc of function.py')

    lmm = lm/10000. # into micron
    nrd = nr #np.concatenate([nr1,nr2,nr3])
    lmmc = lmm #np.concatenate([lmm1,lmm2,lmm3])
    flc = fl #np.concatenate([fl1,fl2,fl3])

    # Using average for SMC;
    c1,c2,c3,c4 = -4.959, 2.264, 0.389, 0.461
    # SMC Wing Sample;
    # c1,c2,c3,c4 = -0.856, 1.038, 3.215, 0.107
    # x0,gamma = 4.703,1.212

    x = 1./lmmc

    # Manual 
    Dx = x**2 / ((x**2-x0**2)**2 + x**2*gamma**2)
    Fx = 0.5392 * (x - 5.9)**2 + 0.05644 * (x-5.9)**3
    con_fx = (x<5.9)
    Fx[con_fx] = 0
    EBlam_to_EB = c1 + c2*x + c3*Dx + c4*Fx
    Alam_to_Av = 1 + EBlam_to_EB / Rv

    # By following Gordon's script here, https://github.com/karllark/dust_extinction,
    # Generate region redder than 2760A by interpolation
    lam_red = 2760. # AA
    ref_wavs = np.array([0.276, 0.296, 0.37, 0.44, 0.55,
                         0.65, 0.81, 1.25, 1.65, 2.198, 3.1])*10**4
    ref_ext = np.array([2.220, 2.000, 1.672, 1.374, 1.00,
                        0.801, 0.567, 0.25, 0.169, 0.11, 0.])

    if np.max(lm) > lam_red:
        Alam_to_Av[lm > lam_red] = np.interp(lm[lm > lam_red], ref_wavs, ref_ext, right=0.)

    # Dust attenuation package;
    # ext_model = G03_SMCBar()
    # Alam_to_Av = ext_model(x/u.micron)

    Alam = Av * Alam_to_Av
    fl_cor = flc[:] * 10**(-0.4*Alam[:])

    if False:#True:#
        import matplotlib.pyplot as plt
        # define the extinction model
        ext_model = G03_SMCBar()
        # generate the curves and plot them

        plt.close()
        x = np.arange(ext_model.x_range[0], ext_model.x_range[1],0.1)/u.micron
        plt.plot(x,ext_model(x),label='G03 SMCBar')

        print(c1,c2,c3,c4, x0, gamma)
        lm = np.arange(0.1, 2.0, 0.01)
        x = 1/lm
        Dx = x**2 / ((x**2-x0**2)**2 + (x**2)*(gamma**2))
        Fx = 0.5392 * (x - 5.9)**2 + 0.05644 * (x-5.9)**3
        con_fx = (x<5.9)
        Fx[con_fx] = 0
        EBlam_to_EB = c1 + c2*x + c3*Dx + c4*Fx
        Av = 2.5
        Alam = Av / Rv * EBlam_to_EB
        Alam_to_Av = 1 + EBlam_to_EB / Rv
        plt.scatter(x, Alam_to_Av, color='k', marker='+')
        plt.xlim(0.1, 9.0)
        plt.show()
        # Why mismatch with Gordon?
        hoge

    if f_Alam:
        return fl_cor, lmmc*10000., nrd, Alam
    else:
        return fl_cor, lmmc*10000., nrd


def dust_gen(lm, fl, Av, nr, Rv=4.05, gamma=-0.05, Eb=3.0, lmlimu=3.115, lmv=5000/10000, f_Alam=False):
    '''
    For general purpose (Noll+09).
    This function is much better than previous, but is hard to impliment for the current version.
    A difference from dust_gen is Eb is defined as a function of gamma.

    Parameters
    ----------
    lm : float array
        wavelength, at RF.
    fl : float array
        fnu
    Av : float
        in mag
    nr : int array
        index, to be used for sorting.
    Rv : 
        from Calzetti+00
    gamma :
        gamma.
    Eb:
        Eb
    '''
    # # Validation;
    # if any(np.diff(lm)<0):
    #     print('Something is wrong in lm: dust_gen of function.py')

    Kl = np.zeros(len(lm), dtype='float')

    lmm  = lm/10000. # in micron
    con1 = (lmm<=0.63)
    con2 = (lmm>0.63)  & (lmm<=lmlimu)
    con3 = (lmm>lmlimu)

    Kl1 = (2.659 * (-2.156 + 1.509/lmm[con1] - 0.198/lmm[con1]**2 + 0.011/lmm[con1]**3) + Rv)
    Kl2 = (2.659 * (-1.857 + 1.040/lmm[con2]) + Rv)
    Kl3 = (2.659 * (-1.857 + 1.040/lmlimu + lmm[con3] * 0) + Rv)

    #nr0 = nr[con0]
    nr1 = nr[con1]
    nr2 = nr[con2]
    nr3 = nr[con3]

    #lmm0 = lmm[con0]
    lmm1 = lmm[con1]
    lmm2 = lmm[con2]
    lmm3 = lmm[con3]

    #fl0 = fl[con0]
    fl1 = fl[con1]
    fl2 = fl[con2]
    fl3 = fl[con3]

    Kl   = np.concatenate([Kl1,Kl2,Kl3])
    nrd  = np.concatenate([nr1,nr2,nr3])
    lmmc = np.concatenate([lmm1,lmm2,lmm3])
    flc  = np.concatenate([fl1,fl2,fl3])

    # Bump;
    lm0   = 2175 / 10000 # micron m by Noll et al. (2009)
    dellm = 350 / 10000 # micron m by Noll et al. (2009)
    D = Eb * (lmmc * dellm)**2 / ((lmmc**2-lm0**2)**2+(lmmc * dellm)**2)
    #
    Alam   = Av / Rv * (Kl + D) * (lmmc / lmv)**gamma
    fl_cor = flc[:] * 10**(-0.4*Alam[:])

    if f_Alam:
        return fl_cor, lmmc*10000., nrd, Alam
    else:
        return fl_cor, lmmc*10000., nrd


def dust_kc(lm, fl, Av, nr, Rv=4.05, gamma=0, lmlimu=3.115, lmv=5000/10000, f_Alam=False):
    '''
    Dust model by Kriek&Conroy13
    
    Parameters
    ----------
    lm : float array
        RF Wavelength.
    fl : float array
        in fnu
    Av : float
        in mag
    nr : int array
        index, to be used for sorting.
    Rv : float
        from Calzetti+00
    gamma : float
        See Eq.1
    '''
    # # Validation;
    # if any(np.diff(lm)<0):
    #     print('Something is wrong in lm: dust_kc of function.py')

    Kl = np.zeros(len(lm), dtype='float')

    lmm  = lm/10000. # in micron
    con1 = (lmm<=0.63)
    con2 = (lmm>0.63)  & (lmm<=lmlimu)
    con3 = (lmm>lmlimu)

    Kl1 = (2.659 * (-2.156 + 1.509/lmm[con1] - 0.198/lmm[con1]**2 + 0.011/lmm[con1]**3) + Rv)
    Kl2 = (2.659 * (-1.857 + 1.040/lmm[con2]) + Rv)
    Kl3 = (2.659 * (-1.857 + 1.040/lmlimu + lmm[con3] * 0) + Rv)

    #nr0 = nr[con0]
    nr1 = nr[con1]
    nr2 = nr[con2]
    nr3 = nr[con3]

    #lmm0 = lmm[con0]
    lmm1 = lmm[con1]
    lmm2 = lmm[con2]
    lmm3 = lmm[con3]

    #fl0 = fl[con0]
    fl1 = fl[con1]
    fl2 = fl[con2]
    fl3 = fl[con3]

    Kl   = np.concatenate([Kl1,Kl2,Kl3])
    nrd  = np.concatenate([nr1,nr2,nr3])
    lmmc = np.concatenate([lmm1,lmm2,lmm3])
    flc  = np.concatenate([fl1,fl2,fl3])

    Eb = 0.85 - 1.9 * gamma

    # Bump;
    lm0   = 2175 / 10000 # micron m by Noll et al. (2009)
    dellm = 350 / 10000 # micron m by Noll et al. (2009)
    D = Eb * (lmmc * dellm)**2 / ((lmmc**2-lm0**2)**2+(lmmc * dellm)**2)
    #
    Alam   = Av / Rv * (Kl + D) * (lmmc / lmv)**gamma
    fl_cor = flc[:] * 10**(-0.4*Alam[:])

    if f_Alam:
        return fl_cor, lmmc*10000., nrd, Alam
    else:
        return fl_cor, lmmc*10000., nrd


_DUST_CALZ_CACHE = {}


def dust_calz(lm, fl, Av:float, nr, Rv:float = 4.05, lmlimu:float = 3.115, f_Alam:bool = False):
    '''
    Parameters
    ----------
    lm : float array
        wavelength, at RF. Should be already sorted.
    fl : float array
        fnu
    Av : float
        in mag
    nr : int array
        index, to be used for sorting.
    Rv : float
        from Calzetti+00
    lmlimu : float
        Upper limit. 2.2 in Calz+00
    '''
    lm = np.asarray(lm)
    out_dtype = (lm[:1]*0).dtype
    lmm = lm/10000. # in micron

    # The curve depends only on wavelength; reuse it when called again on the same grid
    # (e.g. every likelihood call when redshift is fixed).
    cache = _DUST_CALZ_CACHE
    if cache.get('key') == (Rv, lmlimu, out_dtype) and np.array_equal(cache['lm'], lm, equal_nan=True):
        Kl, valid, zero, all_valid = cache['Kl'], cache['valid'], cache['zero'], cache['all_valid']
    else:
        con1 = (lmm<=0.63)
        con2 = (lmm>0.63)  & (lmm<=lmlimu)
        con3 = (lmm>lmlimu)
        valid = con1 | con2 | con3 # i.e. not NaN

        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            K1 = (2.659 * (-2.156 + 1.509/lmm - 0.198/lmm**2 + 0.011/lmm**3) + Rv)
            K2 = (2.659 * (-1.857 + 1.040/lmm) + Rv)
            K3 = (2.659 * (-1.857 + 1.040/lmlimu + lmm * 0) + Rv)
        zero = lm*0 # NaN where lm is NaN, as in the original implementation.
        Kl = np.where(con1, K1, np.where(con2, K2, np.where(con3, K3, zero))).astype(out_dtype, copy=False)
        all_valid = bool(valid.all())
        cache.update({'key':(Rv, lmlimu, out_dtype), 'lm':lm.copy(), 'Kl':Kl, 'valid':valid, 'zero':zero, 'all_valid':all_valid})

    if all_valid:
        nrd = np.asarray(nr).astype(out_dtype)
        lmmc = lmm
        flc = np.asarray(fl).astype(out_dtype)
    else:
        nrd = np.where(valid, nr, zero).astype(out_dtype)
        lmmc = np.where(valid, lmm, zero).astype(out_dtype)
        flc = np.where(valid, fl, zero).astype(out_dtype)

    Alam = Kl * Av / Rv
    fl_cor = flc[:] * 10**(-0.4*Alam[:])

    if False:#True:#
        import matplotlib.pyplot as plt
        plt.close()
        lmm = np.arange(0.1, 2.0, 0.01)
        nr = np.arange(0,len(lmm),1)
        Kl = lmm[:]*0 #np.zeros(len(lm), dtype='float')
        nrd = lmm[:]*0 #np.zeros(len(lm), dtype='float')
        lmmc = lmm[:]*0 #np.zeros(len(lm), dtype='float')
        flc = lmm[:]*0 #np.zeros(len(lm), dtype='float')
        con1 = (lmm<=0.63)
        con2 = (lmm>0.63)  & (lmm<=lmlimu)
        con3 = (lmm>lmlimu)

        Kl[con1] = (2.659 * (-2.156 + 1.509/lmm[con1] - 0.198/lmm[con1]**2 + 0.011/lmm[con1]**3) + Rv)
        Kl[con2] = (2.659 * (-1.857 + 1.040/lmm[con2]) + Rv)
        Kl[con3] = (2.659 * (-1.857 + 1.040/lmlimu + lmm[con3] * 0) + Rv)

        nrd[con1] = nr[con1]
        nrd[con2] = nr[con2]
        nrd[con3] = nr[con3]

        lmmc[con1] = lmm[con1]
        lmmc[con2] = lmm[con2]
        lmmc[con3] = lmm[con3]

        Av = 2.5
        Alam = Kl * Av / Rv
        plt.scatter(lmm, 10**(-0.4*Alam[:]), )
        plt.xlim(0.1, 2.0)
        plt.xscale('log')
        plt.yscale('log')
        plt.show()
        hoge


    if f_Alam:
        return fl_cor, lmmc*10000., nrd, Alam
    else:
        return fl_cor, lmmc*10000., nrd


def dust_mw(lm, fl, Av, nr, Rv=3.1, f_Alam=False):
    '''
    Parameters
    ----------
    lm : float array
        wavelength, at RF, in AA.
    fl : float array
        fnu
    Av : float
        mag
    nr : int array
        index, to be used for sorting.
    Rv : float
        3.1 for MW.
    '''
    # # Validation;
    # if any(np.diff(lm)<0):
    #     print('Something is wrong in lm: dust_mw of function.py')

    lmm  = lm/10000. # into micron
    xx   = 1./lmm

    con0 = (xx>=8.0)
    con1 = (xx>=5.9) & (xx<8.0)
    con2 = (xx>=3.3) & (xx<5.9)
    con3 = (xx>=1.1) & (xx<3.3)
    con4 = (xx<1.1)

    nr0 = nr[con0]
    nr1 = nr[con1]
    nr2 = nr[con2]
    nr3 = nr[con3]
    nr4 = nr[con4]

    lmm0 = lmm[con0]
    lmm1 = lmm[con1]
    lmm2 = lmm[con2]
    lmm3 = lmm[con3]
    lmm4 = lmm[con4]

    fl0 = fl[con0]
    fl1 = fl[con1]
    fl2 = fl[con2]
    fl3 = fl[con3]
    fl4 = fl[con4]

    ax4 =  0.574 * (1./lmm4)**1.61
    bx4 = -0.527 * (1./lmm4)**1.61

    yy  = ((1./lmm3) - 1.82)
    ax3 = 1. + 0.17699 * yy - 0.50447 * yy**2 - 0.02427 * yy**3 + 0.72085 * yy**4\
          + 0.01979 * yy**5 - 0.77530 * yy**6 + 0.32999 * yy**7
    bx3 = 1.41338 * yy + 2.28305 * yy**2 + 1.07233 * yy**3 - 5.38434 * yy**4\
          - 0.62251 * yy**5 + 5.30260 * yy**6 - 2.09002 * yy**7

    Fax2 = Fbx2 = lmm2 * 0
    ax2  = 1.752 - 0.316 * (1./lmm2) - 0.104/(((1./lmm2)-4.67)**2+0.341) + Fax2
    bx2  = -3.090 + 1.825 * (1./lmm2) + 1.206/(((1./lmm2)-4.62)**2+0.263) + Fbx2

    Fax1 = -0.04473 * ((1./lmm1) - 5.9)**2 - 0.009779 * ((1./lmm1) - 5.9)**3
    Fbx1 = 0.2130 * ((1./lmm1) - 5.9)**2 + 0.1207 * ((1./lmm1) - 5.9)**3
    ax1  = 1.752 - 0.316 * (1./lmm1) - 0.104/(((1./lmm1)-4.67)**2+0.341) + Fax1
    bx1  = -3.090 + 1.825 * (1./lmm1) + 1.206/(((1./lmm1)-4.62)**2+0.263) + Fbx1

    Fax0 = -0.04473 * ((1./lmm0) - 5.9)**2 - 0.009779 * ((1./lmm0) - 5.9)**3
    Fbx0 = 0.2130 * ((1./lmm0) - 5.9)**2 + 0.1207 * ((1./lmm0) - 5.9)**3
    ax0  = 1.752 - 0.316 * (1./lmm0) - 0.104/(((1./lmm0)-4.67)**2+0.341) + Fax0
    bx0  = -3.090 + 1.825 * (1./lmm0) + 1.206/(((1./lmm0)-4.62)**2+0.263) + Fbx0

    nrd  = np.concatenate([nr0,nr1,nr2,nr3,nr4])
    lmmc = np.concatenate([lmm0,lmm1,lmm2,lmm3,lmm4])
    flc  = np.concatenate([fl0,fl1,fl2,fl3,fl4])
    ax   = np.concatenate([ax0,ax1,ax2,ax3,ax4])
    bx   = np.concatenate([bx0,bx1,bx2,bx3,bx4])

    Alam = Av * (ax + bx / Rv)

    if False:
        import matplotlib.pyplot as plt
        plt.plot(1/lmmc,Alam/Av,linestyle='-')
        plt.xlim(0,3)
        plt.ylim(0,2.0)
        plt.show()

    fl_cor = flc[:] * 10**(-0.4*Alam[:])

    if f_Alam:
        return fl_cor, lmmc*10000., nrd, Alam
    else:
        return fl_cor, lmmc*10000., nrd


def check_line(data,wave,wht,model):
    '''
    '''
    R_grs = 50
    dw  = 10
    ldw = 5
    dlw = R_grs * 2
    lsig = 1.5 # significance of lines.
    ii0 = 0 + dw
    ii9 = len(data) - dw
    wd  = data * wht
    er  = 1./np.sqrt(wht)
    wht2 = wht

    for ii in range(ii0, ii9, 1):
        concont = (((wave>wave[ii]-dw*R_grs) & (wave<wave[ii]-(dw-ldw)*R_grs)) \
                   | ((wave<wave[ii]+dw*R_grs) & ((wave>wave[ii]+(dw-ldw)*R_grs))))

        xcont = wave[concont]
        ycont = data[concont]
        wycont = wht[concont]

        if len(xcont)>5:
            try:
                z = np.polyfit(xcont, ycont, 1, w=wycont)
                p = np.poly1d(z)
                fconttmp  = p(wave[ii])
                fconttmp1 = p(wave[ii-1])
                fconttmp2 = p(wave[ii+1])

                if data[ii] > er[ii]*lsig + fconttmp and data[ii-1] > er[ii-1]*lsig + fconttmp1 and data[ii+1] > er[ii+1]*lsig + fconttmp2:
                    #print wave[ii]/(1.+zgal), dlw/(1+zgal)
                    for jj in range(len(LW)):
                        #print wave[ii],  LW[jj]*(1.+zgal) - dlw, LW[jj]*(1.+zgal) + dlw, LN[jj]
                        if wave[ii] > LW[jj]*(1.+zgal) - dlw\
                           and wave[ii] < LW[jj]*(1.+zgal) + dlw:
                            wht2[ii-dw:ii+dw] *= 0
                            fLW[jj] = 1
                            print(p, LN[jj], fconttmp, data[ii], wave[ii]/(1.+zgal))
                elif wht2[ii] != 0:
                    wht2[ii] = wht[ii]

            except Exception:
                print('Error in Line Check.')
                pass

    return wht2


def filconv_cen(band0, l0, f0, DIR='FILT/'):
    '''
    Convolution of templates with filter response curves.

    Parameters
    ----------
    '''

    fnu  = np.zeros(len(band0), dtype='float')
    lcen = np.zeros(len(band0), dtype='float')
    for ii in range(len(band0)):
        fd = np.loadtxt(filter_file(band0[ii], DIR), comments='#')
        lfil = fd[:,1]
        ffil = fd[:,2]

        lmin  = np.min(lfil)
        lmax = np.max(lfil)
        imin = 0
        imax = 0

        lcen[ii] = np.sum(lfil*ffil)/np.sum(ffil)

        lamS,spec = l0, f0 #Two columns with wavelength and flux density
        lamF,filt = lfil, ffil #Two columns with wavelength and response in the range [0,1]
        #filt_int = np.interp(lamS,lamF,filt)  #Interpolate Filter to common(spectra) wavelength axis
        fint = interpolate.interp1d(lamF, filt, kind='nearest', fill_value="extrapolate")
        filt_int = fint(lamS)
        filtSpec = filt_int * spec #Calculate throughput
        wht = 1. #/(er1[con_rf])**2

        if len(lamS)>0: #./3*len(x0[con_org]): # Can be affect results.
            I1  = simps(spec/lamS**2*c*filt_int*lamS,lamS)   #Denominator for Fnu
            I2  = simps(filt_int/lamS,lamS)                  #Numerator
            fnu[ii] = I1/I2/c         #Average flux density
        else:
            I1  = 0
            I2  = 0
            fnu[ii] = 0

    return lcen, fnu


def filconv_fast(filts, band, l0, f0, fw=False):
    '''
    Parameters
    ----------
    filts, band : 
        From MB.filts and MB.band, respectively.
    f0: 
        Flux for spectrum, in fnu
    l0: 
        Wavelength for spectrum, in AA (that matches filter response curve's.)

    Notes
    -----
    Same integral as `filconv` (see `band_average`), with the filter curves taken from `band`.
    '''
    l0, f0 = _sorted_spectrum(l0, f0)
    fnu  = np.zeros(len(filts), dtype='float')
    lcen = np.zeros(len(filts), dtype='float')
    if fw:
        fwhm = np.zeros(len(filts[:]), dtype='float')

    for ii in range(len(filts[:])):
        lfil, ffil = _sorted_filter(band['%s_lam'%(filts[ii])], band['%s_res'%(filts[ii])])
        lcen[ii] = np.sum(lfil*ffil)/np.sum(ffil)
        if fw:
            fwhm[ii] = _filter_width(lfil, ffil)
        lam, w = filter_grid(lfil, ffil, dlam_spec=_pixel_in_band(l0, lfil[0], lfil[-1]))
        fnu[ii] = band_average(lam, w, l0, f0)

    if fw:
        return lcen, fnu, fwhm
    else:
        return lcen, fnu


def _sorted_filter(lfil, ffil):
    '''Filter curve sorted in wavelength and normalised to a peak of 1.'''
    lfil = np.asarray(lfil, dtype=float)
    ffil = np.asarray(ffil, dtype=float)
    order = np.argsort(lfil, kind='mergesort')
    lfil, ffil = lfil[order], ffil[order]
    fmax = np.max(ffil) if len(ffil) > 0 else 0
    if fmax > 0:
        ffil = ffil / fmax
    return lfil, ffil


def _sorted_spectrum(l0, f0):
    l0 = np.asarray(l0, dtype=float)
    f0 = np.asarray(f0, dtype=float)
    if len(l0) > 1 and not np.all(np.diff(l0) > 0):
        order = np.argsort(l0, kind='mergesort')
        l0, f0 = l0[order], f0[order]
    return l0, f0


def _filter_width(lfil, ffil):
    '''Width containing the central 90% of the (cumulative) filter response.'''
    ffil_cum = np.cumsum(ffil)
    ffil_cum = ffil_cum / ffil_cum.max()
    con = (ffil_cum>0.05) & (ffil_cum<0.95)
    return np.max(lfil[con]) - np.min(lfil[con]) if np.any(con) else 0.


def _pixel_in_band(l0, lmin, lmax):
    '''Median pixel size of the (sorted) spectrum `l0` around [lmin, lmax].'''
    if len(l0) < 2:
        return None
    i0, i1 = np.searchsorted(l0, [lmin, lmax])
    dl = np.diff(l0[max(i0-1, 0):i1+1])
    dl = dl[dl > 0]
    return float(np.median(dl)) if len(dl) > 0 else None


# Grids of filter_grid, per filter and spectral pixel size.
_FILTER_GRID_CACHE = {}


def filter_grid(lfil, ffil, dlam_spec=None, nmax=20000):
    '''Integration grid for a filter curve.

    The curve (sorted, peak 1) is resampled linearly on a uniform grid at least as fine as the curve
    and as half the pixel of the spectrum, `dlam_spec`. The weights are R/lambda dlambda (trapezoid).

    Returns
    -------
    lam, w : float arrays
        Wavelengths and (unnormalised) weights.
    '''
    lmin, lmax = lfil[0], lfil[-1]
    if len(lfil) < 2 or not lmax > lmin:
        return np.asarray(lfil[:1], dtype=float), np.zeros(min(len(lfil), 1))
    step = np.median(np.diff(lfil))
    if dlam_spec is not None and dlam_spec > 0:
        step = min(step, 0.5 * dlam_spec)
    npt = int(min(max(np.ceil((lmax - lmin) / step) + 1, len(lfil)), nmax))
    lam = np.linspace(lmin, lmax, npt)
    w = np.interp(lam, lfil, ffil) / lam * np.gradient(lam)
    w[0] *= 0.5
    w[-1] *= 0.5
    return lam, w


def band_average(lam, w, l0, f0):
    '''Filter-weighted mean of a spectrum, as in `filconv`.

    .. math::  f_\\nu = \\int R f_\\nu \\, d\\lambda/\\lambda \\Big/ \\int R \\, d\\lambda/\\lambda

    evaluated on the grid of `filter_grid`, with the spectrum (`l0`, sorted; `f0`) interpolated linearly.
    Where the spectrum does not cover the whole filter, the mean is over the covered part. Returns 0 if
    fewer than two grid points are covered.
    '''
    if len(l0) < 2:
        return 0.
    sel = (lam >= l0[0]) & (lam <= l0[-1])
    if np.count_nonzero(sel) < 2:
        return 0.
    ws = w[sel]
    wsum = np.sum(ws)
    if not wsum > 0:
        return 0.
    return float(np.dot(ws, np.interp(lam[sel], l0, f0)) / wsum)


def filconv(band0, l0, f0, DIR, fw=False, f_regist=True, MB=None, has_unit=False):
    '''Flux density of a spectrum in each filter.

    Parameters
    ----------
    f0 : float array
        Flux for spectrum, in fnu
    l0 : float array
        Wavelength for spectrum, in AA (that matches filter response curve's.)
    f_regist : bool
        If True, read filter response curves and register those to MB.

    Returns
    -------
    lcen, fnu (, fwhm) : float arrays
        Response-weighted mean wavelength, band flux density, and width of each filter.

    Notes
    -----
    The band flux is the mean weighted by R/lambda (see `band_average`), integrated on a fine grid for
    each filter with the spectrum interpolated linearly (`filter_grid`). It used to be a sum over the
    spectral pixels inside the filter, with the filter curve taken at the nearest point, which is
    inaccurate where the spectrum is coarse and steep (by up to ~10% in the rest-frame far-UV for
    templates with 20 AA pixels).
    '''
    if MB is None:
        f_regist = True
    if f_regist:
        lfil_lib = {}
        ffil_lib = {}

    try:
        l0.unit
        has_unit = True
        l0 = l0.to(u.AA).value
        f0 = f0.value
    except:
        pass
    l0, f0 = _sorted_spectrum(l0, f0)

    fnu = np.zeros_like(band0, dtype=float)
    lcen = np.zeros_like(band0, dtype=float)
    if fw:
        fwhm = np.zeros_like(band0, dtype=float)

    for ii in range(len(band0)):
        key = '%s'%str(band0[ii])
        if not f_regist:
            try:
                lfil = MB.lfil_lib[key]
                ffil = MB.ffil_lib[key]
                lcen[ii] = MB.lfil_lib['%s_lcen'%key]
                if fw:
                    fwhm[ii] = MB.lfil_lib['%s_fwhm'%key]
            except (AttributeError, KeyError):
                # Cache miss: load this band from file, but keep the bands already cached.
                f_regist = True
                lfil_lib = dict(getattr(MB, 'lfil_lib', {}))
                ffil_lib = dict(getattr(MB, 'ffil_lib', {}))

        if f_regist:
            fd = np.loadtxt(filter_file(key, DIR), comments='#')
            lfil, ffil = _sorted_filter(fd[:,1], fd[:,2])
            lcen[ii] = np.sum(lfil*ffil)/np.sum(ffil)
            width = _filter_width(lfil, ffil)
            if fw:
                fwhm[ii] = width
            lfil_lib[key] = lfil
            ffil_lib[key] = ffil
            lfil_lib['%s_lmin'%key] = lfil[0]
            lfil_lib['%s_lmax'%key] = lfil[-1]
            lfil_lib['%s_lcen'%key] = lcen[ii]
            lfil_lib['%s_fwhm'%key] = width

        dlam = _pixel_in_band(l0, lfil[0], lfil[-1])
        gkey = (key, len(lfil), float(lfil[0]), float(lfil[-1]), float(ffil.sum()), dlam)
        grid = _FILTER_GRID_CACHE.get(gkey)
        if grid is None:
            if len(_FILTER_GRID_CACHE) > 512:
                _FILTER_GRID_CACHE.clear()
            grid = _FILTER_GRID_CACHE[gkey] = filter_grid(lfil, ffil, dlam_spec=dlam)
        fnu[ii] = band_average(grid[0], grid[1], l0, f0)

    if MB is not None and f_regist:
        MB.lfil_lib = lfil_lib
        MB.ffil_lib = ffil_lib
        if fw:
            MB.filt_fwhm = fwhm

    if fw:
        return lcen, fnu, fwhm
    else:
        return lcen, fnu


def fil_fwhm(band0, DIR):
    '''
    Parameters
    ----------
    f0 :
        in fnu
    '''
    fwhm = np.zeros(len(band0), dtype='float')
    for ii in range(len(band0)):
        fd = np.loadtxt(filter_file(band0[ii], DIR), comments='#')
        lfil = fd[:,1]
        ffil = fd[:,2]

        fsum = np.sum(ffil)
        fcum = np.zeros(len(ffil), dtype='float')
        lam0,lam1 = 0,0

        for jj in range(len(ffil)):
            fcum[jj] = np.sum(ffil[:jj])/fsum
            if lam0 == 0 and fcum[jj]>0.05:
                lam0 = lfil[jj]
            if lam1 == 0 and fcum[jj]>0.95:
                lam1 = lfil[jj]

        fwhm[ii] = lam1 - lam0

    return fwhm


def get_ratio_error(flux_n, fluxerr_n, flux_d, fluxerr_d):
    '''
    Get error for flux_n/flux_d
    '''
    A = flux_n/flux_d
    err_tmp = A * np.sqrt( (fluxerr_n/flux_n)**2 + (fluxerr_d/flux_d)**2 )
    return err_tmp
    
    
def get_logratio_error(flux_n, fluxerr_n, flux_d, fluxerr_d):
    '''
    Get error for np.log10(flux_n/flux_d)
    '''
    A = flux_n/flux_d
    err_tmp_before_log = A * np.sqrt( (fluxerr_n/flux_n)**2 + (fluxerr_d/flux_d)**2 )
    err_tmp = (err_tmp_before_log / (A * np.log(10)) )
    return err_tmp
    

def calc_uvj(x0, y0,
             y0_err=[],
            #  lam_b_low=3050, lam_b_hig=3650,
            #  lam_r_low=3950, lam_r_hig=4550,
             is_fnu=False, plot=False, scale_rms=True,
             snlim=0.0, nlim=3,
             fil_path=None, band0 = ['u','v','j']
             ):
    '''
    Parameters
    ----------
    x0, y0 : float arrays
        rest wavelength and flux(flam)
    z0 : float
        redshift
    is_fnu : bool
        if input flux is in fnu, make this True.
    '''
    if not is_fnu:
        # y0 = fnutolam(x0, y0, m0set=25.0)
        y0 = flamtonu(x0, y0, m0set=25.0)
        if len(y0_err) == len(y0):
            y0_err = flamtonu(x0, y0_err, m0set=25.0)

    con1 = ()#(x0>lam_b_low) & (x0<lam_b_hig)
    con2 = ()#(x0>lam_r_low) & (x0<lam_r_hig) & ((x0<4102-100) | (x0>4102+100)) & ((x0<4360-100) | (x0>4360+100))
    # if len(y0_err) == len(y0):
    #     con1 = (x0>lam_b_low) & (x0<lam_b_hig) & (y0/y0_err>snlim)
    #     con2 = (x0>lam_r_low) & (x0<lam_r_hig) & (y0/y0_err>snlim)

    # if len(y0[con1])<nlim or len(y0[con2])<nlim:
    #     return -99,-99

    # Check scale;
    # if len(y0_err) == len(y0) and scale_rms:
    #     fmed1 = np.nanmean(y0[con1])
    #     fcontsub1 = y0[con1] - fmed1
    #     fmed2 = np.nanmean(y0[con2])
    #     fcontsub2 = y0[con2] - fmed2
    #     rms = np.nanstd(np.concatenate([fcontsub1,fcontsub2]))
    #     rms_orig = np.nanmean(np.concatenate([y0_err[con1],y0_err[con2]]))
    #     scl_rms = rms/rms_orig
    #     if scl_rms < 1:
    #         scl_rms = 1
    #     y0_err *= scl_rms

    if len(y0_err) == len(y0):
        # wht = np.zeros(len(y0), float) + 1
        wht = 1./np.square(y0_err)
    else:
        wht = np.zeros(len(y0), float) + 1

    
    if fil_path == None:
        from .paths import get_config_dir
        fil_path = os.path.join(get_config_dir(), 'filter/')

    _,fconv = filconv(band0, x0, y0, fil_path) # f0 in fnu
    fu_t = fconv[0]
    fv_t = fconv[1]
    fj_t = fconv[2]

    # if plot:
    #     import matplotlib.pyplot as plt
    #     if len(y0_err) == len(y0):
    #         plt.errorbar(x0, y0, yerr=y0_err, color='k', zorder=-1)
    #     plt.plot(x0, y0, color='k')
    #     plt.plot(x0[con1], y0[con1], color='b')
    #     plt.plot(x0[con2], y0[con2], color='r')
    #     plt.scatter(np.nanmean(x0[con1]), D41, c='b', marker='o')
    #     plt.scatter(np.nanmean(x0[con2]), D42, c='r', marker='o')
    #     D4 = D42/D41
    #     D4_err = get_ratio_error(D41, D41_err, D42, D42_err)
    #     print(D4,D4_err)
    #     plt.show()
    #     hoge

    if fu_t>0 and fv_t>0:
        uv = -2.5*np.log10(fu_t/fv_t)
        uv_err = get_ratio_error(fu_t, fu_t*0, fv_t, fv_t*0)
    else:
        uv = -99
        uv_err = -99
    if fj_t>0 and fv_t>0:
        vj = -2.5*np.log10(fv_t/fj_t)
        vj_err = get_ratio_error(fv_t, fv_t*0, fj_t, fj_t*0)
    else:
        vj = -99
        vj_err = -99

    return uv, uv_err, vj, vj_err


def calc_balmer(x0, y0,
             y0_err=[],
             lam_b_low=3050, lam_b_hig=3650,
             lam_r_low=3950, lam_r_hig=4550,
             is_fnu=False, plot=False, scale_rms=True,
             snlim=0.0, nlim=3, log=False, fit_linear=True,
             return_fluxes=False,
             ):
    '''
    Parameters
    ----------
    x0, y0 : float arrays
        rest wavelength and flux(flam)
    z0 : float
        redshift
    is_fnu : bool
        if input flux is in fnu, make this True.
    '''
    if not is_fnu:
        # y0 = fnutolam(x0, y0, m0set=25.0)
        y0 = flamtonu(x0, y0, m0set=25.0)
        if len(y0_err) == len(y0):
            y0_err = flamtonu(x0, y0_err, m0set=25.0)

    con1 = (x0>lam_b_low) & (x0<lam_b_hig)
    con2 = (x0>lam_r_low) & (x0<lam_r_hig) & ((x0<4102-100) | (x0>4102+100)) & ((x0<4360-100) | (x0>4360+100))
    if len(y0_err) == len(y0):
        con1 = (x0>lam_b_low) & (x0<lam_b_hig) & (y0/y0_err>snlim)
        con2 = (x0>lam_r_low) & (x0<lam_r_hig) & (y0/y0_err>snlim)
    else:
        fit_linear = False

    if len(y0[con1])<nlim or len(y0[con2])<nlim:
        if return_fluxes:
            return -99,-99,-99,-99,-99,-99
        else:
            return -99,-99

    # Check scale;
    if len(y0_err) == len(y0) and scale_rms:
        fmed1 = np.nanmean(y0[con1])
        fcontsub1 = y0[con1] - fmed1
        fmed2 = np.nanmean(y0[con2])
        fcontsub2 = y0[con2] - fmed2
        rms = np.nanstd(np.concatenate([fcontsub1,fcontsub2]))
        rms_orig = np.nanmean(np.concatenate([y0_err[con1],y0_err[con2]]))
        scl_rms = rms/rms_orig
        if scl_rms < 1:
            scl_rms = 1
        y0_err *= scl_rms

    if True:#len(y0_err) == len(y0):
        # wht = np.zeros(len(y0), float) + 1
        wht = 1./np.square(y0_err)
    else:
        wht = np.zeros(len(y0), float) + 1.0

    if False:#True:#
        D41 = np.nansum(y0[con1] * wht[con1]) / np.nansum(wht[con1])
        D42 = np.nansum(y0[con2] * wht[con2]) / np.nansum(wht[con2])
        D41_err = np.sqrt(1.0 / np.nansum(wht[con1]))
        D42_err = np.sqrt(1.0 / np.nansum(wht[con2]))

    elif False:#True:#
        D41 = np.nansum(y0[con1] * wht[con1]) / np.nansum(wht[con1])
        D42 = np.nansum(y0[con2] * wht[con2]) / np.nansum(wht[con2])
        D41_err_1 = np.sqrt(1.0 / np.nansum(wht[con1]))
        D42_err_1 = np.sqrt(1.0 / np.nansum(wht[con2]))
        D41_err_2 = np.nanstd(y0[con1])
        D42_err_2 = np.nanstd(y0[con2])
        D41_err = np.sqrt(D41_err_1**2 + D41_err_2**2)
        D42_err = np.sqrt(D42_err_1**2 + D42_err_2**2)

    elif fit_linear:
        import borgpipe as bp
        from utils import fit_linear_relation
        Nmc = 1e3

        try:
            x,xerr,y,yerr = x0[con1], x0[con1]*0, y0[con1], y0_err[con1]
            sampler = fit_linear_relation(x,xerr,y,yerr, Nmc=Nmc, Nwalker=50, Ndim=3,
                    initial_guess=None,Mn=np.nanmedian(x), cpklname=None, save_pcl=True,
                    slope_fix=None, method=None, sigma_clip=False, nsigma=4.0)
            flat_samples_41 = sampler.get_chain(discard=int(Nmc/2), thin=2, flat=True)
            x,xerr,y,yerr = x0[con2], x0[con2]*0, y0[con2], y0_err[con2]
            sampler = fit_linear_relation(x,xerr,y,yerr, Nmc=Nmc, Nwalker=50, Ndim=3,
                    initial_guess=None,Mn=np.nanmedian(x), cpklname=None, save_pcl=True,
                    slope_fix=None, method=None, sigma_clip=False, nsigma=4.0)
            flat_samples_42 = sampler.get_chain(discard=int(Nmc/2), thin=2, flat=True)
        except:
            if return_fluxes:
                return -99,-99,-99,-99,-99,-99
            else:
                return -99,-99

        D41s = np.zeros(int(Nmc/2), float)
        D42s = np.zeros(int(Nmc/2), float)
        for i in range(int(Nmc/2)):
            D41s[i] = flat_samples_41[i,0]
            D42s[i] = flat_samples_42[i,0]
        D41_mc = np.nanpercentile(D41s,[16,50,84])
        D42_mc = np.nanpercentile(D42s,[16,50,84])
        D41 = D41_mc[1]
        D42 = D42_mc[1]
        D41_err = np.abs(D41_mc[2] - D41_mc[0])/2.
        D42_err = np.abs(D42_mc[2] - D42_mc[0])/2.

    else:
        D41 = np.nanmean(y0[con1])
        D42 = np.nanmean(y0[con2])
        D41_err = np.nanstd(y0[con1])
        D42_err = np.nanstd(y0[con2])
    # print(D41,D41_err,D42,D42_err)

    if plot:
        import matplotlib.pyplot as plt
        if len(y0_err) == len(y0):
            plt.errorbar(x0, y0, yerr=y0_err, color='k', zorder=-1)
        plt.plot(x0, y0, color='k')
        plt.plot(x0[con1], y0[con1], color='b')
        plt.plot(x0[con2], y0[con2], color='r')
        plt.scatter(np.nanmean(x0[con1]), D41, c='b', marker='o')
        plt.scatter(np.nanmean(x0[con2]), D42, c='r', marker='o')
        D4 = D42/D41
        D4_err = get_ratio_error(D41, D41_err, D42, D42_err)
        print(D4,D4_err)
        plt.errorbar(np.nanmean(x0[con1]), D41, yerr=D41_err, color='b', zorder=-2)
        plt.errorbar(np.nanmean(x0[con2]), D42, yerr=D42_err, color='r', zorder=-2)
        plt.show()
        hoge

    if D41>0 and D42>0:
        if log:
            D4 = np.log10(D42/D41)
            D4_err = get_logratio_error(D41, D41_err, D42, D42_err)
        else:
            D4 = D42/D41
            D4_err = get_ratio_error(D41, D41_err, D42, D42_err)
        if return_fluxes:
            return D4, D4_err, D41, D41_err, D42, D42_err
        else:
            return D4, D4_err
    else:
        # print('D41 and D42 are:',D42, D41)
        if return_fluxes:
            return -99, -99, -99, -99, -99, -99
        else:
            return -99, -99


def calc_Dn4(x0, y0, z0,
             lam_b_low=3750, lam_b_hig=3950,
             lam_r_low=4050, lam_r_hig=4250,
             is_fnu=False,
             ):
    '''
    Parameters
    ----------
    x0, y0 : float arrays
        wavelength and flux(flam)
    z0 : float
        redshift
    '''
    con1 = (x0/(1+z0)>lam_b_low) & (x0/(1+z0)<lam_b_hig)
    con2 = (x0/(1+z0)>lam_r_low) & (x0/(1+z0)<lam_r_hig)
    if is_fnu:
        y0 = fnutolam(x0, y0, m0set=25.0)
        
    D41 = np.nanmean(y0[con1])
    D42 = np.nanmean(y0[con2])
        
    if D41>0 and D42>0:
        D4 = D42/D41
        return D4
    else:
        # print('D41 and D42 are:',D42, D41)
        return -99


def gaus(x,a,x0,sigma):
    return a*np.exp(-(x-x0)**2/(2*sigma**2))


def detect_line(xcont, ycont, wycont, zgal):
    ################
    # Line library
    ################
    LN = ['Mg2', 'Ne5', 'O2', 'Htheta', 'Heta', 'Ne3', 'Hdelta', 'Hgamma', 'Hbeta', 'O3', 'Halpha', 'S2L', 'S2H']
    LW = [2800, 3347, 3727, 3799, 3836, 3869, 4102, 4341, 4861, 4983, 6563, 6717, 6731]
    fLW = np.zeros(len(LW), dtype='int') # flag.

    R_grs = 50
    dw  = 5
    ldw = 5
    dlw = R_grs * 2
    lsig = 3 # significance of lines.
    er   = 1./np.sqrt(wycont)

    con = (xcont<20000)
    z = np.polyfit(xcont[con], ycont[con], 5, w=wycont[con])
    p = np.poly1d(z)
    ypoly = p(xcont)

    wht2   = wycont
    flag_l = 0

    for ii in range(len(xcont)):
        if ycont[ii] > er[ii]*lsig + ypoly[ii] and ycont[ii-1] > er[ii-1]*lsig + ypoly[ii-1] and ycont[ii+1] > er[ii+1]*lsig + ypoly[ii+1] and wht2[ii]:
            for jj in range(len(LW)):
                if xcont[ii]/(1.+zgal) > LW[jj] -  dw and xcont[ii]/(1.+zgal) < LW[jj] +  dw:
                    wht2[ii-dw:ii+dw] *= 0
                    flag_l  = 1
                    fLW[jj] = 1

    return wht2,flag_l


def check_line_cz(ycont,xcont,wycont,model,zgal):
    er = 1./np.sqrt(wycont)
    try:
        wht2, flag_l = detect_line(xcont, ycont, wycont, zgal)
        if flag_l == 1:
            wycont = wht2
            wht2, flag_l = detect_line(xcont, ycont, wycont,zgal)
    except Exception:
        wht2 = wycont
        pass

    z = np.polyfit(xcont, ycont, 5, w=wht2)
    p = np.poly1d(z)
    ypoly = p(xcont)

    return wht2, ypoly


def check_line_cz_man(ycont,xcont,wycont,model,zgal,LW=LW0,norder=5.):
    '''
    Parameters
    ----------
    LW : 
        List for emission lines to be masked.

    Returns
    -------
    wht : 
        Processed weight, where wavelength at line exists is masked.
    ypoly : 
        Fitted continuum flux.
    '''

    er  = 1./np.sqrt(wycont)
    try:
        wht2, flag_l = detect_line_man(xcont, ycont, wycont, zgal, LW, model)
    except Exception:
        print('Error in Line Check.')
        wht2 = wycont
        pass

    z     = np.polyfit(xcont, ycont, norder, w=wht2)
    p     = np.poly1d(z)
    ypoly = p(xcont)

    return wht2, ypoly

def detect_line_man(xcont, ycont, wycont, zgal, LW, model):
    #R_grs = 45
    #R_grs = 23.0
    R_grs = (xcont[1] - xcont[0])
    dw   = 1

    con   = (xcont<20000)
    z     = np.polyfit(xcont[con], ycont[con], 5, w=wycont[con])
    p     = np.poly1d(z)

    wht2   = wycont
    flag_l = 0

    for ii in range(len(xcont)):
        if 1 > 0:
            for jj in range(len(LW)):
                if xcont[ii]/(1.+zgal) > LW[jj] - dw*R_grs and xcont[ii]/(1.+zgal) < LW[jj] + dw*R_grs:
                    wht2[int(ii-dw):int(ii+dw)] *= 0
                    flag_l  = 1

    return wht2,flag_l


def check_line_man(data,xcont,wht,model,zgal,LW=LW0,lsig=1.5):
    '''
    Parameters
    ----------
    lsig : float
        which sigma to detect lines.
    '''
    fLW = np.zeros(len(LW), dtype='int') # flag.
    R_grs = (xcont[1] - xcont[0])
    dw    = 1.

    er = wht * 0
    con_wht = (wht>0)
    er[con_wht] = 1./np.sqrt(wht[con_wht])

    wht2 = np.zeros(len(wht),'float')
    wht2[:]= wht[:]
    flag_l = 0

    for ii in range(len(xcont)):
        for jj in range(len(LW)):
            if LW[jj]>0:
                if xcont[ii]/(1.+zgal) > LW[jj] - dw*R_grs and xcont[ii]/(1.+zgal) < LW[jj] + dw*R_grs:
                    wht2[int(ii-dw):int(ii+dw)] *= 0
                    flag_l  = 1

    return wht2
