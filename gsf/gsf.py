import numpy as np
import sys
import matplotlib.pyplot as plt
import os.path
import string
from astropy.cosmology import WMAP9 as cosmo
from astropy.io import fits
import asdf

# From gsf
from .fitting import Mainbody
from .templates import make_templates
from .function_class import Func,Func_tau
from .basic_func import Basic,Basic_tau
from .function import read_input

import timeit
start = timeit.default_timer()


def run_gsf_template(inputs, fplt=0, tau_lim=0.001, idman=None, nthin=1, delwave=10,
    f_IGM=True, upmass=300):
    '''
    Purpose
    -------
    This is only for 0 and 1, to get templates.
    Not for fitting, nor plotting.

    '''

    MB = Mainbody(inputs, c=3e18, Mpc_cm=3.08568025e+24, m0set=25.0, pixelscale=0.06, cosmo=cosmo, idman=idman)

    if os.path.exists(MB.DIR_TMP) == False:
        os.mkdir(MB.DIR_TMP)

    MB.upmass = upmass

    #
    # Then load Func and Basic with param range.
    #
    if MB.SFH_FORM == -99:
        MB.fnc = Func(MB) # Set up the number of Age/ZZ
        MB.bfnc = Basic(MB)
    else:
        MB.fnc = Func_tau(MB) # Set up the number of Age/ZZ
        MB.bfnc = Basic_tau(MB)

    #
    # 0. Make basic templates
    #
    if fplt == 0 or fplt == 1 or fplt == 2:
        #
        # 0. Make basic templates
        #
        if fplt==0:
            lammax = 40000 * (1.+MB.zgal) # AA
            if MB.f_dust:
                lammax = 2000000 * (1.+MB.zgal) # AA

            if MB.f_general:
                    from .templates_z0 import make_templates_z0_general
                    make_templates_z0_general(MB, lammax=lammax)

            elif MB.SFH_FORM == -99:
                if MB.f_bpass == 1:
                    from .templates_z0 import make_templates_z0_bpass
                    make_templates_z0_bpass(MB, lammax=lammax, upmass=MB.upmass)
                else:
                    from .templates_z0 import make_templates_z0
                    make_templates_z0(MB, lammax=lammax)
            else:
                from .templates_z0 import make_templates_z0_tau
                make_templates_z0_tau(MB, lammax=lammax)            

    #
    # 1. Start making redshifted templates.
    #
    if fplt<2:
        #
        # 1. Start making redshifted templates.
        #
        if MB.SFH_FORM == -99:
            make_templates(MB, tau_lim=tau_lim, nthin=nthin, delwave=delwave, f_IGM=f_IGM)
        else:
            make_templates(MB, tau_lim=tau_lim, nthin=nthin, delwave=delwave, f_IGM=f_IGM)

    return MB


def run_gsf_all(parfile, fplt, cornerplot=True, f_plot_chain=True, f_Alog=True, idman:str=None, 
    zman=None, zman_min=None, zman_max=None, f_label=True, f_symbol=True, 
    f_SFMS=False, f_fill=True, save_sed=True, figpdf=False, mmax_sfh=300, 
    f_prior_sfh=False, norder_sfh_prior=3, upmass=300,
    f_shuffle=False, amp_shuffle=1e-2, Zini=None, tau_lim=0.001,
    skip_sfh=False, f_fancyplot=False, skip_zhist=False, f_sfh_yaxis_force=True, tset_SFR_SED=0.1, 
    nthin=1, delwave=1, f_plot_resid=False, scale=None, f_plot_filter=True,
    mmax_param:int=1000, verbose=False, plot_style:str='summary',
    ):
    '''
    Purpose
    -------
    gsf pipeline, which runs all steps.

    Parameters
    ----------
    delwave : float
        If >0, the input templates get smoothing to delwave. 
        For fsps, this seems to be critical, so it has the same delwave over the template wavelength range.
    plot_style : str
        'summary' (default): SED, SFH, corner and chain figures drawn by `gsf.plot_summary`.
        'classic': the figures of gsf 2.1 and earlier.
    '''
    if not verbose:
        import warnings
        warnings.filterwarnings('ignore')

    ######################
    # Read from Input file
    ######################
    inputs = read_input(parfile)
    MB = Mainbody(inputs, c=3e18, Mpc_cm=3.08568025e+24, m0set=25.0, pixelscale=0.06, 
                cosmo=cosmo, idman=idman, zman=zman, zman_min=zman_min, zman_max=zman_max)
    
    if not MB.flag_class:
        return False

    if verbose:
        import logging
        for name in ['gsf', MB.logger.name]:
            lg = logging.getLogger(name)
            lg.setLevel(logging.DEBUG)
            for h in lg.handlers:
                h.setLevel(logging.DEBUG)

    from . import __version__
    MB.plot_style = plot_style
    MB.logger.info('gsf %s | %s | target %s | starting at step %d'%(__version__, parfile, MB.ID, fplt))

    from . import native
    if not native.available():
        MB.logger.info('The C++ module of gsf was not built; fits with a free redshift are slower.')

    # Register some params;
    MB.tau_lim = tau_lim
    MB.nthin = nthin
    MB.delwave = delwave
    MB.upmass = upmass

    if os.path.exists(MB.DIR_TMP) == False:
        os.mkdir(MB.DIR_TMP)

    #
    # Then load Func and Basic with param range.
    #
    if MB.SFH_FORM == -99:
        MB.fnc = Func(MB) # Set up the number of Age/ZZ
        MB.bfnc = Basic(MB)
    else:
        MB.fnc = Func_tau(MB) # Set up the number of Age/ZZ
        MB.bfnc = Basic_tau(MB)

    #
    # Make templates based on input redsfift.
    #
    flag_suc = True
    if fplt == 0 or fplt == 1:
        #
        # 0. Make basic templates
        #
        if fplt==0:
            lammax = 40000 * (1.+MB.zgal) # AA
            if MB.f_dust:
                lammax = 2000000 * (1.+MB.zgal) # AA

            if MB.f_general:
                    from .templates_z0 import make_templates_z0_general
                    make_templates_z0_general(MB, lammax=lammax, delwave=MB.delwave)

            elif MB.SFH_FORM == -99:
                if MB.f_bpass == 1:
                    from .templates_z0 import make_templates_z0_bpass
                    make_templates_z0_bpass(MB, lammax=lammax, upmass=MB.upmass)
                else:
                    from .templates_z0 import make_templates_z0
                    make_templates_z0(MB, lammax=lammax)
            else:
                from .templates_z0 import make_templates_z0_tau
                make_templates_z0_tau(MB, lammax=lammax)            

    if not flag_suc:
        sys.exit()

    if fplt <= 2:
        MB.zprev = MB.zgal 
        MB.ndim_keep = MB.ndim
        #
        # 1. Start making redshifted templates, at z=MB.zgal.
        #
        if MB.SFH_FORM == -99:
            flag_suc = make_templates(MB, tau_lim=MB.tau_lim, nthin=MB.nthin, delwave=MB.delwave)
        else:
            flag_suc = make_templates(MB, tau_lim=MB.tau_lim, nthin=MB.nthin, delwave=MB.delwave)

        if not flag_suc:
            return False

        #
        # 2. Main fitting part.
        #
        flag_suc = MB.main(cornerplot=cornerplot, f_plot_chain=f_plot_chain, f_shuffle=f_shuffle, amp_shuffle=amp_shuffle, Zini=Zini, 
            f_prior_sfh=f_prior_sfh, norder_sfh_prior=norder_sfh_prior)

        while (flag_suc and flag_suc!=2):

            MB.ndim = MB.ndim_keep
            MB.logger.info('Remaking the templates at the updated redshift...')

            # Make temp at the new z
            if MB.SFH_FORM == -99:
                flag_suc = make_templates(MB, tau_lim=MB.tau_lim, nthin=MB.nthin, delwave=MB.delwave)
            else:
                flag_suc = make_templates(MB, tau_lim=MB.tau_lim, nthin=MB.nthin, delwave=MB.delwave)
            if not flag_suc:
                return False

            MB.logger.info('Fitting again with the updated templates and redshift.')

            flag_suc = MB.main(cornerplot=cornerplot, f_plot_chain=f_plot_chain, f_shuffle=f_shuffle, amp_shuffle=amp_shuffle, Zini=Zini, 
                f_prior_sfh=f_prior_sfh, norder_sfh_prior=norder_sfh_prior)

        # Total calculation time
        stop = timeit.default_timer()
        MB.logger.info('Fitting finished in %.1f s'%(stop - start))

    if not flag_suc:
        sys.exit()

    if fplt <= 3 and flag_suc:

        # Use the final redshift;
        from .output import read_params
        MB.zgal = read_params(MB.DIR_OUT, MB.ID)[0].header['ZMC']

        # Templates at the final redshift; remade if those in memory are at another redshift
        # (e.g. after a fit with free redshift in this session).
        if not MB.ztemplate or getattr(MB, 'ztemplate_z', None) != float(MB.zgal):
            flag_suc = make_templates(MB, tau_lim=tau_lim, nthin=nthin, delwave=delwave)
            if not flag_suc:
                return False

        from .class_plot import PLOT
        clsplot = PLOT(MB, f_silence=True)

        if not skip_sfh:
            if MB.SFH_FORM == -99:
                clsplot.plot_sfh(fil_path=MB.DIR_FILT, mmax=mmax_sfh,
                dust_model=MB.dust_model, DIR_TMP=MB.DIR_TMP, 
                f_SFMS=f_SFMS, f_symbol=f_symbol, skip_zhist=skip_zhist, 
                tau_lim=tau_lim, tset_SFR_SED=tset_SFR_SED, f_sfh_yaxis_force=f_sfh_yaxis_force)

                clsplot.plot_sed(fil_path=MB.DIR_FILT,
                figpdf=figpdf, save_sed=save_sed, mmax=mmax_sfh,
                dust_model=MB.dust_model, DIR_TMP=MB.DIR_TMP, f_label=f_label, f_fill=f_fill, 
                f_fancyplot=f_fancyplot, f_plot_resid=f_plot_resid, scale=scale, f_plot_filter=f_plot_filter)

            else:
                clsplot.plot_sfh_tau(fil_path=MB.DIR_FILT, mmax=mmax_sfh,
                dust_model=MB.dust_model, DIR_TMP=MB.DIR_TMP, 
                f_SFMS=f_SFMS, f_symbol=f_symbol, skip_zhist=skip_zhist, 
                tau_lim=tau_lim, tset_SFR_SED=tset_SFR_SED, f_sfh_yaxis_force=f_sfh_yaxis_force)

                clsplot.plot_sed_tau(fil_path=MB.DIR_FILT,
                figpdf=figpdf, save_sed=save_sed, mmax=mmax_sfh,
                dust_model=MB.dust_model, DIR_TMP=MB.DIR_TMP, f_label=f_label, f_fill=f_fill, 
                f_fancyplot=f_fancyplot, f_plot_resid=f_plot_resid, scale=scale, f_plot_filter=f_plot_filter)

        if not skip_sfh and plot_style != 'classic':
            _plot_summary_figures(MB)

    if fplt == 6:
        # The physical-parameter corner plot (plot_sed.plot_corner_physparam_summary)
        # was removed from the package; see `gsf_corner_<ID>.png` from the fitting step instead.
        MB.logger.warning('`fplt=6` (physical-parameter corner plot) is no longer available.')

    if fplt in (0, 1, 2, 3):
        MB.logger.info('Done. Results are in %s'%os.path.abspath(MB.DIR_OUT))

    return MB


def _plot_summary_figures(MB):
    '''SED and SFH figures from gsf_<ID>.asdf; they replace the classic PNGs of the same names.'''
    from .plot_summary import plot_sed_summary, plot_sfh_summary
    file_asdf = os.path.join(MB.DIR_OUT, 'gsf_%s.asdf'%MB.ID)
    if not os.path.exists(file_asdf):
        MB.logger.warning('%s not found; keeping the classic SED and SFH figures.'%file_asdf)
        return
    try:
        plot_sed_summary(file_asdf, snlim=getattr(MB, 'SNlim', 1.0))
        plot_sfh_summary(file_asdf, cosmo=getattr(MB, 'cosmo', None))
    except Exception as e:
        MB.logger.warning('Summary figures failed (%s); keeping the classic SED and SFH figures.'%e)
        MB.logger.debug('Summary figure error', exc_info=True)


if __name__ == "__main__":
    '''
    '''
    parfile = sys.argv[1]
    fplt = int(sys.argv[2])
    upmass = float(sys.argv[3]) if len(sys.argv) > 3 else 300

    run_gsf_all(parfile, fplt, upmass=upmass)
