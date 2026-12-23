import numpy as np
import logging
_logger = logging.getLogger('gsf.plot')
from .output import read_params, read_chain, update_output


def _legend_if_labeled(ax, **kwargs):
    '''Draw a legend only if the axes have labelled artists (avoids an empty legend frame).'''
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        return ax.legend(**kwargs)
    return None
# import sys
import asdf
import matplotlib.pyplot as plt
# from numpy import log10
# from scipy.integrate import simps
import os
# import time
from matplotlib.ticker import FormatStrFormatter
import matplotlib.ticker as ticker
# import scipy.interpolate as interpolate
from astropy.io import fits
from astropy import units as u
from lmfit import Parameters
from astropy.convolution import convolve

# Custom modules
from .function import *
# from .function_class import Func
# from .basic_func import Basic
from .function_igm import *
from .templates import get_LSF


def _read_fits(file):
    '''Read a FITS file fully into memory and close it, so no file handle is left open.'''
    with fits.open(file, memmap=False) as hdul:
        return fits.HDUList([hdu.copy() for hdu in hdul])


def _chi_nondetection(sig, model, nsigma=1.0):
    '''Upper-limit term of the log-likelihood, as in the fit; see `gsf.posterior_flexible.upper_limit_lnlike`.'''
    from .posterior_flexible import upper_limit_lnlike
    return upper_limit_lnlike(model, sig, nsigma)


def _read_asdf_tree(file):
    '''Read an ASDF file's tree fully into memory (numpy arrays) and close the file.'''
    with asdf.open(file, lazy_load=False, memmap=False) as af:
        return {key: af.tree[key] for key in af.tree}


class PLOT(object):
    '''
    '''
    def __init__(self, mb, f_silence=True):
        ''''''
        self.mb = mb
        self.f_grsm = False

        # if f_silence:
        #     import matplotlib
        #     matplotlib.use("Agg")
        # else:
        #     import matplotlib

        self.skip_zhist = False
        if self.mb.has_ZFIX:
            self.skip_zhist = True
        if not self.mb.ZEVOL:
            self.skip_zhist = True

        NUM_COLORS = len(self.mb.age)
        cm = plt.get_cmap('gist_rainbow_r')
        self.col = np.atleast_2d([cm(1.*i/NUM_COLORS) for i in range(NUM_COLORS)])

        self.lines_dict = {'H1_1215.67':1215.67, 'He2_1640.42':1640.42, 'H1_4861.32':4861.32, 'H1_6562.80':6562.80}

        return 


    def add_sfms(self, tt, mass, f_log_sfh=True):
        """"""
        conA = ()
        IMF = int(self.mb.inputs['NIMF'])
        # SFMS_16 = get_SFMS(self.zbes,tt,10**ACp[:,0],IMF=IMF)
        SFMS_50 = get_SFMS(self.zbes,tt,mass,IMF=IMF)
        # SFMS_84 = get_SFMS(self.zbes,tt,10**ACp[:,2],IMF=IMF)
        if f_log_sfh:
            self.axes['ax1'].fill_between(tt[conA], SFMS_50[conA]-0.2, SFMS_50[conA]+0.2, linestyle='-', color='b', alpha=0.3, zorder=-2)
            self.axes['ax1'].plot(tt[conA], SFMS_50[conA], linestyle='--', color='k', alpha=0.5, zorder=-2)


    def get_uvbeta_obs(self, zp50, lam_b=1250, lam_r=1600, snlim=2, d_scale=1, percs=[16,50,84]):
        ''''''
        xbb = self.mb.dict['xbb']
        # exbb = self.mb.dict['exbb']
        fybb = self.mb.dict['fybb']
        eybb = self.mb.dict['eybb']
        con_bet = (fybb/eybb>snlim) & ((xbb)/(1+zp50)>lam_b) & ((xbb)/(1+zp50)<lam_r)
        nbeta_obs = len(xbb[con_bet])
        if nbeta_obs>1:
            nmc_uv = 3000
            betas_obs = np.zeros(nmc_uv,float)
            y = fybb[con_bet]*c/np.square(xbb[con_bet])/d_scale
            yerr = eybb[con_bet]*c/np.square(xbb[con_bet])/d_scale
            noise = np.zeros((nmc_uv,len(xbb[con_bet])),float)
            for nn in range(len(xbb[con_bet])):
                noise[:,nn] = np.random.normal(0,yerr[nn],nmc_uv)

            for nn in range(nmc_uv):
                betas_obs[nn] = get_uvbeta(xbb[con_bet], y+noise[nn,:], zp50, #elam=yerr,
                                        lam_blue=lam_b, lam_red=lam_r)
            beta_obs_percs = np.nanpercentile(betas_obs,percs)
        else:
            beta_obs_percs = [np.nan,np.nan,np.nan]
        return beta_obs_percs,nbeta_obs


    def get_figure_format_sfh(self, Tzz, zredl, lsfrl, lsfru, y2min, y2max, Txmin, Txmax):
        """"""
        self.axes['ax1'].set_xlabel('$t_\\mathrm{lookback}$/Gyr', fontsize=12)
        self.axes['ax2'].set_xlabel('$t_\\mathrm{lookback}$/Gyr', fontsize=12)

        # This has to come before set_xticks;
        self.axes['ax1t'].set_xscale('log')
        self.axes['ax2t'].set_xscale('log')

        self.axes['ax1t'].xaxis.set_major_locator(ticker.FixedLocator(Tzz[:]))
        self.axes['ax1t'].xaxis.set_major_formatter(ticker.FixedFormatter(zredl[:]))
        self.axes['ax1t'].tick_params(axis='x', labelcolor='k')
        self.axes['ax1t'].xaxis.set_ticks_position('none')
        self.axes['ax1t'].plot(Tzz, Tzz*0+lsfru+(lsfru-lsfrl)*.00, marker='|', color='k', ms=3, linestyle='None')

        self.axes['ax2t'].xaxis.set_major_locator(ticker.FixedLocator(Tzz[:]))
        self.axes['ax2t'].xaxis.set_major_formatter(ticker.FixedFormatter(zredl[:]))
        self.axes['ax2t'].tick_params(axis='x', labelcolor='k')
        self.axes['ax2t'].xaxis.set_ticks_position('none')
        self.axes['ax2t'].plot(Tzz, Tzz*0+y2max+(y2max-y2min)*.00, marker='|', color='k', ms=3, linestyle='None')

        # This has to come after set_xticks;
        self.axes['ax1t'].set_xlim(Txmin, Txmax)
        self.axes['ax2t'].set_xlim(Txmin, Txmax)
        _legend_if_labeled(self.axes['ax1'], loc=0, fontsize=9)

        dely2 = 0.1
        while (y2max-y2min)/dely2>7:
            dely2 *= 2.

        y2ticks = np.arange(y2min, y2max, dely2)
        self.axes['ax2'].set_yticks(y2ticks)
        self.axes['ax2'].set_yticklabels(np.arange(y2min, y2max, dely2), minor=False)
        self.axes['ax2'].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        return 


    def define_axis_sfh(self, f_log_sfh=True, skip_zhist=True):
        ''''''
        self.axes = {'ax1':None, 'ax1t':None, 'ax2':None, 'ax2t':None, 'ax4':None, 'ax4t':None}
        # Create exactly one figure (an extra one used to be created and leaked when skip_zhist).
        if skip_zhist:
            if f_log_sfh:
                self.axes['fig'] = plt.figure(figsize=(5.5,2.8))
            else:
                self.axes['fig'] = plt.figure(figsize=(6.2,2.8))
            self.axes['fig'].subplots_adjust(top=0.88, bottom=0.18, left=0.1, right=0.99, hspace=0.15, wspace=0.3)
        elif f_log_sfh:
            self.axes['fig'] = plt.figure(figsize=(8,2.8))
            self.axes['fig'].subplots_adjust(top=0.88, bottom=0.18, left=0.07, right=0.99, hspace=0.15, wspace=0.3)
        else:
            self.axes['fig'] = plt.figure(figsize=(8.2,2.8))
            self.axes['fig'].subplots_adjust(top=0.88, bottom=0.18, left=0.1, right=0.99, hspace=0.15, wspace=0.3)

        if skip_zhist:
            self.axes['ax1'] = self.axes['fig'].add_subplot(121)
            self.axes['ax2'] = self.axes['fig'].add_subplot(122)
        else:
            self.axes['ax1'] = self.axes['fig'].add_subplot(131)
            self.axes['ax2'] = self.axes['fig'].add_subplot(132)
            self.axes['ax4'] = self.axes['fig'].add_subplot(133)
            self.axes['ax4t'] = self.axes['ax4'].twiny()

        self.axes['ax1t'] = self.axes['ax1'].twiny()
        self.axes['ax2t'] = self.axes['ax2'].twiny()
        return self.axes


    def update_axis_sfh(self, f_log_sfh=True, skip_zhist=True, lsfrl=-1, taumodel=False):
        ''''''
        if self.zbes<2:
            zred  = [self.zbes, 2, 3, 6]
            zredl = ['$z_\\mathrm{obs.}$', 2, 3, 6]
        elif self.zbes<2.5:
            zred  = [self.zbes, 2.5, 3, 6]
            zredl = ['$z_\\mathrm{obs.}$', 2.5, 3, 6]
        elif self.zbes<3.:
            zred  = [self.zbes, 3, 6]
            zredl = ['$z_\\mathrm{obs.}$', 3, 6]
        elif self.zbes<5:
            zred  = [self.zbes, 5, 6, 9]
            zredl = ['$z_\\mathrm{obs.}$', 5, 6, 9]
        elif self.zbes<6:
            zred  = [self.zbes, 6, 9]
            zredl = ['$z_\\mathrm{obs.}$', 6, 9]
        elif self.zbes<12:
            zred  = [self.zbes, 12]
            zredl = ['$z_\\mathrm{obs.}$', 12]
        else:
            zred  = [self.zbes, 20]
            zredl = ['$z_\\mathrm{obs.}$', 20]

        Tzz = np.zeros(len(zred), dtype=float)
        for zz in range(len(zred)):
            Tzz[zz] = (self.Tuni - self.mb.cosmo.age(zred[zz]).value)
            if Tzz[zz] < self.Txmin:
                Tzz[zz] = self.Txmin
        
        lsfru = 2.8
        if np.nanmax(self.SFp[:,2])>2.8:
            lsfru = np.nanmax(self.SFp[:,2])+0.1
        if np.nanmin(self.SFp[:,2])>lsfrl:
            lsfrl = np.nanmin(self.SFp[:,2])+0.1

        if f_log_sfh:
            self.axes['ax1'].set_ylim(lsfrl, lsfru)
            self.axes['ax1'].set_ylabel('$\\log \\dot{M}_*/M_\\odot$yr$^{-1}$', fontsize=12)
        else:
            self.axes['ax1'].set_ylim(0, 10**lsfru)
            self.axes['ax1'].set_ylabel('$\\dot{M}_*/M_\\odot$yr$^{-1}$', fontsize=12)
        self.axes['ax1'].set_xlim(self.Txmin, self.Txmax)
        self.axes['ax1'].set_xscale('log')

        self.axes['ax2'].set_ylabel('$\\log M_*/M_\\odot$', fontsize=12)
        self.axes['ax2'].set_xlim(self.Txmin, self.Txmax)
        self.axes['ax2'].set_ylim(self.y2min, self.y2max)
        self.axes['ax2'].set_xscale('log')
        if taumodel:
            lbl_ax2 = 'ID: %s\n$z_\\mathrm{obs.}:%.2f$\n$\\log M_\\mathrm{*}/M_\\odot:%.2f$\n$\\log Z/Z_\\odot:%.2f$\n$\\log T$/Gyr$:%.2f$\n$\\log \\tau$/Gyr$:%.2f$\n$A_V$/mag$:%.2f$'\
                                %(self.mb.ID, self.zbes, self.ACp[0,1], self.ZCp[0,1], np.nanmedian(self.TC[0,:]), np.nanmedian(self.TAU[0,:]), self.Avtmp[1])
        else:
            lbl_ax2 = 'ID: %s\n$z_\\mathrm{obs.}:%.2f$\n$\\log M_\\mathrm{*}/M_\\odot:%.2f$\n$\\log Z_\\mathrm{*}/Z_\\odot:%.2f$\n$\\log T_\\mathrm{*}$/Gyr$:%.2f$\n$A_V$/mag$:%.2f$'\
                                %(self.mb.ID, self.zbes, self.ACp[0,1], self.ZCp[0,1], np.nanmedian(self.TC[0,:]), self.Avtmp[1])

        self.axes['ax2'].text(0.05, 0.08, lbl_ax2, 
                                fontsize=9, 
                                transform=self.axes['ax2'].transAxes,
                                bbox=dict(facecolor='w', alpha=0.7), zorder=10,
                                horizontalalignment='left')

        dely2 = 0.1
        while (self.y2max-self.y2min)/dely2>7:
            dely2 *= 2.

        y2ticks = np.arange(self.y2min, self.y2max, dely2)
        self.axes['ax2'].set_yticks(y2ticks)
        self.axes['ax2'].set_yticklabels(np.arange(self.y2min, self.y2max, dely2), minor=False)
        self.axes['ax2'].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        if not skip_zhist:
            y3min, y3max = np.min([np.min(self.mb.Zall),-0.8]), np.max([np.max(self.mb.Zall),0.4])
            self.axes['ax4'].set_xlim(self.Txmin, self.Txmax)
            self.axes['ax4'].set_ylim(y3min-0.05, y3max)
            self.axes['ax4'].set_xscale('log')
            self.axes['ax4'].set_yticks([-0.8, -0.4, 0., 0.4])
            self.axes['ax4'].set_yticklabels(['-0.8', '-0.4', '0', '0.4'])
            self.axes['ax4'].yaxis.labelpad = -2
            self.axes['ax4'].set_xlabel('$t_\\mathrm{lookback}$/Gyr', fontsize=12)
            self.axes['ax4'].set_ylabel('$\\log Z_*/Z_\\odot$', fontsize=12)
            self.axes['ax4t'].set_xscale('log')
            self.axes['ax4t'].xaxis.set_major_locator(ticker.FixedLocator(Tzz[:]))
            self.axes['ax4t'].xaxis.set_major_formatter(ticker.FixedFormatter(zredl[:]))
            self.axes['ax4t'].tick_params(axis='x', labelcolor='k')
            self.axes['ax4t'].xaxis.set_ticks_position('none')
            self.axes['ax4t'].plot(Tzz, Tzz*0+y3max+(y3max-y3min)*.00, marker='|', color='k', ms=3, linestyle='None')
            self.axes['ax4t'].set_xlim(self.Txmin, self.Txmax)

        _ = self.get_figure_format_sfh(Tzz, zredl, lsfrl, lsfru, self.y2min, self.y2max, self.Txmin, self.Txmax)

        return


    @staticmethod
    def sfr_tau(t0, tau0, Z=0.0, sfh=0, tt=np.arange(0,13,0.1), Mtot=1.,
        sfrllim=1e-20):
        '''
        Parameters
        ----------
        sfh : int
            1:exponential, 4:delayed exp, 5:, 6:lognormal
        ML : float
            Total Mass.
        tt : float
            Lookback time, in Gyr
        tau0: float
            in Gyr
        t0 : float
            age, in Gyr

        Returns
        -------
        SFR : 
            in Msun/yr
        MFR :
            in Msun

        '''
        yy = np.zeros(len(tt), dtype=float) 
        yyms = np.zeros(len(tt), dtype=float)
        con = (tt<=t0)
        if sfh == 1:
            yy[con] = np.exp((tt[con]-t0)/tau0)
        elif sfh == 4:
            yy[con] = (t0-tt[con]) * np.exp((tt[con]-t0)/tau0)
        elif sfh == 6: # lognorm
            con = (tt>0)
            yy[con] = 1. / np.sqrt(2*np.pi*tau0**2) * np.exp(-(np.log(tt[con])-np.log(t0))**2/(2*tau0**2)) / tt[con]

        # Total mass calculation;
        #deltt = (tt[1] - tt[0]) #* 1e9
        yyms[:] = np.cumsum(yy[::-1])[::-1] #* deltt * 1e9 # in Msun
        
        # Normalization;
        deltt = tt[1] - tt[0]
        C = Mtot/np.max(yyms)
        yyms *= C
        yy *= C / deltt / 1e9 # in Msun/yr

        yy[~con] = sfrllim #1e-20
        yyms[~con] = sfrllim #1e-20
        return tt, yy, yyms


    def get_delt(self, tau_lim=0.001, af=None, continue_to_tcosmo=False):
        """"""
        delT  = np.zeros(len(self.mb.age),dtype=float)
        delTl = np.zeros(len(self.mb.age),dtype=float)
        delTu = np.zeros(len(self.mb.age),dtype=float)
        if af is None:
            if len(self.mb.age) == 1:
                for aa in range(len(self.mb.age)):
                    try:
                        tau_ssp = float(self.mb.inputs['TAU_SSP'])
                    except:
                        _logger.debug('SSP tau is assumed to be %.3e'%(tau_lim))
                        tau_ssp = tau_lim
                    delTl[aa] = tau_ssp/2.
                    delTu[aa] = tau_ssp/2.
                    if self.mb.age[aa] < tau_lim:
                        # This is because fsps has the minimum tau = tau_lim
                        delT[aa] = tau_lim
                    else:
                        delT[aa] = delTu[aa] + delTl[aa]
            else: 
                # @@@ Note: This is only true when CSP...?
                for aa in range(len(self.mb.age)):
                    if aa == 0:
                        delTl[aa] = self.mb.age[aa]
                        delTu[aa] = (self.mb.age[aa+1]-self.mb.age[aa])/2.
                        delT[aa] = delTu[aa] + delTl[aa]
                    elif self.Tuni < self.mb.age[aa]:
                        delTl[aa] = (self.mb.age[aa]-self.mb.age[aa-1])/2.
                        delTu[aa] = self.Tuni - self.mb.age[aa] #delTl[aa] #10.
                        delT[aa] = delTu[aa] + delTl[aa]
                    elif aa == len(self.mb.age)-1:
                        delTl[aa] = (self.mb.age[aa]-self.mb.age[aa-1])/2.
                        if continue_to_tcosmo:
                            delTu[aa] = self.Tuni - self.mb.age[aa]
                        else:
                            delTu[aa] = delTl[aa]
                        delT[aa]  = delTu[aa] + delTl[aa]
                    else:
                        delTl[aa] = (self.mb.age[aa]-self.mb.age[aa-1])/2.
                        delTu[aa] = (self.mb.age[aa+1]-self.mb.age[aa])/2.
                        if self.mb.age[aa]+delTu[aa]>self.Tuni:
                            delTu[aa] = self.Tuni - self.mb.age[aa]
                        delT[aa] = delTu[aa] + delTl[aa]

                    if delTu[aa]<0:
                        delTu[aa] = 1e3

        else:
            for aa in range(len(self.mb.age)):
                delTl[aa] = af['realage%d(Gyr)'%aa] - af['realtau%d(Gyr)'%aa]/2.
                delTu[aa] = af['realage%d(Gyr)'%aa] + af['realtau%d(Gyr)'%aa]/2.
                delT[aa] = af['realtau%d(Gyr)'%aa]
        
        mask_age = (delT<=0) # For those age_template > age_universe
        delT[mask_age] = np.inf
        delT[:] *= 1e9 # Gyr to yr
        delTl[:] *= 1e9 # Gyr to yr
        delTu[:] *= 1e9 # Gyr to yr

        return delT, delTl, delTu


    def plot_sfh(self, flim=0.01, lsfrl=-3, mmax=1000, Txmin=0.08, Txmax=4, lmmin=5, fil_path='./FILT/',
        dust_model=0, f_SFMS=False, f_symbol=True, verbose=False, f_silence=True, DIR_TMP=None,
        f_log_sfh=True, dpi=250, TMIN=0.0001, tau_lim=0.01, skip_zhist=False, 
        tsets_SFR_SED=[0.001,0.003,0.01,0.03,0.1,0.3], tset_SFR_SED=0.1, f_sfh_yaxis_force=True,
        return_figure=False):
        '''
        Purpose
        -------
        Star formation history plot.

        Parametes
        ---------
        flim : float
            Lower limit for plotting an age bin.
        lsfrl : float
            Lower limit for SFR, in logMsun/yr
        f_SFMS : bool
            If true, plot SFR of the main sequence of a ginen stellar mass at each lookback time.
        tset_SFR_SED : float
            in Gyr. Time scale over which SFR estimate is averaged.
        '''
        MB = self.mb
        MB.logger.info('Computing the posterior star formation history...')

        bfnc = MB.bfnc
        ID = MB.ID
        # Z = MB.Zall
        age = MB.age
        age = np.asarray(age)

        if Txmin > np.min(age):
            Txmin = np.min(age) * 0.8

        ###########################
        # Open result file
        ###########################
        self.open_result_file()

        hdul = read_params(self.mb.DIR_OUT, self.mb.ID)

        Asum = 0
        A50 = np.arange(len(age), dtype=float)
        for aa in range(len(A50)):
            A50[aa] = 10**hdul[1].data['A'+str(aa)][1]
            Asum += A50[aa]

        ####################
        # For cosmology
        ####################
        self.Tuni = self.mb.cosmo.age(self.zbes).value #, use_flat=True, **cosmo)
        Tuni0 = (self.Tuni - age[:])

        ##############################
        # Load Pickle
        ##############################
        try:
            data = read_chain(MB.DIR_OUT, ID)
            samples = data['chain'][:]
        except Exception:
            msg = 'Could not read the posterior samples (gsf_%s.asdf).'%ID
            print_err(msg, exit=False)
            return -1

        ######################
        # Mass-to-Light ratio.
        ######################
        AM = np.zeros((len(age), mmax), dtype=float) # Mass in each bin.
        AC = np.zeros((len(age), mmax), dtype=float) -99 # Cumulative mass in each bin.
        AL = np.zeros((len(age), mmax), dtype=float) # Cumulative light in each bin.
        ZM = np.zeros((len(age), mmax), dtype=float) # Z.
        ZC = np.zeros((len(age), mmax), dtype=float) -99 # Cumulative Z.
        ZL = np.zeros((len(age), mmax), dtype=float) -99 # Light weighted cumulative Z.
        TC = np.zeros((len(age), mmax), dtype=float) # Mass weighted T.
        TL = np.zeros((len(age), mmax), dtype=float) # Light weighted T.
        ZMM= np.zeros((len(age), mmax), dtype=float) # Mass weighted Z.
        ZML= np.zeros((len(age), mmax), dtype=float) # Light weighted Z.
        SF = np.zeros((len(age), mmax), dtype=float) # SFR
        Av = np.zeros(mmax, dtype=float) # SFR

        ##################
        # Define axis
        ##################
        _ = self.define_axis_sfh(f_log_sfh=f_log_sfh, skip_zhist=self.skip_zhist)

        # ##############################
        # Add simulated scatter in quad
        # if files are available.
        # ##############################
        try:
            f_zev = int(MB.inputs['ZEVOL'])
        except:
            f_zev = 1

        #####################
        # Get SED based SFR
        #####################
        # f_SFRSED_plot = False
        # SFR_SED = np.zeros(mmax,dtype=float)
        SFRs_SED = np.zeros((mmax,len(tsets_SFR_SED)),dtype=float)

        # ASDF;
        af = MB.af #asdf.open(MB.DIR_TMP + 'spec_all_' + MB.ID + '.asdf')
        af0 = MB.af0 #asdf.open(MB.DIR_TMP + 'spec_all.asdf')
        sedpar = af['ML'] # For M/L
        sedpar0 = af0['ML'] # For mass loss frac.

        # get delt
        delT, delTl, delTu = self.get_delt(tau_lim=tau_lim)#, af=af0)

        AAtmp = np.zeros(len(age), dtype=float)
        ZZtmp = np.zeros(len(age), dtype=float)
        mslist= np.zeros(len(age), dtype=float)

        eAv = 0
        eA = eZ = np.zeros(len(age), dtype=float)
        mm = 0
        while mm<mmax:
            delt_tot = 0
            mtmp  = np.random.randint(len(samples))# + Nburn

            if MB.has_AVFIX:
                Av_tmp = MB.AVFIX
            else:
                try:
                    Av_tmp = samples['AV0'][mtmp]
                except:
                    Av_tmp = samples['AV'][mtmp]

            Avrand = np.random.uniform(-eAv, eAv)
            if Av_tmp + Avrand<0:
                Av[mm] = 0
            else:
                Av[mm] = Av_tmp + Avrand

            for aa in range(len(age)):
                try:
                    # This is in log.
                    AAtmp[aa] = samples['A'+str(aa)][mtmp]
                except:
                    AAtmp[aa] = -10
                    pass

                try:
                    ZZtmp[aa] = samples['Z'+str(aa)][mtmp]
                except:
                    try:
                        ZZtmp[aa] = samples['Z0'][mtmp]
                    except:
                        ZZtmp[aa] = MB.ZFIX

                nZtmp = bfnc.Z2NZ(ZZtmp[aa])
                mslist[aa] = sedpar['ML_'+str(nZtmp)][aa]
                Arand = np.random.uniform(-eA[aa],eA[aa])
                Zrand = np.random.uniform(-eZ[aa],eZ[aa])
                f_m_sur = sedpar0['frac_mass_survive_%d'%nZtmp][aa]

                # quantity in log scale;
                AM[aa, mm] = AAtmp[aa] + np.log10(mslist[aa]) + Arand
                AL[aa, mm] = AM[aa,mm] - np.log10(mslist[aa])
                SF[aa, mm] = AAtmp[aa] + np.log10(mslist[aa] / delT[aa] / f_m_sur) + Arand # log Msun/yr
                ZM[aa, mm] = ZZtmp[aa] + Zrand
                ZMM[aa, mm]= ZZtmp[aa] + AAtmp[aa] + np.log10(mslist[aa]) + Zrand
                ZML[aa, mm]= ZMM[aa,mm] - np.log10(mslist[aa])

                # SFR from SED. This will be converted in log later;
                # if True:
                #     if age[aa]<=tset_SFR_SED:
                #         SFR_SED[mm] += 10**SF[aa, mm] * delT[aa]
                #         delt_tot += delT[aa]

            # if True:
            #     SFR_SED[mm] /= delt_tot
            #     if SFR_SED[mm] > 0:
            #         SFR_SED[mm] = np.log10(SFR_SED[mm])
            #     else:
            #         SFR_SED[mm] = -99

            for aa in range(len(age)):

                if Tuni0[aa]<0:
                    continue

                if np.sum(10**AM[aa:,mm])>0:
                    AC[aa, mm] = np.log10(np.sum(10**AM[aa:,mm]))
                    ZC[aa, mm] = np.log10(np.sum(10**ZMM[aa:,mm])/10**AC[aa, mm])
                if np.sum(10**AL[aa:,mm])>0:
                    ZL[aa, mm] = np.log10(np.sum(10**ZML[aa:,mm])/np.sum(10**AL[aa:,mm]))
                if f_zev == 0: # To avoid random fluctuation in A.
                    ZC[aa,mm] = ZM[aa,mm]

                ACs = 0
                ALs = 0
                for bb in range(aa, len(age), 1):

                    if Tuni0[bb]<0:
                        continue

                    tmpAA = 10**np.random.uniform(-eA[bb],eA[bb])
                    tmpTT = np.random.uniform(-delT[bb]/1e9/2.,delT[bb]/1e9/2.)

                    TC[aa, mm] += (age[bb]+tmpTT) * 10**AAtmp[bb] * mslist[bb] * tmpAA
                    TL[aa, mm] += (age[bb]+tmpTT) * 10**AAtmp[bb] * tmpAA
                    ACs += 10**AAtmp[bb] * mslist[bb] * tmpAA
                    ALs += 10**AAtmp[bb] * tmpAA

                TC[aa, mm] /= ACs
                TL[aa, mm] /= ALs

                if TC[aa, mm]>0:
                    TC[aa, mm] = np.log10(TC[aa, mm])
                else:
                    TC[aa, mm] = np.nan

                if TL[aa, mm]>0:
                    TL[aa, mm] = np.log10(TL[aa, mm])
                else:
                    TL[aa, mm] = np.nan

            # Get SFR from SFH;
            # tset_SFR_SED = 0.03
            SFH_for_interp = np.asarray([s for s in 10**SF[:, mm]] + [0])
            age_for_interp = np.asarray([s for s in np.log10(age)] + [np.nanmax(np.log10(age+delT[aa]/1e9*2))])
            fint_sfr = interpolate.interp1d(age_for_interp, SFH_for_interp, kind='nearest', fill_value="extrapolate")
            delt_int = np.nanmin(age)/10 # in Gyr
            times_int = np.arange(0,np.nanmax(age),delt_int)
            sfr_int = fint_sfr(np.log10(times_int))

            fint_delt = interpolate.interp1d(np.log10(age), delT, kind='nearest', fill_value="extrapolate")
            delt_interp = fint_delt(np.log10(times_int))

            for t in range(len(tsets_SFR_SED)):
                iix = np.argmin(np.abs(times_int-tsets_SFR_SED[t]))
                # print(tsets_SFR_SED[t], delt_interp[iix]/1e9/2.)
                con_sfr = (times_int<tsets_SFR_SED[t]+delt_interp[iix]/1e9/2.)
                SFRs_SED[mm,t] = np.log10(np.nansum(sfr_int[con_sfr]*delt_int)/(tsets_SFR_SED[t]))

            # Do stuff...
            # time.sleep(0.01)
            # Update Progress Bar
            printProgressBar(mm+1, mmax, prefix = 'Posterior SFH', suffix = '', length = 40)
            mm += 1


        self.Avtmp = np.percentile(Av[:],[16,50,84])

        #############
        # Plot
        #############

        #
        # SFH
        #
        AMp = np.zeros((len(age),3), dtype=float)
        ACp = np.zeros((len(age),3), dtype=float)
        ZMp = np.zeros((len(age),3), dtype=float)
        ZCp = np.zeros((len(age),3), dtype=float)
        ZLp = np.zeros((len(age),3), dtype=float)
        SFp = np.zeros((len(age),3), dtype=float)
        for aa in range(len(age)):
            AMp[aa,:] = np.nanpercentile(AM[aa,:], [16,50,84])
            ACp[aa,:] = np.nanpercentile(AC[aa,:], [16,50,84])
            ZMp[aa,:] = np.nanpercentile(ZM[aa,:], [16,50,84])
            ZCp[aa,:] = np.nanpercentile(ZC[aa,:], [16,50,84])
            ZLp[aa,:] = np.nanpercentile(ZL[aa,:], [16,50,84])
            SFp[aa,:] = np.nanpercentile(SF[aa,:], [16,50,84])

        msize = np.zeros(len(age), dtype=float)
        for aa in range(len(age)):
            if A50[aa]/Asum>flim: # if >1%
                msize[aa] = 200 * A50[aa]/Asum

        conA = (msize>=0)
        if f_log_sfh:
            self.axes['ax1'].fill_between(age[conA], SFp[:,0][conA], SFp[:,2][conA], linestyle='-', color='k', alpha=0.5, zorder=-1)
            self.axes['ax1'].errorbar(age, SFp[:,1], linestyle='-', color='k', marker='', zorder=-1, lw=.5)
        else:
            self.axes['ax1'].fill_between(age[conA], 10**SFp[:,0][conA], 10**SFp[:,2][conA], linestyle='-', color='k', alpha=0.5, zorder=-1)
            self.axes['ax1'].errorbar(age, 10**SFp[:,1], linestyle='-', color='k', marker='', zorder=-1, lw=.5)

        if f_symbol:
            for aa in range(len(age)):
                
                if f_log_sfh:
                    self.axes['ax1'].errorbar(age[aa], SFp[aa,1], xerr=[[delTl[aa]/1e9], [delTu[aa]/1e9]], \
                        yerr=[[SFp[aa,1]-SFp[aa,0]], [SFp[aa,2]-SFp[aa,1]]], linestyle='', color=self.col[aa], marker='', zorder=1, lw=1.)
                    if msize[aa]>0:
                        self.axes['ax1'].scatter(age[aa], SFp[aa,1], marker='.', color=self.col[aa], edgecolor='k', s=msize[aa], zorder=1)
                else:
                    self.axes['ax1'].errorbar(age[aa], 10**SFp[aa,1], xerr=[[delTl[aa]/1e9], [delTu[aa]/1e9]], \
                        yerr=[[10**SFp[aa,1]-10**SFp[aa,0]], [10**SFp[aa,2]-10**SFp[aa,1]]], linestyle='', color=self.col[aa], marker='.', zorder=1, lw=1.)
                    if msize[aa]>0:
                        self.axes['ax1'].scatter(age[aa], 10**SFp[aa,1], marker='.', color=self.col[aa], edgecolor='k', s=msize[aa], zorder=1)

        #try:
        if False:
            f_rejuv,t_quench,t_rejuv = check_rejuv(age,SFp[:,:],ACp[:,:],SFMS_50)
        else:
            if verbose:
                MB.logger.warning('Failed to call rejuvenation module.')
            self.f_rejuv,self.t_quench,self.t_rejuv = 0,0,0

        #############
        # Get SFMS in log10;
        #############
        if f_SFMS:
            self.add_sfms(age, 10**ACp[:,1])

        #
        # Mass in each bin
        #
        ax2label = ''
        self.axes['ax2'].fill_between(age[conA], ACp[:,0][conA], ACp[:,2][conA], linestyle='-', color='k', alpha=0.5)
        self.axes['ax2'].errorbar(age[conA], ACp[:,1][conA], xerr=[delTl[:][conA]/1e9,delTu[:][conA]/1e9],
            yerr=[ACp[:,1][conA]-ACp[:,0][conA],ACp[:,2][conA]-ACp[:,1][conA]], linestyle='-', color='k', lw=0.5, label=ax2label, zorder=1)

        if f_symbol:
            mtmp = 0
            for ii in range(len(age)):
                aa = len(age) -1 - ii
                self.axes['ax2'].errorbar(age[aa], ACp[aa,1], xerr=[[delTl[aa]/1e9],[delTu[aa]/1e9]],
                    yerr=[[ACp[aa,1]-ACp[aa,0]],[ACp[aa,2]-ACp[aa,1]]], linestyle='-', color=self.col[aa], lw=1, zorder=2)

                mtmp = ACp[aa,1]
                if msize[aa]>0:
                    self.axes['ax2'].scatter(age[aa], ACp[aa,1], marker='.', c=[self.col[aa]], edgecolor='k', s=msize[aa], zorder=2)

        y2min = np.max([lmmin,np.min(ACp[:,0][conA])])
        y2max = np.max(ACp[:,2][conA])+0.05
        if np.abs(y2max-y2min) < 0.2:
            y2min -= 0.2

        #
        # Total Metal
        #
        if not self.skip_zhist:
            self.axes['ax4'].fill_between(age[conA], ZCp[:,0][conA], ZCp[:,2][conA], linestyle='-', color='k', alpha=0.5)
            self.axes['ax4'].errorbar(age[conA], ZCp[:,1][conA], linestyle='-', color='k', lw=0.5, zorder=1)
            
            for ii in range(len(age)):
                aa = len(age) -1 - ii
                if msize[aa]>0:
                    self.axes['ax4'].errorbar(age[aa], ZCp[aa,1], xerr=[[delTl[aa]/1e9],[delTu[aa]/1e9]], yerr=[[ZCp[aa,1]-ZCp[aa,0]],[ZCp[aa,2]-ZCp[aa,1]]], linestyle='-', color=self.col[aa], lw=1, zorder=1)
                    self.axes['ax4'].scatter(age[aa], ZCp[aa,1], marker='.', c=[self.col[aa]], edgecolor='k', s=msize[aa], zorder=2)

        # Attach to MB;
        MB.sfh_tlook = age
        MB.sfh_tlookl= delTl[:][conA]/1e9
        MB.sfh_tlooku= delTu[:][conA]/1e9
        MB.sfh_sfr16 = SFp[:,0]
        MB.sfh_sfr50 = SFp[:,1]
        MB.sfh_sfr84 = SFp[:,2]
        MB.sfh_mfr16 = ACp[:,0]
        MB.sfh_mfr50 = ACp[:,1]
        MB.sfh_mfr84 = ACp[:,2]
        MB.sfh_zfr16 = ZCp[:,0]
        MB.sfh_zfr50 = ZCp[:,1]
        MB.sfh_zfr84 = ZCp[:,2]

        ####
        #
        # percs = [16,50,84]
        # zmc = hdul[1].data['zmc']
        self.ACP = [ACp[0,0], ACp[0,1], ACp[0,2]]
        self.ACp = ACp
        self.ZCP = [ZCp[0,0], ZCp[0,1], ZCp[0,2]]
        self.ZCp = ZCp
        self.ZLP = self.ZCP #[ZLp[0,0], ZLp[0,1], ZLp[0,2]]
        # self.TLW = TTp[0,:]
        # self.TMW = TTp[0,:]
        # self.TAU = TCp[0,:]
        self.TC = TC
        self.TL = TL
        self.SFRs_SED = SFRs_SED
        # self.xSFp = xSFp
        self.SFp = SFp
        self.delT = delT
        self.delTl = delTl
        self.delTu = delTu
        self.hdul = hdul
        self.Txmin = Txmin
        self.Txmax = Txmax
        self.y2min = y2min
        self.y2max = y2max

        # Update axis
        self.update_axis_sfh(f_log_sfh=f_log_sfh, skip_zhist=self.skip_zhist, lsfrl=lsfrl)

        # Write files
        tree_sfh = self.save_files_sfh(tsets_SFR_SED=tsets_SFR_SED, taumodel=False)

        # Attach to self.mb;
        self.mb.sfh_tlook = self.mb.age
        self.mb.sfh_tlookl= delTl[:]/1e9
        self.mb.sfh_tlooku= delTu[:]/1e9
        self.mb.sfh_sfr16 = SFp[:,0]
        self.mb.sfh_sfr50 = SFp[:,1]
        self.mb.sfh_sfr84 = SFp[:,2]
        self.mb.sfh_mfr16 = ACp[:,0]
        self.mb.sfh_mfr50 = ACp[:,1]
        self.mb.sfh_mfr84 = ACp[:,2]
        self.mb.sfh_zfr16 = ZCp[:,0]
        self.mb.sfh_zfr50 = ZCp[:,1]
        self.mb.sfh_zfr84 = ZCp[:,2]

        # Save
        self._save_classic(self.mb.DIR_OUT + 'gsf_sfh_' + self.mb.ID + '.png', dpi=dpi)

        if return_figure:
            return self.axes['fig']

        self.axes['fig'].clear()
        plt.close(self.axes['fig'])

        return tree_sfh
    

    def plot_sfh_tau(self, f_comp=0, flim=0.01, lsfrl=-1, mmax=1000, Txmin=0.08, Txmax=4, lmmin=8.5, fil_path='./FILT/',
        dust_model=0, f_SFMS=False, f_symbol=True, verbose=False, DIR_TMP=None,
        f_log_sfh=True, dpi=250, TMIN=0.0001, tau_lim=0.01, skip_zhist=True, tsets_SFR_SED=[0.001,0.003,0.01,0.03,0.1,0.3], tset_SFR_SED=0.1, return_figure=False,
        f_sfh_yaxis_force=True, plot_each=True, alpha_sfh=0.02):
        '''
        Purpose
        -------
        Star formation history plot.

        Parameters
        ----------
        flim : float
            Lower limit for plotting an age bin.
        lsfrl : float
            Lower limit for SFR, in logMsun/yr
        f_SFMS : bool
            If true, plot SFR of the main sequence of a ginen stellar mass at each lookback time.
        tset_SFR_SED : float
            in Gyr. Time scale over which SFR estimate is averaged.
        '''
        self.mb.logger.info('Computing the posterior star formation history...')
        ###########################
        # Open result file
        ###########################
        self.open_result_file()

        hdul = read_params(self.mb.DIR_OUT, self.mb.ID)
        Asum = 0
        A50 = np.arange(len(self.mb.age), dtype=float)
        for aa in range(len(A50)):
            A50[aa] = 10**hdul[1].data['A'+str(aa)][1]
            Asum += A50[aa]

        ####################
        # For cosmology
        ####################
        self.Tuni = self.mb.cosmo.age(self.zbes).value #, use_flat=True, **cosmo)

        # get delt
        delT, delTl, delTu = self.get_delt(tau_lim=tau_lim)

        ##############################
        # Load Pickle
        ##############################
        try:
            data = read_chain(self.mb.DIR_OUT, self.mb.ID)
            samples = data['chain'][:]
        except Exception:
            msg = 'Could not read the posterior samples (gsf_%s.asdf).'%self.mb.ID
            print_err(msg, exit=False)
            return -1

        ######################
        # Mass-to-Light ratio.
        ######################
        AM = np.zeros((len(self.mb.age), mmax), dtype=float) # Mass in each bin.
        AC = np.zeros((len(self.mb.age), mmax), dtype=float) -99 # Cumulative mass in each bin.
        AL = np.zeros((len(self.mb.age), mmax), dtype=float) # Cumulative light in each bin.
        ZM = np.zeros((len(self.mb.age), mmax), dtype=float) # Z.
        ZC = np.zeros((len(self.mb.age), mmax), dtype=float) -99 # Cumulative Z.
        ZL = np.zeros((len(self.mb.age), mmax), dtype=float) -99 # Light weighted cumulative Z.
        TC = np.zeros((len(self.mb.age), mmax), dtype=float) # Mass weighted T.
        TL = np.zeros((len(self.mb.age), mmax), dtype=float) # Light weighted T.
        ZMM = np.zeros((len(self.mb.age), mmax), dtype=float) # Mass weighted Z.
        ZML= np.zeros((len(self.mb.age), mmax), dtype=float) # Light weighted Z.
        SF = np.zeros((len(self.mb.age), mmax), dtype=float) # SFR
        Av = np.zeros(mmax, dtype=float) # SFR

        ##################
        # Define axis
        ##################
        _ = self.define_axis_sfh(f_log_sfh=f_log_sfh, skip_zhist=self.skip_zhist)

        #####################
        # Get SED based SFR
        #####################
        SFRs_SED = np.zeros((mmax,len(tsets_SFR_SED)),dtype=float)

        # ASDF;
        af = self.mb.af 
        af0 = _read_asdf_tree(self.mb.DIR_TMP + 'spec_all.asdf')
        sedpar = af['ML'] # For M/L
        sedpar0 = af0['ML'] # For mass loss frac.

        ttmin = 0.0001
        deltt = 0.0001
        tt = np.arange(ttmin,self.Tuni+0.5,deltt)
        xSF = np.zeros((len(tt), mmax), dtype=float) # SFR
        ySF = np.zeros((len(tt), mmax), dtype=float) # SFR
        yMS = np.zeros((len(tt), mmax), dtype=float) # MFR
        ySF_each = np.zeros((self.mb.npeak, len(tt), mmax), dtype=float) # SFR
        yMS_each = np.zeros((self.mb.npeak, len(tt), mmax), dtype=float) # MFR
        ZZmc = np.zeros((self.mb.npeak, mmax), dtype=float) 
        TTmc = np.zeros((self.mb.npeak, mmax), dtype=float) # Light-weighted age
        TMmc = np.zeros((self.mb.npeak, mmax), dtype=float) # Mass-weighted age
        TAmc = np.zeros((self.mb.npeak, mmax), dtype=float) # tau

        if Txmin > np.min(tt):
            Txmin = np.min(tt) * 0.8

        mm = 0
        while mm<mmax:
            mtmp = np.random.randint(len(samples))# + Nburn
            if self.mb.has_AVFIX:
                Av_tmp = self.mb.AVFIX
            else:
                try:
                    Av_tmp = samples['AV0'][mtmp]
                except:
                    Av_tmp = samples['AV'][mtmp]

            _AA_sum = 0
            _AM_sum = 0
            for aa in range(self.mb.npeak):

                if aa == 0 or self.mb.ZEVOL:
                    try:
                        ZZtmp = samples['Z%d'%aa][mtmp]
                    except:
                        ZZtmp = self.mb.ZFIX

                AAtmp = samples['A%d'%aa][mtmp]
                ltautmp = samples['TAU%d'%aa][mtmp]
                lagetmp = samples['AGE%d'%aa][mtmp]

                nZtmp,nttmp,natmp = self.mb.bfnc.Z2NZ(ZZtmp, ltautmp, lagetmp)
                mslist = sedpar['ML_'+str(nZtmp)+'_'+str(nttmp)][natmp]

                _AA_sum += 10**AAtmp 
                _AM_sum += 10**AAtmp * mslist

                ZZmc[aa,mm] = ZZtmp
                TAmc[aa,mm] = lagetmp * 10**AAtmp
                TMmc[aa,mm] = lagetmp * 10**AAtmp * mslist
                TTmc[aa,mm] = ltautmp

                xSF[:,mm], ySF_each[aa,:,mm], yMS_each[aa,:,mm] = PLOT.sfr_tau(10**lagetmp, 10**ltautmp, ZZtmp, sfh=self.mb.SFH_FORM, tt=tt, Mtot=10**AAtmp*mslist)
                ySF[:,mm] += ySF_each[aa,:,mm]
                yMS[:,mm] += yMS_each[aa,:,mm]

                # SFR from SED. This will be converted in log later;
                for t in range(len(tsets_SFR_SED)):
                    con_sfr = (tt<tsets_SFR_SED[t])
                    if len(ySF_each[aa,:,mm][con_sfr])>0:
                        SFRs_SED[mm,t] += np.nanmean(ySF_each[aa,:,mm][con_sfr])

            # Devide; normalise every component, not only the last one.
            TAmc[:,mm] /= _AA_sum
            TMmc[:,mm] /= _AM_sum

            # 
            Av[mm] = Av_tmp
            if plot_each:
                self.axes['ax1'].plot(xSF[:,mm], np.log10(ySF[:,mm]), linestyle='-', color='k', alpha=alpha_sfh, zorder=-1, lw=0.5)
                self.axes['ax2'].plot(xSF[:,mm], np.log10(yMS[:,mm]), linestyle='-', color='k', alpha=alpha_sfh, zorder=-1, lw=0.5)

            # Convert SFRs_SED to log
            for t in range(len(tsets_SFR_SED)):
                if SFRs_SED[mm,t] > 0:
                    SFRs_SED[mm,t] = np.log10(SFRs_SED[mm,t]/self.mb.npeak)
                else:
                    SFRs_SED[mm,t] = -99

            printProgressBar(mm+1, mmax, prefix = 'Posterior SFH', suffix = '', length = 40)
            mm += 1


        self.Avtmp = np.percentile(Av[:],[16,50,84])

        #############
        # Plot
        #############

        #
        # SFH and MFH
        #
        xSFp = np.zeros((len(tt),3), dtype=float)
        ySFp = np.zeros((len(tt),3), dtype=float)
        yMSp = np.zeros((len(tt),3), dtype=float)
        ySFp_each = np.zeros((self.mb.npeak, len(tt), 3), dtype=float)
        yMSp_each = np.zeros((self.mb.npeak, len(tt), 3), dtype=float)
        for ii in range(len(tt)):
            xSFp[ii,:] = np.percentile(xSF[ii,:], [16,50,84])
            ySFp[ii,:] = np.percentile(ySF[ii,:], [16,50,84])
            yMSp[ii,:] = np.percentile(yMS[ii,:], [16,50,84])
            for aa in range(self.mb.npeak):
                ySFp_each[aa,ii,:] = np.percentile(ySF_each[aa,ii,:], [16,50,84])
                yMSp_each[aa,ii,:] = np.percentile(yMS_each[aa,ii,:], [16,50,84])

        msize = np.zeros(len(self.mb.age), dtype=float)
        for aa in range(len(self.mb.age)):
            if A50[aa]/Asum>flim: # if >1%
                msize[aa] = 200 * A50[aa]/Asum

        for aa in range(self.mb.npeak):
            self.axes['ax1'].plot(xSFp[:,1], np.log10(ySFp_each[aa,:,1]), linestyle='-', color=self.col[aa], alpha=1., zorder=-1, lw=0.5)
            self.axes['ax2'].plot(xSFp[:,1], np.log10(yMSp_each[aa,:,1]), linestyle='-', color=self.col[aa], alpha=1., zorder=-1, lw=0.5)

        self.axes['ax1'].plot(xSFp[:,1], np.log10(ySFp[:,1]), linestyle='-', color='k', alpha=1., zorder=-1, lw=0.5)
        self.axes['ax2'].plot(xSFp[:,1], np.log10(yMSp[:,1]), linestyle='-', color='k', alpha=1., zorder=-1, lw=0.5)

        ACp = np.zeros((len(tt),3),float)
        SFp = np.zeros((len(tt),3),float)
        ACp[:] = np.log10(yMSp[:,:])
        SFp[:] = np.log10(ySFp[:,:])

        conA = ()
        if f_log_sfh:
            self.axes['ax1'].fill_between(xSFp[:,1][conA], SFp[:,0][conA], SFp[:,2][conA], linestyle='-', color='k', alpha=0.5, zorder=-1)
            self.axes['ax1'].errorbar(xSFp[:,1], SFp[:,1], linestyle='-', color='k', marker='', zorder=-1, lw=.5)
            self.axes['ax2'].fill_between(xSFp[:,1][conA], ACp[:,0][conA], ACp[:,2][conA], linestyle='-', color='k', alpha=0.5, zorder=-1)
            self.axes['ax2'].errorbar(xSFp[:,1], ACp[:,1], linestyle='-', color='k', marker='', zorder=-1, lw=.5)
        else:
            self.axes['ax1'].fill_between(xSFp[:,1][conA], 10**SFp[:,0][conA], 10**SFp[:,2][conA], linestyle='-', color='k', alpha=0.5, zorder=-1)
            self.axes['ax1'].errorbar(xSFp[:,1], 10**SFp[:,1], linestyle='-', color='k', marker='', zorder=-1, lw=.5)
            self.axes['ax2'].fill_between(xSFp[:,1][conA], 10**ACp[:,0][conA], 10**ACp[:,2][conA], linestyle='-', color='k', alpha=0.5, zorder=-1)
            self.axes['ax2'].errorbar(xSFp[:,1], 10**ACp[:,1], linestyle='-', color='k', marker='', zorder=-1, lw=.5)

        if False:
            f_rejuv,t_quench,t_rejuv = check_rejuv(age,SFp[:,:],ACp[:,:],SFMS_50)
        else:
            if verbose:
                self.mb.logger.warning('Failed to call rejuvenation module.')
            self.f_rejuv,self.t_quench,self.t_rejuv = 0,0,0

        #############
        # Get SFMS in log10;
        #############
        if f_SFMS:
            self.add_sfms(tt, 10**ACp[:,1])

        # Plot limit;
        y2min = np.nanmax([lmmin,np.min(np.log10(yMSp[:,1]))])
        y2max = np.nanmax(np.log10(yMSp[:,1]))+0.05
        if np.abs(y2max-y2min) < 0.2:
            y2min -= 0.2

        # Total Metal
        ZCp = np.zeros((self.mb.npeak,3),float)
        TCp = np.zeros((self.mb.npeak,3),float) # Tau
        TMp = np.zeros((self.mb.npeak,3),float) # Mass weighted age
        TTp = np.zeros((self.mb.npeak,3),float) # Light weighted age
        for aa in range(len(self.mb.age)):
            if A50[aa]/Asum>flim: # if >1%
                msize[aa] = 200 * A50[aa]/Asum
            ZCp[aa,:] = np.percentile(ZZmc[aa,:], [16,50,84])
            TCp[aa,:] = np.percentile(TTmc[aa,:], [16,50,84])
            TMp[aa,:] = np.percentile(TMmc[aa,:], [16,50,84])
            TTp[aa,:] = np.percentile(TAmc[aa,:], [16,50,84])

        if not self.skip_zhist:
            self.axes['ax4'].fill_between(self.mb.age[conA], ZCp[:,0][conA], ZCp[:,2][conA], linestyle='-', color='k', alpha=0.5)
            self.axes['ax4'].errorbar(self.mb.age[conA], ZCp[:,1][conA], linestyle='-', color='k', lw=0.5, zorder=1)
            
            for ii in range(len(self.mb.age)):
                aa = len(self.mb.age) -1 - ii
                if msize[aa]>0:
                    self.axes['ax4'].errorbar(self.mb.age[aa], ZCp[aa,1], xerr=[[delTl[aa]/1e9],[delTu[aa]/1e9]], yerr=[[ZCp[aa,1]-ZCp[aa,0]],[ZCp[aa,2]-ZCp[aa,1]]], linestyle='-', color=self.col[aa], lw=1, zorder=1)
                    self.axes['ax4'].scatter(self.mb.age[aa], ZCp[aa,1], marker='.', c=[self.col[aa]], edgecolor='k', s=msize[aa], zorder=2)

        #
        # percs = [16,50,84]
        # zmc = hdul[1].data['zmc']
        self.ACP = [ACp[0,0], ACp[0,1], ACp[0,2]]
        self.ACp = ACp
        self.ZCP = [ZCp[0,0], ZCp[0,1], ZCp[0,2]]
        self.ZCp = ZCp
        self.ZLP = self.ZCP #[ZLp[0,0], ZLp[0,1], ZLp[0,2]]
        # self.TLW = TTp[0,:]
        # self.TMW = TTp[0,:]
        # self.TAU = TCp[0,:]
        # Weighted ages summed over components (TAmc is A-weighted, TMmc mass-weighted, both normalised above).
        # With NPEAK=1 both equal the age of the single component.
        self.TC = np.sum(TMmc, axis=0, keepdims=True) # Mass-weighted age
        self.TL = np.sum(TAmc, axis=0, keepdims=True) # Light-weighted age
        self.TAU = TTmc[:,:] # Tau
        self.SFRs_SED = SFRs_SED
        self.xSFp = xSFp
        self.SFp = SFp
        self.delT = delT
        self.delTl = delTl
        self.delTu = delTu
        self.hdul = hdul
        self.Txmin = Txmin
        self.Txmax = Txmax
        self.y2min = y2min
        self.y2max = y2max

        # Update axis
        self.update_axis_sfh(f_log_sfh=f_log_sfh, skip_zhist=self.skip_zhist, lsfrl=lsfrl, taumodel=True)

        # Write files
        tree_sfh = self.save_files_sfh(tsets_SFR_SED=tsets_SFR_SED, taumodel=True)

        # Attach to self.mb;
        self.mb.sfh_tlook = self.mb.age
        self.mb.sfh_tlookl= delTl[:]/1e9
        self.mb.sfh_tlooku= delTu[:]/1e9
        self.mb.sfh_sfr16 = SFp[:,0]
        self.mb.sfh_sfr50 = SFp[:,1]
        self.mb.sfh_sfr84 = SFp[:,2]
        self.mb.sfh_mfr16 = ACp[:,0]
        self.mb.sfh_mfr50 = ACp[:,1]
        self.mb.sfh_mfr84 = ACp[:,2]
        self.mb.sfh_zfr16 = ZCp[:,0]
        self.mb.sfh_zfr50 = ZCp[:,1]
        self.mb.sfh_zfr84 = ZCp[:,2]

        # Save
        self._save_classic(self.mb.DIR_OUT + 'gsf_sfh_' + self.mb.ID + '.png', dpi=dpi)

        if return_figure:
            return self.axes['fig']

        self.axes['fig'].clear()
        plt.close(self.axes['fig'])

        return tree_sfh
    

    def open_result_file(self):
        ''''''
        hdul = read_params(self.mb.DIR_OUT, self.mb.ID)
        try:
            self.zbes = hdul[0].header['zmc']
        except:
            self.zbes = hdul[0].header['z']
        try:
            self.RA   = hdul[0].header['RA']
            self.DEC  = hdul[0].header['DEC']
        except:
            self.RA  = 0
            self.DEC = 0
        try:
            self.SN = hdul[0].header['SN']
        except:
            ###########################
            # Get SN of Spectra
            ###########################
            file = os.path.join(self.mb.DIR_TMP, 'spec_obs_' + self.mb.ID + '.cat')
            fds  = np.loadtxt(file, comments='#')
            nrs  = fds[:,0]
            lams = fds[:,1]
            fsp  = fds[:,2]
            esp  = fds[:,3]

            consp = (nrs<10000) & (lams/(1.+self.zbes)>3600) & (lams/(1.+self.zbes)<4200)
            if np.sum(consp) > 10:
                self.SN = np.median((fsp/esp)[consp])
            else:
                self.SN = 1
        return 
    

    def save_files_sfh(self, tsets_SFR_SED=[], taumodel=False):
        ''''''
        #
        # Brief Summary
        #
        # Writing SED param in a fits file;
        # Header
        prihdr = fits.Header()
        prihdr['ID'] = self.mb.ID
        prihdr['z'] = self.zbes
        prihdr['RA'] = self.RA
        prihdr['DEC'] = self.DEC
        # Add rejuv properties;
        prihdr['f_rejuv'] = self.f_rejuv
        prihdr['t_quen'] = self.t_quench
        prihdr['t_rejuv'] = self.t_rejuv
        # SFR
        # prihdr['tset_SFR'] = tset_SFR_SED
        prihdr['tsets_SFR'] = ','.join(['%s'%s for s in tsets_SFR_SED])
        # Version;
        import gsf
        prihdr['version'] = gsf.__version__

        percs = [16,50,84]
        zmc = self.hdul[1].data['zmc']

        # Age and tau;
        if taumodel:
            # TMW = TLW
            con = (~np.isnan(self.TL[0,:]))
            TLW = [np.percentile(self.TL[0,:][con],16), np.percentile(self.TL[0,:][con],50), np.percentile(self.TL[0,:][con],84)]
            con = (~np.isnan(self.TC[0,:]))
            TMW = [np.percentile(self.TC[0,:][con],16), np.percentile(self.TC[0,:][con],50), np.percentile(self.TC[0,:][con],84)]
        else:
            con = (~np.isnan(self.TL[0,:]))
            TLW = [np.percentile(self.TL[0,:][con],16), np.percentile(self.TL[0,:][con],50), np.percentile(self.TL[0,:][con],84)]
            con = (~np.isnan(self.TC[0,:]))
            TMW = [np.percentile(self.TC[0,:][con],16), np.percentile(self.TC[0,:][con],50), np.percentile(self.TC[0,:][con],84)]

        for ii in range(len(percs)):
            prihdr['zmc_%d'%percs[ii]] = ('%.3f'%zmc[ii],'redshift')
        for ii in range(len(percs)):
            prihdr['HIERARCH Mstel_%d'%percs[ii]] = ('%.3f'%self.ACP[ii], 'Stellar mass, logMsun')
        for t in range(len(tsets_SFR_SED)):
            SFR_SED_med_tmp = np.nanpercentile(self.SFRs_SED[:,t],[16,50,84])
            for ii in range(len(percs)):
                prihdr['HIERARCH SFR_%dMyr_%d'%(tsets_SFR_SED[t]*1e3, percs[ii])] = ('%.3f'%SFR_SED_med_tmp[ii], 'SFR, logMsun/yr')
        for ii in range(len(percs)):
            prihdr['HIERARCH Z_MW_%d'%percs[ii]] = ('%.3f'%self.ZCP[ii], 'Mass-weighted metallicity, logZsun')
        for ii in range(len(percs)):
            prihdr['HIERARCH Z_LW_%d'%percs[ii]] = ('%.3f'%self.ZLP[ii], 'Light-weighted metallicity, logZsun')
        for ii in range(len(percs)):
            prihdr['HIERARCH T_MW_%d'%percs[ii]] = ('%.3f'%TMW[ii], 'Mass-weighted age, logGyr')
        for ii in range(len(percs)):
            prihdr['HIERARCH T_LW_%d'%percs[ii]] = ('%.3f'%TLW[ii], 'Light-weighted age, logGyr')
        for ii in range(len(percs)):
            prihdr['AV0_%d'%percs[ii]] = ('%.3f'%self.Avtmp[ii], 'Dust attenuation, mag')
        if taumodel:
            _taus = [np.percentile(self.TAU[0,:][con],16), np.percentile(self.TAU[0,:][con],50), np.percentile(self.TAU[0,:][con],84)]
            for ii in range(len(percs)):
                prihdr['HIERARCH TAU_%d'%percs[ii]] = ('%.3f'%_taus[ii], 'Tau, logGyr')
        prihdu = fits.PrimaryHDU(header=prihdr)

        # For SFH plot;
        # The SFR/Mstel arrays are given on the age bins, or on the fine lookback-time grid (xSFp) for tau models.
        if taumodel:
            time, time_l, time_u = self.xSFp[:,1], self.xSFp[:,0], self.xSFp[:,2]
        else:
            time = self.mb.age[:]
            time_l = self.mb.age[:]-self.delTl[:]/1e9
            time_u = self.mb.age[:]+self.delTu[:]/1e9
        col02 = []
        col50 = fits.Column(name='time', format='E', unit='Gyr', array=time)
        col02.append(col50)
        col50 = fits.Column(name='time_l', format='E', unit='Gyr', array=time_l)
        col02.append(col50)
        col50 = fits.Column(name='time_u', format='E', unit='Gyr', array=time_u)
        col02.append(col50)
        col50 = fits.Column(name='SFR16', format='E', unit='logMsun/yr', array=self.SFp[:,0])
        col02.append(col50)
        col50 = fits.Column(name='SFR50', format='E', unit='logMsun/yr', array=self.SFp[:,1])
        col02.append(col50)
        col50 = fits.Column(name='SFR84', format='E', unit='logMsun/yr', array=self.SFp[:,2])
        col02.append(col50)
        col50 = fits.Column(name='Mstel16', format='E', unit='logMsun', array=self.ACp[:,0])
        col02.append(col50)
        col50 = fits.Column(name='Mstel50', format='E', unit='logMsun', array=self.ACp[:,1])
        col02.append(col50)
        col50 = fits.Column(name='Mstel84', format='E', unit='logMsun', array=self.ACp[:,2])
        col02.append(col50)
        if not taumodel:
            # For tau models Z is per component (not per time step); it is kept in the header and the ASDF file.
            col50 = fits.Column(name='Z16', format='E', unit='logZsun', array=self.ZCp[:,0])
            col02.append(col50)
            col50 = fits.Column(name='Z50', format='E', unit='logZsun', array=self.ZCp[:,1])
            col02.append(col50)
            col50 = fits.Column(name='Z84', format='E', unit='logZsun', array=self.ZCp[:,2])
            col02.append(col50)
        
        colms = fits.ColDefs(col02)
        dathdu = fits.BinTableHDU.from_columns(colms)
        hdu = fits.HDUList([prihdu, dathdu])
        file_sfh = self.mb.DIR_OUT + 'SFH_' + self.mb.ID + '.fits'
        hdu.writeto(file_sfh, overwrite=True)

        # ASDF;
        tree_sfh = {}
        tree_sfh['header'] = {}
        tree_sfh['sfh'] = {}

        # Dump physical parameters;
        for key in prihdu.header:
            if key not in tree_sfh:
                if key.split('_')[0] == 'SFR':
                    tree_sfh['header'].update({'%s'%key: 10**float(prihdu.header[key]) * u.solMass / u.yr})
                elif key.split('_')[0] == 'Mstel':
                    tree_sfh['header'].update({'%s'%key: 10**float(prihdu.header[key]) * u.solMass})
                elif key.split('_')[0] == 'T':
                    tree_sfh['header'].update({'%s'%key: 10**float(prihdu.header[key]) * u.Gyr})
                elif key.split('_')[0] == 'AV0':
                    tree_sfh['header'].update({'%s'%key: float(prihdu.header[key]) * u.mag})
                else:
                    tree_sfh['header'].update({'%s'%key: prihdu.header[key]})

        # Mask values when age>age_uni;
        if not taumodel:
            mask_age = self.mb.age > self.Tuni
            for arr in [self.SFp, self.ACp, self.ZCp]:
                arr[mask_age,:] = np.nan
        else:
            mask_age = self.xSFp[:,1] > self.Tuni
            arrays = [self.SFp[:,0],self.SFp[:,1],self.SFp[:,2],self.ACp[:,0],self.ACp[:,1],self.ACp[:,2]]#
            for arr in arrays:
                arr[mask_age] = np.nan

        tree_sfh['sfh'].update({'time': time * u.Gyr})
        tree_sfh['sfh'].update({'time_l': time_l * u.Gyr})
        tree_sfh['sfh'].update({'time_u': time_u * u.Gyr})
        tree_sfh['sfh'].update({'SFR16': 10**self.SFp[:,0] * u.Msun / u.yr})
        tree_sfh['sfh'].update({'SFR50': 10**self.SFp[:,1] * u.Msun / u.yr})
        tree_sfh['sfh'].update({'SFR84': 10**self.SFp[:,2] * u.Msun / u.yr})
        tree_sfh['sfh'].update({'Mstel16': 10**self.ACp[:,0] * u.Msun})
        tree_sfh['sfh'].update({'Mstel50': 10**self.ACp[:,1] * u.Msun})
        tree_sfh['sfh'].update({'Mstel84': 10**self.ACp[:,2] * u.Msun})
        tree_sfh['sfh'].update({'logZ16': self.ZCp[:,0]})
        tree_sfh['sfh'].update({'logZ50': self.ZCp[:,1]})
        tree_sfh['sfh'].update({'logZ84': self.ZCp[:,2]})

        af = asdf.AsdfFile(tree_sfh)
        af.write_to(os.path.join(self.mb.DIR_OUT, 'gsf_sfh_%s.asdf'%(self.mb.ID)), all_array_compression='zlib')

        # Attach to self.mb;
        conA = ()
        self.mb.sfh_tlook = self.mb.age
        self.mb.sfh_tlookl= self.delTl[:][conA]/1e9
        self.mb.sfh_tlooku= self.delTu[:][conA]/1e9
        self.mb.sfh_sfr16 = self.SFp[:,0]
        self.mb.sfh_sfr50 = self.SFp[:,1]
        self.mb.sfh_sfr84 = self.SFp[:,2]
        self.mb.sfh_mfr16 = self.ACp[:,0]
        self.mb.sfh_mfr50 = self.ACp[:,1]
        self.mb.sfh_mfr84 = self.ACp[:,2]
        self.mb.sfh_zfr16 = self.ZCp[:,0]
        self.mb.sfh_zfr50 = self.ZCp[:,1]
        self.mb.sfh_zfr84 = self.ZCp[:,2]

        return tree_sfh


    def define_axis_sed(self, f_grsm=False, f_dust=False, f_plot_filter=True):
        """"""
        self.axes = {'ax1':None, 'ax2t':None, 'ax3t':None, 'axes':None}
        if f_grsm or f_dust:
            fig = plt.figure(figsize=(7.,3.2))
            fig.subplots_adjust(top=0.98, bottom=0.16, left=0.1, right=0.99, hspace=0.15, wspace=0.25)
            self.axes['ax1'] = fig.add_subplot(111)
            xsize = 0.29
            ysize = 0.25
            if f_grsm:
                self.axes['ax2t'] = self.axes['ax1'].inset_axes((1-xsize-0.01,1-ysize-0.01,xsize,ysize))
            if self.mb.f_dust:
                self.axes['ax3t'] = self.axes['ax1'].inset_axes((0.7,.35,.28,.25))
            self.f_plot_resid = False
            self.mb.logger.debug('Grism data. f_plot_resid is turned off.')
        else:
            if self.f_plot_resid:
                fig_mosaic = """
                AAAA
                AAAA
                BBBB
                """
                fig,axes = plt.subplot_mosaic(mosaic=fig_mosaic, figsize=(5.5,4.))
                fig.subplots_adjust(top=0.98, bottom=0.16, left=0.08, right=0.99, hspace=0.15, wspace=0.25)
                self.axes['ax1'] = axes['A']
                self.axes['axes'] = axes
            else:
                if f_plot_filter:
                    fig = plt.figure(figsize=(5.5,2.))
                else:
                    fig = plt.figure(figsize=(5.5,1.8))
                fig.subplots_adjust(top=0.98, bottom=0.16, left=0.08, right=0.99, hspace=0.15, wspace=0.25)
                self.axes['ax1'] = fig.add_subplot(111)

        self.axes['fig'] = fig
        return self.axes
    

    def _save_classic(self, path, dpi=None):
        '''Save the classic SED/SFH figure, unless the summary figures (gsf.plot_summary) replace it.

        run_gsf_all sets `plot_style` ('summary' by default); then the summary figures are drawn from
        gsf_<ID>.asdf under the same file names, and saving the classic one here would be wasted time.
        '''
        if getattr(self.mb, 'plot_style', 'classic') == 'classic':
            self.axes['fig'].savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)

    def get_rf_sed(self, x1_tot, ytmp, ytmp_nl, ytmp_noatn, scale, d_scale, Cmznu,
                   lam_b=1300, lam_r=3000, wl_Luv_min=1300, wl_Luv_max=3000,):
        """"""
        MB = self.mb
        zmc = self.zbes
        DL = self.DL #MB.cosmo.luminosity_distance(zmc).value * self.mb.Mpc_cm # Luminositydistance in cm
        DL10 = self.mb.Mpc_cm/1e6 * 10 # 10pc in cm

        # Called once per posterior sample on the same wavelength grid: the arrays that depend only on the
        # grid are made once, and everything is restricted to the rest-frame range that the quantities below
        # use (UV, and the rest-frame filters, with a few pixels of margin); the results are the same.
        key = (id(x1_tot), len(x1_tot), float(zmc), float(d_scale), id(getattr(MB, 'band_rf', None)))
        pc = getattr(self, '_rf_sed_cache', None)
        if pc is None or pc['key'] != key or pc['x'] is not x1_tot:
            lam_rf_full = x1_tot / (1. + zmc)
            sl = slice(0, len(x1_tot))
            if len(x1_tot) > 1 and np.all(np.diff(x1_tot) > 0):
                lo = min(1250., 1500., wl_Luv_min, lam_b)
                hi = max(1650., 2800., wl_Luv_max, lam_r)
                for f in getattr(MB, 'filts_rf', []):
                    lf = np.asarray(MB.band_rf['%s_lam'%f], dtype=float)
                    lo, hi = min(lo, np.min(lf)), max(hi, np.max(lf))
                i0 = max(int(np.searchsorted(lam_rf_full, lo)) - 3, 0)
                i1 = min(int(np.searchsorted(lam_rf_full, hi)) + 3, len(x1_tot))
                sl = slice(i0, i1)
            xs = x1_tot[sl]
            pc = {'key': key, 'x': x1_tot, 'sl': sl, 'xs': xs, 'lrf': xs / (1. + zmc),
                  'conv': c / np.square(xs) / d_scale}
            self._rf_sed_cache = pc
        sl, xs, lrf, conv = pc['sl'], pc['xs'], pc['lrf'], pc['conv']
        y, y_nl, y_noatn = ytmp[sl], ytmp_nl[sl], ytmp_noatn[sl]
        fnu_obs = y / conv

        # Get FUV flux density at 10pc;
        _Fuv = get_Fuv(lrf, fnu_obs * (DL**2/(1.+zmc)) / (DL10**2), lmin=1250, lmax=1650)
        _Fuv2800 = get_Fuv(lrf, fnu_obs * (4*np.pi*DL**2/(1.+zmc))*Cmznu, lmin=1500, lmax=2800)
        _Lir = 0

        fnu_tmp = flamtonu(xs, y*scale, m0set=-48.6, m0=-48.6)
        fnu_nl_tmp = flamtonu(xs, y_nl*scale, m0set=-48.6, m0=-48.6)
        _Luv1600 = get_Fuv(lrf, fnu_tmp / (1+zmc) * (4 * np.pi * DL**2), lmin=wl_Luv_min, lmax=wl_Luv_max)
        _Luv1600_nl = get_Fuv(lrf, fnu_nl_tmp / (1+zmc) * (4 * np.pi * DL**2), lmin=wl_Luv_min, lmax=wl_Luv_max)

        fnu_noatn_tmp = flamtonu(xs, y_noatn*scale, m0set=-48.6, m0=-48.6)
        _Luv1600_noatn = get_Fuv(lrf, fnu_noatn_tmp / (1+zmc) * (4 * np.pi * DL**2), lmin=wl_Luv_min, lmax=wl_Luv_max)
        _betas = get_uvbeta(xs, y, zmc, lam_blue=lam_b, lam_red=lam_r)

        # Get RF Color;
        indb = [0,1,2,4]
        indr = [2,2,3,3]
        _UVJ = np.zeros(len(indr), float)
        _,fconv = filconv_fast(MB.filts_rf, MB.band_rf, lrf, fnu_obs)
        for ii in range(len(indr)):
            if fconv[indb[ii]]>0 and fconv[indr[ii]]>0:
                _UVJ[ii] = -2.5*np.log10(fconv[indb[ii]]/fconv[indr[ii]])
            else:
                _UVJ[ii] = np.nan
        return _Fuv, _Fuv2800, _Lir, _Luv1600, _Luv1600_nl, _Luv1600_noatn, _betas, _UVJ


    def plot_flux_excess(self, d_scale, col_ex='lawngreen'):
        """"""
        f_exclude = False
        x_ex = []
        fy_ex = []
        ex_ex = []
        ey_ex = []
        if 'bb_obs_removed' in self.mb.data:
            # Currently, this file is made after FILTER_SKIP;
            x_ex, fy_ex, ey_ex, ex_ex = self.mb.data['bb_obs_removed']['x'], self.mb.data['bb_obs_removed']['fy'], self.mb.data['bb_obs_removed']['ey'], self.mb.data['bb_obs_removed']['ex']
            self.axes['ax1'].errorbar(
                x_ex, fy_ex * c / np.square(x_ex) /d_scale,
                xerr=ex_ex, yerr=ey_ex*c/np.square(x_ex)/d_scale, color='k', linestyle='', linewidth=0.5, zorder=5
                )
            self.axes['ax1'].scatter(
                x_ex, fy_ex * c / np.square(x_ex) /d_scale, marker='s', color=col_ex, edgecolor='k', zorder=5, s=30
                )
            f_exclude = True
        self.mb.dict['x_ex'] = x_ex
        self.mb.dict['fy_ex'] = fy_ex
        self.mb.dict['ey_ex'] = ey_ex
        self.mb.dict['ex_ex'] = ex_ex
        return f_exclude


    def write_files_sed(self, zbes, ndim_eff, scale, d_scale, percs=[16,50,84], nstep_plot=0, 
                        wl_Luv_min=1300, wl_Luv_max=3000, SNlim=2, wave_spec_max=None, 
                        col_dat='r', col_dia='b',
                        show_noattn=False, f_fancyplot=False, f_fill=False,
                        f_chind=False, f_exclude=False, f_plot_filter=False, f_label=True,
                        verbose=False, taumodel=False, line_fluxes={}, line_fluxes_noatn={}):
        """"""
        age  = self.mb.age
        nage = self.mb.nage # is this true to tau model too??

        # model params:
        ytmp, ytmp_nl, ytmp_noatn, x1_tot = self.dict_model['ytmp'], self.dict_model['ytmp_nl'], self.dict_model['ytmp_noatn'], self.dict_model['x1_tot']
        xm_tmp, ytmp_each, ysump = self.dict_model['xm_tmp'], self.dict_model['ytmp_each'], self.dict_model['ysump']
        x0, f_50_comp = self.dict_model['x0'], self.dict_model['f_50_comp']
        ysum = self.dict_model['ysum']
        Fuv, Fuv2800, Lir, Luv1600, Luv1600_nl, Luv1600_noatn, betas, UVJ = self.dict_model['Fuv'], self.dict_model['Fuv2800'], self.dict_model['Lir'], self.dict_model['Luv1600'], self.dict_model['Luv1600_nl'], self.dict_model['Luv1600_noatn'], self.dict_model['betas'], self.dict_model['UVJ']
        AVs = self.dict_model['AVs']
        nbeta_obs, beta_obs_percs = self.dict_model['nbeta_obs'], self.dict_model['beta_obs_percs']
        MD50, TD50 = self.dict_model['MD50'], self.dict_model['TD50']

        # data params:
        wht3, ey = self.mb.dict['wht3'], self.mb.dict['ey']
        x1min, x1max, ymax = self.mb.dict['x1min'], self.mb.dict['x1max'], self.mb.dict['ymax']
        
        #
        # Plot Median SED;
        #
        # All percentiles in one call (one partial sort; same values as separate calls).
        ytmp16, ytmp50, ytmp84 = nanpercentile_fast(ytmp[:,:], [16, 50, 84], axis=0)
        ytmps_nl = list(nanpercentile_fast(ytmp_nl[:,:], percs, axis=0))
        ytmps_noatn = list(nanpercentile_fast(ytmp_noatn[:,:], percs, axis=0))
        
        if self.mb.f_dust:
            ytmp_dust, ytmp_dust_full, x1_dust_full, model_tot = self.dict_model['ytmp_dust'], self.dict_model['ytmp_dust_full'], self.dict_model['x1_dust_full'], self.dict_model['model_tot']
            ytmp_dust50 = nanpercentile_fast(ytmp_dust[:,:],50, axis=0)
            ytmp_dust50_full = nanpercentile_fast(ytmp_dust_full[:,:], 50, axis=0)
            ytmps_dust_full = list(nanpercentile_fast(ytmp_dust_full[:,:], percs, axis=0))

        #if not f_fill:
        self.axes['ax1'].fill_between(x1_tot[::nstep_plot], ytmp16[::nstep_plot], ytmp84[::nstep_plot], ls='-', lw=.5, color='gray', zorder=-2, alpha=0.5)
        self.axes['ax1'].plot(x1_tot[::nstep_plot], ytmp50[::nstep_plot], '-', lw=.5, color='gray', zorder=-1, alpha=1.)

        if show_noattn:#True:#
            # self.axes['ax1'].plot(x1_tot[::nstep_plot], ytmps_nl[1][::nstep_plot], '--', lw=.5, color='yellow', zorder=-1, alpha=1.)
            self.axes['ax1'].plot(x1_tot[::nstep_plot], ytmps_noatn[1][::nstep_plot], '--', lw=.5, color='cyan', zorder=-1, alpha=1.)

        # For grism;
        if self.f_grsm:
            LSF = get_LSF(self.mb.inputs, self.mb.DIR_EXTR, self.mb.ID, x1_tot[:]/(1.+zbes), c=3e18)
            try:
                spec_grsm16 = convolve(ytmp16[:], LSF, boundary='extend')
                spec_grsm50 = convolve(ytmp50[:], LSF, boundary='extend')
                spec_grsm84 = convolve(ytmp84[:], LSF, boundary='extend')
            except:
                spec_grsm16 = ytmp16[:]
                spec_grsm50 = ytmp50[:]
                spec_grsm84 = ytmp84[:]

            self.axes['ax2t'].plot(x1_tot[:], ytmp50, '-', lw=0.5, color='gray', zorder=3., alpha=1.0)

        # Attach the data point in MB;
        self.mb.sed_wave_obs = self.mb.dict['xbb']
        self.mb.sed_flux_obs = self.mb.dict['fybb'] * c / np.square(self.mb.dict['xbb']) /d_scale
        self.mb.sed_eflux_obs = self.mb.dict['eybb'] * c / np.square(self.mb.dict['xbb']) /d_scale
        # Attach the best SED to MB;
        self.mb.sed_wave = x1_tot
        self.mb.sed_flux16 = ytmp16
        self.mb.sed_flux50 = ytmp50
        self.mb.sed_flux84 = ytmp84

        if f_fancyplot:
            alp_fancy = 0.5
            #self.axes['ax1'].plot(x1_tot[::nstep_plot], nanpercentile_fast(ytmp[:, ::nstep_plot], 50, axis=0), '-', lw=.5, color='gray', zorder=-1, alpha=1.)
            # ysumtmp = ytmp[0, ::nstep_plot] * 0
            ysumtmp2 = ytmp[:, ::nstep_plot] * 0
            ysumtmp2_prior = ytmp[0, ::nstep_plot] * 0

            for ss in range(len(age)):
                ii = int(len(nage) - ss - 1)
                # !! Take median after summation;
                ysumtmp2[:,:len(xm_tmp)] += ytmp_each[:, ::nstep_plot, ii]
                if f_fill:
                    self.axes['ax1'].fill_between(x1_tot[::nstep_plot], ysumtmp2_prior,  nanpercentile_fast(ysumtmp2[:,:], 50, axis=0), linestyle='None', lw=0., color=self.col[ii], alpha=alp_fancy, zorder=-3)
                else:
                    self.axes['ax1'].plot(x1_tot[::nstep_plot], nanpercentile_fast(ysumtmp2[:, ::nstep_plot], 50, axis=0), linestyle='--', lw=.5, color=self.col[ii], alpha=alp_fancy, zorder=1)
                ysumtmp2_prior[:] = nanpercentile_fast(ysumtmp2[:, :], 50, axis=0)

        elif f_fill:
            self.mb.logger.debug('f_fancyplot is False. f_fill is set to False.')

        # Calculate non-det chi2
        chi2, conw, con_up, chi_nd, nod, fin_chi2, bic, aic = self.show_chi2(self._hdul, ysump, wht3, ndim_eff, SNlim=SNlim, f_chind=f_chind, f_exclude=f_exclude)

        # plot BB model from best template (blue squares)
        lbb, fbb, fbb16, fbb84, ew_label, EW16, EW50, EW84, EW50_er1, EW50_er2, cnt16, cnt50, cnt84, L16, L50, L84 = self.plot_bbmodel_sed(zbes, x1_tot, ytmp16, ytmp50, ytmp84, 
                                                                                                                                           self.mb.filts, self.dfilts, self.mb.DIR_FILT, scale, d_scale, self.DL, self.leng, self.sigma, 
                                                                                                                                           SNlim=SNlim, c=c, col_dat=col_dat, col_dia=col_dia)

        #
        # Save files;
        #
        # Then save full spectrum;
        col00  = []
        col1  = fits.Column(name='wave_model', format='E', unit='AA', array=x1_tot)
        col00.append(col1)
        col2  = fits.Column(name='f_model_16', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmp16[:])
        col00.append(col2)
        col3  = fits.Column(name='f_model_50', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmp50[:])
        col00.append(col3)
        col4  = fits.Column(name='f_model_84', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmp84[:])
        col00.append(col4)
        col2  = fits.Column(name='f_model_noline_16', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmps_nl[0])
        col00.append(col2)
        col3  = fits.Column(name='f_model_noline_50', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmps_nl[1])
        col00.append(col3)
        col4  = fits.Column(name='f_model_noline_84', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmps_nl[2])
        col00.append(col4)
        col2  = fits.Column(name='f_model_noattn_16', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmps_noatn[0])
        col00.append(col2)
        col3  = fits.Column(name='f_model_noattn_50', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmps_noatn[1])
        col00.append(col3)
        col4  = fits.Column(name='f_model_noattn_84', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmps_noatn[2])
        col00.append(col4)

        # Each component
        # Stellar
        col1 = fits.Column(name='wave_model_stel', format='E', unit='AA', array=x0)
        col00.append(col1)
        if not taumodel:
            for aa in range(len(age)):
                col1 = fits.Column(name='f_model_stel_%d'%aa, format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=f_50_comp[aa,:])
                col00.append(col1)
        else:
            col1 = fits.Column(name='f_model_stel', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=f_50_comp[:])
            col00.append(col1)

        if self.mb.f_dust:
            col1 = fits.Column(name='wave_model_dust', format='E', unit='AA', array=x1_dust_full)
            col00.append(col1)
            col1 = fits.Column(name='f_model_dust', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=ytmp_dust50_full)
            col00.append(col1)
            
        # Grism;
        if self.f_grsm:
            col2 = fits.Column(name='f_model_conv_16', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=spec_grsm16)
            col00.append(col2)
            col3 = fits.Column(name='f_model_conv_50', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=spec_grsm50)
            col00.append(col3)
            col4 = fits.Column(name='f_model_conv_84', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=spec_grsm84)
            col00.append(col4)

        # BB for dust
        if self.mb.f_dust:
            xbbd, fybbd, eybbd = self.mb.data['spec_fir_obs']['x'], self.mb.data['spec_fir_obs']['fy'], self.mb.data['spec_fir_obs']['ey']
            _xbb = np.append(self.mb.dict['xbb'],xbbd)
            _fybb = np.append(self.mb.dict['fybb'],fybbd)
            _eybb = np.append(self.mb.dict['eybb'],eybbd)
        else:
            _xbb = self.mb.dict['xbb']
            _fybb = self.mb.dict['fybb']
            _eybb = self.mb.dict['eybb']

        col5  = fits.Column(name='wave_obs', format='E', unit='AA', array=_xbb)
        col00.append(col5)
        col6  = fits.Column(name='f_obs', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=_fybb * c / np.square(_xbb[:]) /d_scale)
        col00.append(col6)
        col7  = fits.Column(name='e_obs', format='E', unit='1e%derg/s/cm2/AA'%(np.log10(scale)), array=_eybb * c / np.square(_xbb[:]) /d_scale)
        col00.append(col7)

        hdr = fits.Header()
        hdr['redshift'] = zbes
        hdr['id'] = self.mb.ID
        hdr['hierarch isochrone'] = self.isochrone
        hdr['library'] = self.library
        hdr['nimf'] = self.mb.nimf
        hdr['scale'] = scale
        hdr['dust model'] = self.mb.dust_model_name
        hdr['ndust model'] = self.mb.dust_model

        # Chi square:
        hdr['chi2'] = chi2
        hdr['hierarch No-of-effective-data-points'] = len(wht3[conw])
        hdr['hierarch No-of-nondetectioin'] = len(ey[con_up])
        try:
            hdr['hierarch Chi2-of-nondetection'] = chi_nd
        except:
            hdr['hierarch Chi2-of-nondetection'] = 0
        hdr['hierarch No-of-params'] = ndim_eff
        hdr['hierarch Degree-of-freedom']  = nod
        try:
            hdr['hierarch reduced-chi2'] = fin_chi2
        except:
            hdr['hierarch reduced-chi2'] = 0

        if np.isinf(bic):
            bic = 0
        if np.isinf(aic):
            aic = 0
        hdr['bic'] = bic
        hdr['aic'] = aic

        # Write parameters;
        # Muv
        Muvs = -2.5 * np.log10(np.nanpercentile(Fuv[:],percs)) + self.mb.m0set
        for ii in range(3):
            if np.isinf(Muvs[ii]):
                Muvs[ii] = 99

        # Luv1600 is RF UV flux density, erg/s/Hz
        Luvs = np.nanpercentile(Luv1600, percs) 
        Luvs_nl = np.nanpercentile(Luv1600_nl, percs) 
        Luvs_noatn = np.nanpercentile(Luv1600_noatn, percs) 
        betas_med = np.nanpercentile(betas, [16,50,84])
        Lbols = np.nanpercentile(self.dict_model['Lbol'], percs) 

        #
        # SFR from attenuation corrected LUV;
        #
        C_SFR_Kenn = 1.4 * 1e-28
        if self.mb.nimf == 1: # Chabrier
            C_SFR_Kenn /= 0.63 # Madau&Dickinson+14
        elif self.mb.nimf == 2: # Kroupa
            C_SFR_Kenn /= 0.67 # Madau&Dickinson+14

        # beta correction;
        # Meurer+99, Smit+16;
        A1600 = 4.43 + 1.99 * np.asarray(betas_med)
        A1600[np.where(A1600<0)] = 0
        SFRUV_BETA = C_SFR_Kenn * 10**(A1600/2.5) * np.asarray(Luvs) # Msun / yr
        SFRUV_UNCOR = C_SFR_Kenn * np.asarray(Luvs) # Msun / yr
        hdr['SFRUV_ANGS'] = (wl_Luv_min + wl_Luv_max)/2.

        # Av-based correction;
        AVs_med = np.nanpercentile(AVs, [16,50,84])
        lam = np.asarray([hdr['SFRUV_ANGS']])
        fl = np.zeros(len(lam),float) + 1
        nr = np.arange(0,len(lam),1)
        SFRUV = np.zeros(len(Luvs), float)
        SFRUV_NL = np.zeros(len(Luvs), float)
        for ii in range(len(AVs_med)):
            from .function import apply_dust
            yyd, _, _ = apply_dust(fl, lam, nr, AVs_med[ii], dust_model=self.mb.dust_model)
            fl_cor = 1/float(np.ravel(yyd)[0])
            SFRUV[ii] = C_SFR_Kenn * fl_cor * np.asarray(Luvs[ii]) # Msun / yr
            SFRUV_NL[ii] = C_SFR_Kenn * fl_cor * np.asarray(Luvs_nl[ii]) # Msun / yr
            # print(AVs_med[ii], fl_cor, SFRUV[ii], SFRUV_BETA[ii], SFRUV_UNCOR[ii])

        for ii in range(len(percs)):

            if not np.isnan(Luvs[ii]):
                hdr['LBOL%d'%percs[ii]] = Lbols[ii] #10**(-0.4*hdr['MUV16']) * self.mb.Lsun # in Fnu, or erg/s/Hz #* 4 * np.pi * DL10**2
            else:
                hdr['LBOL%d'%percs[ii]] = -99

            if not np.isnan(Muvs[ii]):
                hdr['MUV%d'%percs[ii]] = Muvs[ii]
            else:
                hdr['MUV%d'%percs[ii]] = 99

            if not np.isnan(Luvs[ii]):
                hdr['LUV%d'%percs[ii]] = Luvs[ii] #10**(-0.4*hdr['MUV16']) * self.mb.Lsun # in Fnu, or erg/s/Hz #* 4 * np.pi * DL10**2
            else:
                hdr['LUV%d'%percs[ii]] = -99

            if not np.isnan(Luvs_noatn[ii]):
                hdr['LUV_noattn_%d'%percs[ii]] = Luvs_noatn[ii] #10**(-0.4*hdr['MUV16']) * self.mb.Lsun # in Fnu, or erg/s/Hz #* 4 * np.pi * DL10**2
            else:
                hdr['LUV_noattn_%d'%percs[ii]] = -99

            if not np.isnan(betas_med[ii]):
                hdr['UVBETA%d'%percs[ii]] = betas_med[ii]
            else:
                hdr['UVBETA%d'%percs[ii]] = 99
            
            if not np.isnan(SFRUV_BETA[ii]):
                hdr['SFRUV_BETA_%d'%percs[ii]] = SFRUV_BETA[ii]
            else:
                hdr['SFRUV_BETA_%d'%percs[ii]] = 99

            if not np.isnan(SFRUV[ii]):
                hdr['SFRUV_%d'%percs[ii]] = SFRUV[ii]
            else:
                hdr['SFRUV_%d'%percs[ii]] = -99

            if not np.isnan(SFRUV_NL[ii]):
                hdr['SFRUV_STEL_%d'%percs[ii]] = SFRUV_NL[ii]
            else:
                hdr['SFRUV_STEL_%d'%percs[ii]] = -99

            if not np.isnan(SFRUV_UNCOR[ii]):
                hdr['SFRUV_UNCOR%d'%percs[ii]] = SFRUV_UNCOR[ii]
            else:
                hdr['SFRUV_UNCOR%d'%percs[ii]] = -99

            # UV beta obs;
            if ii == 0:
                hdr['NUVBETA_obs'] = nbeta_obs
            if not np.isnan(beta_obs_percs[ii]):
                hdr['UVBETA_obs%d'%percs[ii]] = beta_obs_percs[ii]
            else:
                hdr['UVBETA_obs%d'%percs[ii]] = -99

            # X_HI;
            if np.isnan(self.dict_model['xhis_percs'][ii]):
                hdr['XHI_%d'%percs[ii]] = -99
            else:
                hdr['XHI_%d'%percs[ii]] = self.dict_model['xhis_percs'][ii]

        # UVJ
        try:
            hdr['uv16'] = np.nanpercentile(UVJ[:,0],16)
            hdr['uv50'] = np.nanpercentile(UVJ[:,0],50)
            hdr['uv84'] = np.nanpercentile(UVJ[:,0],84)
            hdr['bv16'] = np.nanpercentile(UVJ[:,1],16)
            hdr['bv50'] = np.nanpercentile(UVJ[:,1],50)
            hdr['bv84'] = np.nanpercentile(UVJ[:,1],84)
            hdr['vj16'] = np.nanpercentile(UVJ[:,2],16)
            hdr['vj50'] = np.nanpercentile(UVJ[:,2],50)
            hdr['vj84'] = np.nanpercentile(UVJ[:,2],84)
            hdr['zj16'] = np.nanpercentile(UVJ[:,3],16)
            hdr['zj50'] = np.nanpercentile(UVJ[:,3],50)
            hdr['zj84'] = np.nanpercentile(UVJ[:,3],84)
        except:
            _logger.warning('Could not compute the UVJ colors.')
            pass

        # EW;
        try:
            for ii in range(len(EW50)):
                hdr['EW_%s_16'%(ew_label[ii])] = EW16[ii]
                hdr['EW_%s_50'%(ew_label[ii])] = EW50[ii]
                hdr['EW_%s_84'%(ew_label[ii])] = EW84[ii]
                hdr['EW_%s_e1'%(ew_label[ii])] = EW50_er1[ii]
                hdr['EW_%s_e2'%(ew_label[ii])] = EW50_er2[ii]
                hdr['HIERARCH cnt_%s_16'%(ew_label[ii])]= cnt16[ii]
                hdr['HIERARCH cnt_%s_50'%(ew_label[ii])]= cnt50[ii]
                hdr['HIERARCH cnt_%s_84'%(ew_label[ii])]= cnt84[ii]
                hdr['L_%s_16'%(ew_label[ii])] = L16[ii]
                hdr['L_%s_50'%(ew_label[ii])] = L50[ii]
                hdr['L_%s_84'%(ew_label[ii])] = L84[ii]
        except:
            pass

        # Version;
        import gsf
        from astropy import units as u
        hdr['version'] = gsf.__version__

        # Write;
        # This file will be deleted;
        colspec = fits.ColDefs(col00)
        hdu0 = fits.BinTableHDU.from_columns(colspec, header=hdr)
        hdu0.writeto(self.mb.DIR_OUT + 'gsf_spec_%s.fits'%(self.mb.ID), overwrite=True)

        # ASDF;
        tree_spec = {
            'id': self.mb.ID,
            'redshift': '%.3f'%zbes,
            'isochrone': '%s'%(self.isochrone),
            'library': '%s'%(self.library),
            'nimf': '%s'%(self.mb.nimf),
            'scale': scale,
            'version_gsf': gsf.__version__
        }
        tree_spec['model'] = {}
        tree_spec['obs'] = {}
        tree_spec['header'] = {}

        # Dump physical parameters;
        for key in hdr:
            if key not in tree_spec:
                if key[:-3] == 'SFRUV':
                    tree_spec['header'].update({'%s'%key: hdr[key] * u.solMass / u.yr})
                else:
                    tree_spec['header'].update({'%s'%key: hdr[key]})

        # BB;
        fbb16_nu = flamtonu(lbb, fbb16*scale, m0set=23.9, m0=-48.6) * u.uJy
        fbb50_nu = flamtonu(lbb, fbb*scale, m0set=23.9, m0=-48.6) * u.uJy
        fbb84_nu = flamtonu(lbb, fbb84*scale, m0set=23.9, m0=-48.6) * u.uJy
        tree_spec['model'].update({'wave_bb': lbb * u.AA})
        tree_spec['model'].update({'fnu_bb_16': fbb16_nu})
        tree_spec['model'].update({'fnu_bb_50': fbb50_nu})
        tree_spec['model'].update({'fnu_bb_84': fbb84_nu})

        # full spectrum;
        tree_spec['model'].update({'wave': x1_tot * u.AA})        
        # Get fnu in uJy;
        fnu_16 = flamtonu(x1_tot, ytmp16*scale, m0set=23.9, m0=-48.6) * u.uJy
        fnu_50 = flamtonu(x1_tot, ytmp50*scale, m0set=23.9, m0=-48.6) * u.uJy
        fnu_84 = flamtonu(x1_tot, ytmp84*scale, m0set=23.9, m0=-48.6) * u.uJy
        tree_spec['model'].update({'fnu_16': fnu_16})
        tree_spec['model'].update({'fnu_50': fnu_50})
        tree_spec['model'].update({'fnu_84': fnu_84})
        for ii in range(len(percs)):
            fnus_noln = flamtonu(x1_tot, ytmps_nl[ii]*scale, m0set=23.9, m0=-48.6) * u.uJy
            tree_spec['model'].update({'fnu_noline_%d'%percs[ii]: fnus_noln})
        for ii in range(len(percs)):
            fnus_noatn = flamtonu(x1_tot, ytmps_noatn[ii]*scale, m0set=23.9, m0=-48.6) * u.uJy
            tree_spec['model'].update({'fnu_noattn_%d'%percs[ii]: fnus_noatn})

        if self.mb.f_dust:
            tree_spec['model'].update({'wave_fir': x1_dust_full})
            for ii in range(len(percs)):
                # fnus_fir = flamtonu(x1_tot, ytmps_noatn[ii]*scale, m0set=23.9, m0=-48.6) * u.uJy
                # tree_spec['model'].update({'fnu_fir_%d'%percs[ii]: fnus_fir})
                fnus_fir = flamtonu(x1_dust_full, ytmps_dust_full[ii]*scale, m0set=23.9, m0=-48.6) * u.uJy
                tree_spec['model'].update({'fnu_fir_%d'%percs[ii]: fnus_fir})

        # Emission lines and equivalent width0 from the full spectrum
        if line_fluxes is not None:
            for key in line_fluxes.keys():
                if False:
                    # Fnu
                    tree_spec['model'].update({'spectral_lineflux_%s_16'%(key): flamtonu(np.nanpercentile(line_fluxes[key]['wl_line_obs'],50), np.nanpercentile(line_fluxes[key]['flux'],16), m0set=23.9, m0=-48.6) * u.uJy * u.Hz})
                    tree_spec['model'].update({'spectral_lineflux_%s_50'%(key): flamtonu(np.nanpercentile(line_fluxes[key]['wl_line_obs'],50), np.nanpercentile(line_fluxes[key]['flux'],50), m0set=23.9, m0=-48.6) * u.uJy * u.Hz})
                    tree_spec['model'].update({'spectral_lineflux_%s_84'%(key): flamtonu(np.nanpercentile(line_fluxes[key]['wl_line_obs'],50), np.nanpercentile(line_fluxes[key]['flux'],84), m0set=23.9, m0=-48.6) * u.uJy * u.Hz})
                    tree_spec['model'].update({'spectral_continuumfnu_%s_16'%(key): flamtonu(np.nanpercentile(line_fluxes[key]['wl_line_obs'],50), np.nanpercentile(line_fluxes[key]['continuum'],16), m0set=23.9, m0=-48.6) * u.uJy})
                    tree_spec['model'].update({'spectral_continuumfnu_%s_50'%(key): flamtonu(np.nanpercentile(line_fluxes[key]['wl_line_obs'],50), np.nanpercentile(line_fluxes[key]['continuum'],50), m0set=23.9, m0=-48.6) * u.uJy})
                    tree_spec['model'].update({'spectral_continuumfnu_%s_84'%(key): flamtonu(np.nanpercentile(line_fluxes[key]['wl_line_obs'],50), np.nanpercentile(line_fluxes[key]['continuum'],84), m0set=23.9, m0=-48.6) * u.uJy})
                    tree_spec['model'].update({'spectral_ew0_%s_16'%(key): np.nanpercentile(line_fluxes[key]['ew0'],16) * u.AA})
                    tree_spec['model'].update({'spectral_ew0_%s_50'%(key): np.nanpercentile(line_fluxes[key]['ew0'],50) * u.AA})
                    tree_spec['model'].update({'spectral_ew0_%s_84'%(key): np.nanpercentile(line_fluxes[key]['ew0'],84) * u.AA})
                else:
                    tree_spec['model'].update({'spectral_lineflux_%s_16'%(key): np.nanpercentile(line_fluxes[key]['flux'],16) * u.erg / u.s / u.cm**2})
                    tree_spec['model'].update({'spectral_lineflux_%s_50'%(key): np.nanpercentile(line_fluxes[key]['flux'],50) * u.erg / u.s / u.cm**2})
                    tree_spec['model'].update({'spectral_lineflux_%s_84'%(key): np.nanpercentile(line_fluxes[key]['flux'],84) * u.erg / u.s / u.cm**2})
                    tree_spec['model'].update({'spectral_continuumfnu_%s_16'%(key): np.nanpercentile(line_fluxes[key]['continuum'],16) * u.erg / u.s / u.cm**2 / u.AA})
                    tree_spec['model'].update({'spectral_continuumfnu_%s_50'%(key): np.nanpercentile(line_fluxes[key]['continuum'],50) * u.erg / u.s / u.cm**2 / u.AA})
                    tree_spec['model'].update({'spectral_continuumfnu_%s_84'%(key): np.nanpercentile(line_fluxes[key]['continuum'],84) * u.erg / u.s / u.cm**2 / u.AA})
                    tree_spec['model'].update({'spectral_ew0_%s_16'%(key): np.nanpercentile(line_fluxes[key]['ew0'],16) * u.AA})
                    tree_spec['model'].update({'spectral_ew0_%s_50'%(key): np.nanpercentile(line_fluxes[key]['ew0'],50) * u.AA})
                    tree_spec['model'].update({'spectral_ew0_%s_84'%(key): np.nanpercentile(line_fluxes[key]['ew0'],84) * u.AA})

        # Emission lines and equivalent width0 from the full spectrum, no attenuation;
        if line_fluxes_noatn is not None:
            for key in line_fluxes_noatn.keys():
                tree_spec['model'].update({'spectral_lineflux_noatn_%s_16'%(key): np.nanpercentile(line_fluxes_noatn[key]['flux'],16) * u.erg / u.s / u.cm**2})
                tree_spec['model'].update({'spectral_lineflux_noatn_%s_50'%(key): np.nanpercentile(line_fluxes_noatn[key]['flux'],50) * u.erg / u.s / u.cm**2})
                tree_spec['model'].update({'spectral_lineflux_noatn_%s_84'%(key): np.nanpercentile(line_fluxes_noatn[key]['flux'],84) * u.erg / u.s / u.cm**2})
                tree_spec['model'].update({'spectral_continuumfnu_noatn_%s_16'%(key): np.nanpercentile(line_fluxes_noatn[key]['continuum'],16) * u.erg / u.s / u.cm**2 / u.AA})
                tree_spec['model'].update({'spectral_continuumfnu_noatn_%s_50'%(key): np.nanpercentile(line_fluxes_noatn[key]['continuum'],50) * u.erg / u.s / u.cm**2 / u.AA})
                tree_spec['model'].update({'spectral_continuumfnu_noatn_%s_84'%(key): np.nanpercentile(line_fluxes_noatn[key]['continuum'],84) * u.erg / u.s / u.cm**2 / u.AA})
                tree_spec['model'].update({'spectral_ew0_noatn_%s_16'%(key): np.nanpercentile(line_fluxes_noatn[key]['ew0'],16) * u.AA})
                tree_spec['model'].update({'spectral_ew0_noatn_%s_50'%(key): np.nanpercentile(line_fluxes_noatn[key]['ew0'],50) * u.AA})
                tree_spec['model'].update({'spectral_ew0_noatn_%s_84'%(key): np.nanpercentile(line_fluxes_noatn[key]['ew0'],84) * u.AA})

        # broad band EW;
        try:
            for ii in range(len(EW50)):
                tree_spec['model'].update({'EW_%s_16'%(ew_label[ii]): EW16[ii] * u.AA})
                tree_spec['model'].update({'EW_%s_50'%(ew_label[ii]): EW50[ii] * u.AA})
                tree_spec['model'].update({'EW_%s_84'%(ew_label[ii]): EW84[ii] * u.AA})
                tree_spec['model'].update({'EW_%s_e1'%(ew_label[ii]): EW50_er1[ii] * u.AA})
                tree_spec['model'].update({'EW_%s_e2'%(ew_label[ii]): EW50_er2[ii] * u.AA})
                tree_spec['model'].update({'cnt_%s_16'%(ew_label[ii]): flamtonu(x1_tot, cnt16[ii]*scale, m0set=23.9, m0=-48.6) * u.uJy})
                tree_spec['model'].update({'cnt_%s_50'%(ew_label[ii]): flamtonu(x1_tot, cnt50[ii]*scale, m0set=23.9, m0=-48.6) * u.uJy})
                tree_spec['model'].update({'cnt_%s_84'%(ew_label[ii]): flamtonu(x1_tot, cnt84[ii]*scale, m0set=23.9, m0=-48.6) * u.uJy})
                tree_spec['model'].update({'L_%s_16'%(ew_label[ii]): L16[ii] * u.erg / u.s})
                tree_spec['model'].update({'L_%s_50'%(ew_label[ii]): L50[ii] * u.erg / u.s})
                tree_spec['model'].update({'L_%s_84'%(ew_label[ii]): L84[ii] * u.erg / u.s})
        except:
            pass

        # Each component
        # Stellar
        tree_spec['model'].update({'wave_stel': x0 * u.AA})
        if not taumodel:
            for aa in range(len(age)):
                fnu_tmp = flamtonu(x0, f_50_comp[aa,:]*scale,  m0set=23.9, m0=-48.6) * u.uJy
                if aa == 0:
                    f_nu_stel = fnu_tmp
                else:
                    f_nu_stel += fnu_tmp
                tree_spec['model'].update({'fnu_stel_%d'%aa: fnu_tmp})
        else:
            f_nu_stel = flamtonu(x0, f_50_comp[:]*scale,  m0set=23.9, m0=-48.6) * u.uJy
        tree_spec['model'].update({'fnu_stel': f_nu_stel})

        if self.mb.f_dust:
            # dust
            # tree_spec['model'].update({'wave_dust': x1_dust * u.AA})
            # fnu_tmp = flamtonu(x1_dust, ytmp_dust50*scale,  m0set=23.9, m0=-48.6) * u.uJy
            # tree_spec['model'].update({'fnu_dust': fnu_tmp})
            tree_spec['model'].update({'wave_dust': x1_dust_full * u.AA})
            fnu_tmp = flamtonu(x1_dust_full, ytmp_dust50_full * scale, m0set=23.9, m0=-48.6) * u.uJy
            tree_spec['model'].update({'fnu_dust': fnu_tmp})

        # Obs BB
        fybb_lam = _fybb * c / np.square(_xbb) / d_scale
        eybb_lam = _eybb * c / np.square(_xbb) / d_scale
        tree_spec['obs'].update({'wave_bb': _xbb * u.AA})
        tree_spec['obs'].update({'fnu_bb': flamtonu(_xbb, fybb_lam * scale, m0set=23.9, m0=-48.6) * u.uJy})
        tree_spec['obs'].update({'enu_bb': flamtonu(_xbb, eybb_lam * scale, m0set=23.9, m0=-48.6) * u.uJy})

        # grism:
        if self.f_grsm:
            for ii in range(3):
                flam_tmp = self.mb.data['fg%d'%ii] * c / np.square(self.mb.data['xg%d'%ii]) / d_scale
                elam_tmp = self.mb.data['eg%d'%ii] * c / np.square(self.mb.data['xg%d'%ii]) / d_scale
                fnu_tmp = flamtonu(self.mb.data['xg%d'%ii], flam_tmp * scale, m0set=23.9, m0=-48.6) * u.uJy
                enu_tmp = flamtonu(self.mb.data['xg%d'%ii], elam_tmp * scale, m0set=23.9, m0=-48.6) * u.uJy
                tree_spec['obs'].update({'fg%d'%ii: fnu_tmp})
                tree_spec['obs'].update({'eg%d'%ii: enu_tmp})
                tree_spec['obs'].update({'wg%d'%ii: self.mb.data['xg%d'%ii] * u.AA})

        # Figure configure;
        _ = self.update_axis_sed(x1min, x1max, ymax, scale, d_scale, wht3, f_plot_filter=f_plot_filter)

        # Filts;
        tree_spec['filters'] = self.mb.filts
        if f_plot_filter:
            tree_spec['filter_response'] = self.mb.filt_responses

        # Save;
        af = asdf.AsdfFile(tree_spec)
        af.write_to(os.path.join(self.mb.DIR_OUT, 'gsf_spec_%s.asdf'%(self.mb.ID)), all_array_compression='zlib')

        # Make a new dict
        gsf_dict = self.save_files_sed(percs=percs)

        #
        # SED params in plot
        #
        if f_label:
            fs_label = 8
            fd = gsf_dict['sfh']#fits.open(MB.DIR_OUT + 'SFH_' + ID + '.fits')[0].header
            if self.mb.f_dust:
                label = 'ID: %s\n$z:%.2f$\n$\\log M_\\mathrm{*}/M_\\odot:%.2f$\n$\\log M_\\mathrm{dust}/M_\\odot:%.2f$\n$T_\\mathrm{dust}/K:%.1f$\n$\\log Z_\\mathrm{*}/Z_\\odot:%.2f$\n$\\log T_\\mathrm{*}$/Gyr$:%.2f$\n$A_V$/mag$:%.2f$'\
                %(self.mb.ID, zbes, np.log10(float(fd['MSTEL_50'].value)), MD50, TD50, float(fd['Z_MW_50']), np.log10(float(fd['T_MW_50'].value)), float(fd['AV0_50'].value))#, fin_chi2)
            else:
                label = 'ID: %s\n$z:%.2f$\n$\\log M_\\mathrm{*}/M_\\odot:%.2f$\n$\\log Z_\\mathrm{*}/Z_\\odot:%.2f$\n$\\log T_\\mathrm{*}$/Gyr$:%.2f$\n$A_V$/mag$:%.2f$'\
                %(self.mb.ID, zbes, np.log10(float(fd['MSTEL_50'].value)), float(fd['Z_MW_50']), np.log10(float(fd['T_MW_50'].value)), float(fd['AV0_50'].value))

            if self.f_grsm:
                self.axes['ax1'].text(0.02, 0.68, label,\
                fontsize=fs_label, bbox=dict(facecolor='w', alpha=0.8, lw=1.), zorder=10,
                ha='left', va='center', transform=self.axes['ax1'].transAxes)
            else:
                self.axes['ax1'].text(0.02, 0.68, label,\
                fontsize=fs_label, bbox=dict(facecolor='w', alpha=0.8, lw=1.), zorder=10,
                ha='left', va='center', transform=self.axes['ax1'].transAxes)

        if self.f_grsm:
            if wave_spec_max<23000:
                # E.g. WFC3, NIRISS grisms
                conlim = (x0>10000) & (x0<25000)
                xgmin, xgmax = np.min(x0[conlim]),np.max(x0[conlim]), #7500, 17000
                self.axes['ax2t'].set_xlabel('')
                self.axes['ax2t'].set_xlim(xgmin, xgmax)

                conaa = (x0>xgmin-50) & (x0<xgmax+50)
                ymaxzoom = np.max(ysum[conaa]*c/np.square(x0[conaa])/d_scale) * 1.15
                yminzoom = np.min(ysum[conaa]*c/np.square(x0[conaa])/d_scale) / 1.15

                self.axes['ax2t'].set_ylim(yminzoom, ymaxzoom)
                self.axes['ax2t'].xaxis.labelpad = -2
                if xgmax>20000:
                    self.axes['ax2t'].set_xticks([8000, 12000, 16000, 20000, 24000])
                    self.axes['ax2t'].set_xticklabels(['0.8', '1.2', '1.6', '2.0', '2.4'])
                else:
                    self.axes['ax2t'].set_xticks([8000, 10000, 12000, 14000, 16000])
                    self.axes['ax2t'].set_xticklabels(['0.8', '1.0', '1.2', '1.4', '1.6'])
            else:
                # NIRSPEC spectrum;
                conlim = (x0>10000) & (x0<54000) 
                xgmin, xgmax = np.min(x0[conlim]),np.max(x0[conlim]), #7500, 17000
                self.axes['ax2t'].set_xlabel('')
                self.axes['ax2t'].set_xlim(xgmin, xgmax)

                conaa = (x0>xgmin-50) & (x0<xgmax+50)
                ymaxzoom = np.max(ysum[conaa]*c/np.square(x0[conaa])/d_scale) * 1.15
                yminzoom = np.min(ysum[conaa]*c/np.square(x0[conaa])/d_scale) / 1.15

                self.axes['ax2t'].set_ylim(yminzoom, ymaxzoom)
                self.axes['ax2t'].xaxis.labelpad = -2
                if xgmax>40000:
                    self.axes['ax2t'].set_xticks([8000, 20000, 32000, 44000, 56000])
                    self.axes['ax2t'].set_xticklabels(['0.8', '2.0', '3.2', '4.4', '5.6'])
                else:
                    self.axes['ax2t'].set_xticks([8000, 20000, 32000, 44000])
                    self.axes['ax2t'].set_xticklabels(['0.8', '2.0', '3.2', '4.4'])

        if self.mb.f_dust:
            try:
                contmp = (x1_tot>1e4) #& (fybbd/eybbd>SNlim)
                y3min, y3max = -.2*np.max((model_tot * c/ np.square(x1_tot) /d_scale)[contmp]), np.max((model_tot * c/ np.square(x1_tot) /d_scale)[contmp])*2.0
                self.axes['ax3t'].set_ylim(y3min, y3max)
            except:
                if verbose:
                    _logger.debug('y3 limit is not specified.')
                pass

        return tree_spec


    def plot_sed(self, flim=0.01, fil_path='./', scale=None, figpdf=False, save_sed=True, 
        mmax=300, dust_model=0, DIR_TMP='./templates/', f_label=False, f_bbbox=False, verbose=False, f_silence=True,
        f_fill=False, f_fancyplot=False, f_Alog=True, dpi=300, f_plot_filter=True, f_plot_resid=False, NRbb_lim=10000,
        f_apply_igm=True, show_noattn=False, percs=[16,50,84],
        x1min=4000, return_figure=False, lcb='#4682b4', col_dat='r', col_dia='blue',
        sigma=1.0,
        lam_b=1350, lam_r=3000,
        clean_files=True,
        use_pickl=True,
        ):
        '''
        Parameters
        ----------
        MB.SNlim : float
            SN limit to show flux or up lim in SED.
        f_chind : bool
            If include non-detection in chi2 calculation, using Sawicki12.
        mmax : int
            Number of mcmc realization for plot. Not for calculation.
        f_fancy : bool
            plot each SED component.
        f_fill: bool
            if True, and so is f_fancy, fill each SED component.

        Returns
        -------
        plots
        '''
        MB = self.mb
        MB.meta_sed = {}

        self.mb.logger.info('Computing the posterior SED...')

        fnc  = self.mb.fnc
        bfnc = self.mb.bfnc
        age  = self.mb.age
        nage = self.mb.nage 
        self.f_plot_resid = f_plot_resid
        ID = MB.ID
        
        nstep_plot = 1
        if False and self.mb.f_bpass:
            nstep_plot = 30

        SNlim = self.mb.SNlim
        
        ################
        # RF colors.
        c = MB.c
        m0set = MB.m0set
        Mpc_cm = MB.Mpc_cm

        ###########################
        # Open result file
        ###########################
        hdul = read_params(MB.DIR_OUT, ID)
        self._hdul = hdul
        
        ndim_eff = hdul[0].header['NDIM']

        # Redshift MC
        zp16  = hdul[1].data['zmc'][0]
        zp50  = hdul[1].data['zmc'][1]
        zp84  = hdul[1].data['zmc'][2]

        # Stellar mass MC
        M16 = hdul[1].data['ms'][0]
        M50 = hdul[1].data['ms'][1]
        M84 = hdul[1].data['ms'][2]
        if verbose:
            MB.logger.debug('Total stellar mass is %.2e'%(M50))

        # Amplitude MC
        A50 = np.zeros(len(age), dtype=float)
        A16 = np.zeros(len(age), dtype=float)
        A84 = np.zeros(len(age), dtype=float)
        for aa in range(len(age)):
            A16[aa] = 10**hdul[1].data['A'+str(aa)][0]
            A50[aa] = 10**hdul[1].data['A'+str(aa)][1]
            A84[aa] = 10**hdul[1].data['A'+str(aa)][2]

        Asum  = np.sum(A50)

        if MB.fneb:
            logU50 = hdul[1].data['logU'][1]
            Aneb50 = 10**hdul[1].data['Aneb'][1]
        if MB.fagn:
            AGNTAU50 = hdul[1].data['AGNTAU'][1]
            Aagn50 = 10**hdul[1].data['Aagn'][1]
        
        aa = 0
        Av16 = hdul[1].data['AV'+str(aa)][0]
        Av50 = hdul[1].data['AV'+str(aa)][1]
        Av84 = hdul[1].data['AV'+str(aa)][2]
        AAv = [Av50]

        Z50 = np.zeros(len(age), dtype=float)
        Z16 = np.zeros(len(age), dtype=float)
        Z84 = np.zeros(len(age), dtype=float)
        NZbest = np.zeros(len(age), dtype='int')
        for aa in range(len(age)):
            Z16[aa] = hdul[1].data['Z'+str(aa)][0]
            Z50[aa] = hdul[1].data['Z'+str(aa)][1]
            Z84[aa] = hdul[1].data['Z'+str(aa)][2]
            NZbest[aa]= bfnc.Z2NZ(Z50[aa])

        # FIR Dust;
        if MB.f_dust:
            MD16 = hdul[1].data['MDUST'][0]
            MD50 = hdul[1].data['MDUST'][1]
            MD84 = hdul[1].data['MDUST'][2]
            AD16 = hdul[1].data['ADUST'][0]
            AD50 = hdul[1].data['ADUST'][1]
            AD84 = hdul[1].data['ADUST'][2]
            TD16 = hdul[1].data['TDUST'][0]
            TD50 = hdul[1].data['TDUST'][1]
            TD84 = hdul[1].data['TDUST'][2]
            nTD16 = hdul[1].data['nTDUST'][0]
            nTD50 = hdul[1].data['nTDUST'][1]
            nTD84 = hdul[1].data['nTDUST'][2]
            DFILT = MB.inputs['FIR_FILTER'] # filter band string.
            DFILT = [x.strip() for x in DFILT.split(',')]
            # DFWFILT = fil_fwhm(DFILT, DIR_FILT)
            if verbose:
                MB.logger.debug('Total dust mass is %.2e'%(MD50))
        else:
            DFILT = []
            MD50 = 0
            TD50 = 0
        self.dfilts = DFILT

        if MB.fxhi:
            # xhi16 = hdul[1].data['xhi'][0]
            xhi50 = hdul[1].data['xhi'][1]
            # xhi84 = hdul[1].data['xhi'][2]
        else:
            xhi50 = None

        Cz0 = hdul[0].header['Cz0']
        Cz1 = hdul[0].header['Cz1']
        Cz2 = hdul[0].header['Cz2']
        zbes = zp50 
        zscl = (1.+zbes)

        ###############################
        # Data taken from
        ###############################
        if MB.f_dust:
            MB.dict = MB.read_data(Cz0, Cz1, Cz2, zbes, add_fir=True)
        else:
            MB.dict = MB.read_data(Cz0, Cz1, Cz2, zbes)

        f_grsm, _ = self.check_grism(NRbb_lim=NRbb_lim)

        # Weight is set to zero for those no data (ey<0).
        self.get_weight(zbes)

        ######################
        # Mass-to-Light ratio.
        ######################
        ms = np.zeros(len(age), dtype=float)
        af = MB.af
        sedpar = af['ML']

        for aa in range(len(age)):
            ms[aa] = sedpar['ML_' +  str(int(NZbest[aa]))][aa]
        
        try:
            self.isochrone = af['isochrone']
            self.library = af['library']
            self.nimf = af['nimf']
        except:
            self.isochrone = ''
            self.library = ''
            self.nimf = ''

        # Initiate figure;
        _ = self.define_axis_sed(f_grsm=f_grsm, f_dust=self.mb.f_dust, f_plot_filter=f_plot_filter)

        # Determine scale here;
        if scale == None:
            conbb_hs = (self.mb.dict['fybb']/self.mb.dict['eybb'] > SNlim)
            if len(self.mb.dict['fybb'][conbb_hs])>0:
                scale = 10**(int(np.log10(np.nanmax(self.mb.dict['fybb'][conbb_hs] * c / np.square(self.mb.dict['xbb'][conbb_hs])) / self.mb.d))) / 10
            else:
                scale = 1e-19
                self.mb.logger.info('no data point has SN > %.1f. Setting scale to %.1e'%(SNlim, scale))
        d_scale = self.mb.d * scale

        # Plot BB data points;
        _, _leng = self.plot_bb_sed(d_scale, SNlim, c=c, col_dat=col_dat, f_bbbox=f_bbbox, sigma=sigma)

        # Get beta from obs;
        # Detection and rest-frame;
        beta_obs_percs,nbeta_obs = self.get_uvbeta_obs(zp50, lam_b=lam_b, lam_r=lam_r, snlim=SNlim, d_scale=d_scale, percs=percs)
        MB.meta_sed.update({'lam_uvbeta_b': lam_b, 'lam_uvbeta_r': lam_r})

        # For any data removed fron fit (i.e. IRAC excess):
        f_exclude = self.plot_flux_excess(d_scale)

        #####################################
        # Open ascii file and stock to array.
        _ = self.setup_sed_library()

        if self.mb.f_dust:
            _, _, y0d_cut, y0d, x0d = self.plot_dust_sed(AD50, nTD50, zp50, c=c, d_scale=d_scale, SNlim=SNlim)

        #
        # This is for UVJ color time evolution.
        #
        Asum = np.sum(A50[:])
        for jj in range(len(age)):
            ii = int(len(nage) - jj - 1) # from old to young templates.
            if jj == 0:
                y0, x0 = fnc.get_template_single(A50[ii], AAv[0], ii, Z50[ii], zbes, MB.lib_all, xhi=xhi50)
                y0p, _ = fnc.get_template_single(A50[ii], AAv[0], ii, Z50[ii], zbes, MB.lib, xhi=xhi50)

                ysum = y0
                ysump = y0p
                nopt = len(ysump)

                f_50_comp = np.zeros((len(age),len(y0)),float) 
                # Keep each component;
                f_50_comp[ii,:] = y0[:] * c / np.square(x0) /d_scale

                if MB.f_dust:
                    ysump[:] += y0d_cut[:nopt]
                    ysump = np.append(ysump,y0d_cut[nopt:])
                    # Keep each component;
                    f_50_comp_dust = y0d * c / np.square(x0d) /d_scale

                if MB.fneb: 
                    # Only at one age pixel;
                    y0_r, x0_tmp = fnc.get_template_single(Aneb50, AAv[0], ii, Z50[ii], zbes, MB.lib_neb_all, logU=logU50, xhi=xhi50)
                    y0p, _ = fnc.get_template_single(Aneb50, AAv[0], ii, Z50[ii], zbes, MB.lib_neb, logU=logU50, xhi=xhi50)
                    ysum += y0_r
                    ysump[:nopt] += y0p

                if MB.fagn: 
                    # Only at one age pixel;
                    y0_r, x0_tmp = fnc.get_template_single(Aagn50, AAv[0], ii, Z50[ii], zbes, MB.lib_agn_all, AGNTAU=AGNTAU50, xhi=xhi50)
                    y0p, _ = fnc.get_template_single(Aagn50, AAv[0], ii, Z50[ii], zbes, MB.lib_agn, AGNTAU=AGNTAU50, xhi=xhi50)
                    ysum += y0_r
                    ysump[:nopt] += y0p

            else:
                y0_r, x0_tmp = fnc.get_template_single(A50[ii], AAv[0], ii, Z50[ii], zbes, MB.lib_all, xhi=xhi50)
                y0p, _ = fnc.get_template_single(A50[ii], AAv[0], ii, Z50[ii], zbes, MB.lib, xhi=xhi50)
                ysum += y0_r
                ysump[:nopt] += y0p
                f_50_comp[ii,:] = y0_r[:] * c / np.square(x0_tmp) / d_scale

            # The following needs revised.
            f_uvj = False
            if f_uvj:
                if jj == 0:
                    fwuvj = open(MB.DIR_OUT + ID + '_uvj.txt', 'w')
                    fwuvj.write('# age uv vj\n')
                ysum_wid = ysum * 0
                for kk in range(0,ii+1,1):
                    tt = int(len(nage) - kk - 1)
                    nn = int(len(nage) - ii - 1)

                    nZ = bfnc.Z2NZ(Z50[tt])
                    y0_wid, x0_wid = fnc.open_spec_fits_dir(tt, nZ, nn, AAv[0], zbes, A50[tt])
                    ysum_wid += y0_wid

                lmrest_wid = x0_wid/(1.+zbes)
                band0 = ['u','v','j']
                _,fconv = filconv(band0, lmrest_wid, ysum_wid, fil_path) # f0 in fnu
                fu_t = fconv[0]
                fv_t = fconv[1]
                fj_t = fconv[2]
                uvt = -2.5*np.log10(fu_t/fv_t)
                vjt = -2.5*np.log10(fv_t/fj_t)
                fwuvj.write('%.2f %.3f %.3f\n'%(age[ii], uvt, vjt))
                fwuvj.close()

        #############
        # Main result
        #############
        if MB.has_photometry:
            conbb_ymax = (self.mb.dict['xbb']>0) & (self.mb.dict['fybb']>0) & (self.mb.dict['eybb']>0) & (self.mb.dict['fybb']/self.mb.dict['eybb']>SNlim)
            if len(self.mb.dict['fybb'][conbb_ymax]):
                ymax = np.nanmax(self.mb.dict['fybb'][conbb_ymax]*c/np.square(self.mb.dict['xbb'][conbb_ymax])/d_scale) * 1.6
            else:
                ymax = np.nanmax(self.mb.dict['fybb']*c/np.square(self.mb.dict['xbb'])/d_scale) * 1.6
        else:
            ymax = None

        x1max = 100000
        if MB.has_photometry:
            if x1max < np.nanmax(self.mb.dict['xbb']):
                x1max = np.nanmax(self.mb.dict['xbb']) * 1.5
            if len(self.mb.dict['fybb'][conbb_ymax]):
                if x1min > np.nanmin(self.mb.dict['xbb'][conbb_ymax]):
                    x1min = np.nanmin(self.mb.dict['xbb'][conbb_ymax]) / 1.5
        else:
            x1min = 2000
        self.mb.dict['x1min'], self.mb.dict['x1max'], self.mb.dict['ymax'] = x1min, x1max, ymax

        #############
        # Plot
        #############
        eAAl = np.zeros(len(age),dtype=float)
        eAAu = np.zeros(len(age),dtype=float)
        eAMl = np.zeros(len(age),dtype=float)
        eAMu = np.zeros(len(age),dtype=float)
        MSsum = np.sum(ms)
        Asum = np.sum(A50)
        A50 /= Asum
        A16 /= Asum
        A84 /= Asum

        AM50 = A50 * M50 * ms / MSsum
        CM = M50/np.sum(AM50)

        AM50 = A50 * M50 * ms / MSsum * CM
        AM16 = A16 * M50 * ms / MSsum * CM
        AM84 = A84 * M50 * ms / MSsum * CM

        AC50 = A50 * 0 # Cumulative
        for ii in range(len(A50)):
            eAAl[ii] = A50[ii] - A16[ii]
            eAAu[ii] = A84[ii] - A50[ii]
            eAMl[ii] = AM50[ii] - AM16[ii]
            eAMu[ii] = AM84[ii] - AM50[ii]
            AC50[ii] = np.sum(AM50[ii:])

        ####################
        # For cosmology
        ####################
        self.DL = MB.cosmo.luminosity_distance(zbes).value * Mpc_cm #, **cosmo) # Luminositydistance in cm
        if f_grsm:
            MB.logger.debug('write_lines needs to be revised.')
            PLOT.write_lines(self.mb.ID, zbes, DIR_OUT=self.mb.DIR_OUT)

        ##########################
        # Zoom in Line regions
        ##########################
        if f_grsm:
            self.plot_sed_grism(zscl, d_scale, NRbb_lim=NRbb_lim)

        #
        # From MCMC chain
        #
        ndim, Nburn, samples = PLOT.read_mcmc_chain(self.mb.ID, samplepath=self.mb.DIR_OUT, use_pickl=use_pickl)

        if self.mb.fneb and self.mb.fneb_tied and 'Aneb' not in samples.keys():
            samples['Aneb'] = samples['A%d'%self.mb.fneb_tied_iix] + samples['mni_factor']

        # Saved template;
        ytmp = np.zeros((mmax,len(ysum)), dtype=float)
        # Each age template per sample: used only by the fancy plot (f_fancyplot), and large
        # (samples x wavelengths x ages), so kept only then.
        keep_each = bool(f_fancyplot)
        ytmp_each = np.zeros((mmax,len(ysum),len(age)), dtype=float) if keep_each else None
        ytmp_nl = np.zeros((mmax,len(ysum)), dtype=float) # no line
        ytmp_noatn = np.zeros((mmax,len(ysum)), dtype=float) # no attenuation

        # MUV;
        Fuv = np.zeros(mmax, dtype=float) # For Muv
        wl_Luv_min = 1500
        wl_Luv_max = 2800
        Luv1600 = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Luv1600_nl = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Luv1600_noatn = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Fuv2800 = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Lir = np.zeros(mmax, dtype=float) # For L(8-1000um)
        Lbol = np.zeros(mmax, dtype=float) # For bolometric L
        UVJ = np.zeros((mmax,4), dtype=float) # For UVJ color;
        Cmznu = 10**((48.6+m0set)/(-2.5)) # Conversion from m0_25 to fnu
        betas = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        AVs = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        _xhis = np.zeros(mmax, dtype=float)
        results_line = None
        results_line_noatn = None

        # From random chain;
        for kk in range(0,mmax,1):
            nr = np.random.randint(Nburn, len(samples['A%d'%MB.aamin[0]]))

            if MB.fxhi:
                xhi = samples['xhi'][nr]
            else:
                xhi = MB.x_HI_input
            _xhis[kk] = xhi

            if MB.has_AVFIX:
                Av_tmp = MB.AVFIX
            else:
                try:
                    Av_tmp = samples['AV0'][nr]
                except:
                    Av_tmp = samples['AV'][nr]
            AVs[kk] = Av_tmp

            try:
                zmc = samples['zmc'][nr]
            except:
                zmc = zbes

            for ss in MB.aamin:
                try:
                    AA_tmp = 10**samples['A'+str(ss)][nr]
                except:
                    AA_tmp = 0
                    pass
                try:
                    ZZ_tmp = samples['Z'+str(ss)][nr]
                except:
                    try:
                        ZZ_tmp = samples['Z0'][nr]
                    except:
                        ZZ_tmp = MB.ZFIX

                # @@@ Extra;
                # if ss <1:
                #     AA_tmp = 10**-8
                # elif ss <2:
                #     AA_tmp = 10**0.9
                # elif ss <3:
                #     AA_tmp = 10**-8
                # elif ss == 3:
                #     AA_tmp = 10**-8
                # elif ss == 4:
                #     AA_tmp = 10**-8
                # else:
                #     hoge
                # samples['Aneb'][nr] = 0.8

                if ss == MB.aamin[0]:

                    mod0_tmp, xm_tmp = fnc.get_template_single(AA_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_all, f_apply_igm=f_apply_igm, xhi=xhi)
                    fm_tmp = mod0_tmp.copy()
                    fm_tmp_nl = mod0_tmp.copy() # no emission line template;
                    fm_tmp_noatn, _ = fnc.get_template_single(AA_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_all, f_apply_dust=False, f_apply_igm=False, xhi=xhi) # no dust attenuation, no igm

                    # Each age template; continuum model
                    if keep_each:
                        ytmp_each[kk,:,ss] = mod0_tmp[:] * c / np.square(xm_tmp[:]) /d_scale

                    if MB.fneb:
                        # Add nebular component;
                        Aneb_tmp = 10**samples['Aneb'][nr]

                        if not MB.logUFIX == None:
                            logU_tmp = MB.logUFIX
                        else:
                            logU_tmp = samples['logU'][nr]

                        # full model;
                        mod0_tmp, _ = fnc.get_template_single(Aneb_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_neb_all, logU=logU_tmp, f_apply_igm=f_apply_igm, xhi=xhi)
                        fm_tmp += mod0_tmp

                        # Make no emission line template; @@@ this does nothing???
                        mod0_tmp_nl, _ = fnc.get_template_single(0, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_neb_all, logU=logU_tmp, f_apply_igm=f_apply_igm, xhi=xhi)
                        fm_tmp_nl += mod0_tmp_nl

                        # Nebular, attenuation free template;
                        mod0_tmp_noatn, _ = fnc.get_template_single(Aneb_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_neb_all, logU=logU_tmp, f_apply_dust=False, f_apply_igm=False, xhi=xhi)
                        fm_tmp_noatn += mod0_tmp_noatn

                    if MB.fagn:
                        Aagn_tmp = 10**samples['Aagn'][nr]
                        if not MB.AGNTAUFIX == None:
                            AGNTAU_tmp = MB.AGNTAUFIX
                        else:
                            AGNTAU_tmp = samples['AGNTAU'][nr]
                        mod0_tmp, _ = fnc.get_template_single(Aagn_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_agn_all, AGNTAU=AGNTAU_tmp, f_apply_igm=f_apply_igm, xhi=xhi)
                        fm_tmp += mod0_tmp

                        # Make no emission line template;
                        mod0_tmp_nl, _ = fnc.get_template_single(0, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_agn_all, AGNTAU=AGNTAU_tmp, f_apply_igm=f_apply_igm, xhi=xhi)
                        fm_tmp_nl += mod0_tmp_nl

                        # Make attenuation free template;
                        mod0_tmp_noatn, _ = fnc.get_template_single(Aagn_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_agn_all, AGNTAU=AGNTAU_tmp, f_apply_dust=False, f_apply_igm=False, xhi=xhi)
                        fm_tmp_noatn += mod0_tmp_noatn

                else:
                    # add only continuum model;
                    mod0_tmp, xx_tmp = fnc.get_template_single(AA_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_all, f_apply_igm=f_apply_igm, xhi=xhi)
                    fm_tmp += mod0_tmp
                    fm_tmp_nl += mod0_tmp
                    mod0_tmp_noatn, _ = fnc.get_template_single(AA_tmp, Av_tmp, ss, ZZ_tmp, zmc, MB.lib_all, f_apply_dust=False, f_apply_igm=False, xhi=xhi)
                    fm_tmp_noatn += mod0_tmp_noatn

                    # Each age template; continuum model
                    if keep_each:
                        ytmp_each[kk,:,ss] = mod0_tmp[:] * c / np.square(xm_tmp[:]) /d_scale

            #
            # Dust component;
            # @@@ Why so slow?
            if MB.f_dust:
                if kk == 0:
                    par = Parameters()
                    par.add('MDUST',value=samples['MDUST'][nr])
                    try:
                        par.add('TDUST',value=samples['TDUST'][nr])
                    except:
                        par.add('TDUST',value=0)

                par['MDUST'].value = samples['MDUST'][nr]
                if not MB.TDUSTFIX == None:
                    par['TDUST'].value = MB.NTDUST
                else:
                    par['TDUST'].value = samples['TDUST'][nr]
                
                model_dust, x1_dust = fnc.tmp04_dust(par.valuesdict())
                model_dust_full, x1_dust_full = fnc.tmp04_dust(par.valuesdict(), return_full=True)
                # print(par['MDUST'].value, samples['MDUST'][nr], np.nanmax(model_dust_full * c/np.square(x1_dust_full)/d_scale))

                if kk == 0:
                    deldt = (x1_dust[1] - x1_dust[0])
                    x1_tot = np.append(xm_tmp,np.arange(np.max(xm_tmp),np.max(x1_dust)*2,deldt))
                    _diff_wl = np.diff(x1_tot)
                    # Redefine??
                    ytmp = np.zeros((mmax,len(x1_tot)), dtype=float) # Full model template
                    ytmp_nl = np.zeros((mmax,len(x1_tot)), dtype=float) # Model template, no nebular component
                    ytmp_noatn = np.zeros((mmax,len(x1_tot)), dtype=float) # Full model template but without dust attenuation.
                    ytmp_dust = np.zeros((mmax,len(x1_dust)), dtype=float)
                    ytmp_dust_full = np.zeros((mmax,len(model_dust_full)), dtype=float)

                ytmp_dust[kk,:] = model_dust * c/np.square(x1_dust)/d_scale
                ytmp_dust_full[kk,:] = model_dust_full * c/np.square(x1_dust_full)/d_scale # flambda * 1e-20

                fint = interpolate.interp1d(x1_dust, model_dust, kind='nearest', fill_value="extrapolate")
                flux_dust_tmp = fint(x1_tot)
                # flux_dust_tmp = np.interp(x1_tot,x1_dust,model_dust)

                fint = interpolate.interp1d(xm_tmp,fm_tmp, kind='nearest', fill_value="extrapolate")
                flux_stel_tmp = fint(x1_tot)
                model_tot = flux_stel_tmp + flux_dust_tmp

                fint = interpolate.interp1d(xm_tmp,fm_tmp_nl, kind='nearest', fill_value="extrapolate")
                flux_stel_tmp = fint(x1_tot)
                model_tot_nl = flux_stel_tmp + flux_dust_tmp
                # model_tot_nl = np.interp(x1_tot,xx_tmp,fm_tmp_nl) + flux_dust_tmp

                fint = interpolate.interp1d(xm_tmp,fm_tmp_noatn, kind='nearest', fill_value="extrapolate")
                flux_stel_tmp = fint(x1_tot)
                model_tot_noatn = flux_stel_tmp + flux_dust_tmp
                # model_tot_noatn = np.interp(x1_tot,xx_tmp,fm_tmp_noatn) + flux_dust_tmp

                ytmp[kk,:] = model_tot[:] * c/np.square(x1_tot[:])/d_scale
                ytmp_nl[kk,:] = model_tot_nl[:] * c/np.square(x1_tot[:])/d_scale
                ytmp_noatn[kk,:] = model_tot_noatn[:] * c/np.square(x1_tot[:])/d_scale

            else:
                x1_tot = xm_tmp
                _diff_wl = np.diff(x1_tot)
                conv = c / np.square(xm_tmp[:]) / d_scale # fnu to flambda (scaled), once per sample
                ytmp[kk,:] = fm_tmp[:] * conv
                ytmp_nl[kk,:] = fm_tmp_nl[:] * conv
                ytmp_noatn[kk,:] = fm_tmp_noatn[:] * conv
                model_tot = xm_tmp

            # Get FUV and etc;
            Fuv[kk], Fuv2800[kk], Lir[kk], Luv1600[kk], Luv1600_nl[kk], Luv1600_noatn[kk], betas[kk], UVJ[kk,:] = self.get_rf_sed(
                x1_tot, ytmp[kk,:], ytmp_nl[kk,:], ytmp_noatn[kk,:], scale, d_scale, Cmznu,
                lam_b=lam_b, lam_r=lam_r, wl_Luv_min=wl_Luv_min, wl_Luv_max=wl_Luv_max
                )
            Lbol[kk] = np.nansum( (ytmp[kk,:]*scale / (1+zmc) * (4 * np.pi * self.DL**2))[:-1] * _diff_wl) / self.mb.Lsun
            
            results_line = get_line_flux(x1_tot, (ytmp[kk,:])*scale, zmc, 
                                              lines=self.lines_dict, 
                                              results=results_line, 
                                              fl_noline=None)#ytmp_nl[kk,:]*scale)
            results_line_noatn = get_line_flux(x1_tot, (ytmp_noatn[kk,:])*scale, zmc, 
                                              lines=self.lines_dict, 
                                              results=results_line_noatn, 
                                              fl_noline=None)#ytmp_nl[kk,:]*scale)

            # @@@ Extra;
            # self.lines_dict = {'H1_6562.80':6562.80}
            # results_line = get_line_flux(x1_tot, (ytmp[kk,:])*scale, zmc, 
            #                                   lines=self.lines_dict, 
            #                                   results=results_line, 
            #                                   fl_noline=None, plot=True)#ytmp_nl[kk,:]*scale)

            # @@@ Extra;
            # wht3, ey = self.mb.dict['wht3'], self.mb.dict['ey']
            # chi2, conw, con_up, chi_nd, nod, fin_chi2 = self.show_chi2(self._hdul, ysump, wht3, ndim_eff, SNlim=SNlim, f_chind=f_chind, f_exclude=f_exclude)
            # print(chi2, fin_chi2)
            # print(results_line['H1_4861.32']['flux'], results_line['H1_4861.32']['ew0'])
            # plt.plot(x1_tot, (ytmp[kk,:]), color='lightblue')
            # plt.plot(x1_tot, (ytmp_nl[kk,:]), color='orange')
            # plt.ylim(0.01, 3.5)
            # plt.xlim(1000, 50000)
            # plt.yscale('log')
            # plt.show()
            # hoge

            # Do stuff...
            # time.sleep(0.01)
            # Update Progress Bar
            printProgressBar(kk+1, mmax, prefix = 'Posterior SED', suffix = '', length = 40)


        # Get ionizing photon?
        # Qh = get_Qh(x0 * u('AA'), ytmp_noatn * u('erg/s/cm^2/AA'), zmc, cosmo=self.mb.cosmo)

        # Pack necessary objects;
        self.dict_model = {'ysum':ysum, 'x0':x0, 'ytmp':ytmp, 'ytmp_nl':ytmp_nl, 'ytmp_noatn':ytmp_noatn,
                           'x1_tot':x1_tot, 'xm_tmp':xm_tmp, 'ytmp_each':ytmp_each, 'ysump':ysump, 
                           'f_50_comp':f_50_comp, 
                           'Fuv':Fuv, 'Fuv2800':Fuv2800, 'Lbol':Lbol, 'Lir':Lir, 'Luv1600':Luv1600, 'Luv1600_nl':Luv1600_nl, 'Luv1600_noatn':Luv1600_noatn,
                           'betas':betas, 'UVJ':UVJ, 'AVs':AVs, 'nbeta_obs':nbeta_obs, 'beta_obs_percs':beta_obs_percs,
                           'xhis':_xhis, 'xhis_percs':np.percentile(_xhis, percs),
                           'MD50':MD50, 'TD50':TD50,
                           }
        if self.mb.f_dust:
            self.dict_model.update({
                'ytmp_dust':ytmp_dust,
                'ytmp_dust_full':ytmp_dust_full,
                'x1_dust_full':x1_dust_full,
                'model_tot':model_tot,
            })

        # File writing;
        tree_spec = self.write_files_sed(zbes, ndim_eff, scale, d_scale, percs=percs, nstep_plot=nstep_plot, 
                             wl_Luv_min=wl_Luv_min, wl_Luv_max=wl_Luv_max, SNlim=SNlim, wave_spec_max=self.wave_spec_max,
                             col_dat=col_dat, col_dia=col_dia,
                             show_noattn=show_noattn, f_fancyplot=f_fancyplot, f_fill=f_fill,
                             f_chind=MB.f_chind, f_exclude=f_exclude, f_plot_filter=f_plot_filter, f_label=f_label, 
                             verbose=verbose, taumodel=False, line_fluxes=results_line, line_fluxes_noatn=results_line_noatn)

        ####################
        ## Save
        ####################
        if figpdf:
            self._save_classic(self.mb.DIR_OUT + 'gsf_spec_' + self.mb.ID + '.pdf', dpi=dpi)
        else:
            self._save_classic(self.mb.DIR_OUT + 'gsf_spec_' + self.mb.ID + '.png', dpi=dpi)

        if return_figure:
            return self.axes['fig']

        self.axes['fig'].clear()
        plt.close(self.axes['fig'])

        # Clean;
        if clean_files:
            self._clean_files()

        return tree_spec
    
    
    def check_grism(self, NRbb_lim=100000):
        """"""
        x    = self.mb.dict['x']
        con0 = (self.mb.dict['NR']<1000)
        xg0  = x[con0]
        con1 = (self.mb.dict['NR']>=1000) & (self.mb.dict['NR']<2000) #& (fy/ey>SNlim)
        xg1  = x[con1]
        con2 = (self.mb.dict['NR']>=2000) & (self.mb.dict['NR']<NRbb_lim) #& (fy/ey>SNlim)
        xg2  = x[con2]
        if len(xg0)>0 or len(xg1)>0 or len(xg2)>0:
            self.f_grsm = True
            con_spec = (self.mb.dict['NR']<self.mb.NRbb_lim)
            self.wave_spec_max = np.nanmax(x[con_spec])
        else:
            self.f_grsm = False
            self.wave_spec_max = None
        return self.f_grsm, self.wave_spec_max


    def plot_sed_grism(self, zscl, d_scale, NRbb_lim=10000):
        """"""
        x    = self.mb.dict['x']
        fy   = self.mb.dict['fy']
        ey   = self.mb.dict['ey']
        con0 = (self.mb.dict['NR']<1000)
        xg0  = x[con0]
        fg0  = fy[con0]
        eg0  = ey[con0]
        con1 = (self.mb.dict['NR']>=1000) & (self.mb.dict['NR']<2000) #& (fy/ey>SNlim)
        xg1  = x[con1]
        fg1  = fy[con1]
        eg1  = ey[con1]
        con2 = (self.mb.dict['NR']>=2000) & (self.mb.dict['NR']<NRbb_lim) #& (fy/ey>SNlim)
        xg2  = x[con2]
        fg2  = fy[con2]
        eg2  = ey[con2]

        self.axes['ax2t'].errorbar(xg2, fg2 * c/np.square(xg2)/d_scale, yerr=eg2 * c/np.square(xg2)/d_scale, lw=0.5, color='#DF4E00', zorder=10, alpha=1., label='', capsize=0)
        self.axes['ax2t'].errorbar(xg1, fg1 * c/np.square(xg1)/d_scale, yerr=eg1 * c/np.square(xg1)/d_scale, lw=0.5, color='g', zorder=10, alpha=1., label='', capsize=0)
        self.axes['ax2t'].errorbar(xg0, fg0 * c/np.square(xg0)/d_scale, yerr=eg0 * c/np.square(xg0)/d_scale, lw=0.5, linestyle='', color='royalblue', zorder=10, alpha=1., label='', capsize=0)

        xgrism = np.concatenate([xg0,xg1,xg2])
        fgrism = np.concatenate([fg0,fg1,fg2])
        egrism = np.concatenate([eg0,eg1,eg2])
        con4000b = (xgrism/zscl>3400) & (xgrism/zscl<3800) & (fgrism>0) & (egrism>0)
        con4000r = (xgrism/zscl>4200) & (xgrism/zscl<5000) & (fgrism>0) & (egrism>0)
        _logger.debug('Median S/N at 3400-3800 AA: %s; at 4200-5000 AA: %s'%(np.median((fgrism/egrism)[con4000b]), np.median((fgrism/egrism)[con4000r])))

        # TEST;
        self.axes['ax1'].errorbar(xg2, fg2 * c/np.square(xg2)/d_scale, yerr=eg2 * c/np.square(xg2)/d_scale, lw=0.5, color='#DF4E00', zorder=10, alpha=1., label='', capsize=0)
        self.axes['ax1'].errorbar(xg1, fg1 * c/np.square(xg1)/d_scale, yerr=eg1 * c/np.square(xg1)/d_scale, lw=0.5, color='g', zorder=10, alpha=1., label='', capsize=0)
        self.axes['ax1'].errorbar(xg0, fg0 * c/np.square(xg0)/d_scale, yerr=eg0 * c/np.square(xg0)/d_scale, lw=0.5, linestyle='', color='royalblue', zorder=10, alpha=1., label='', capsize=0)

        self.mb.data['xg0'] = xg0
        self.mb.data['fg0'] = fg0
        self.mb.data['eg0'] = eg0
        self.mb.data['xg1'] = xg1
        self.mb.data['fg1'] = fg1
        self.mb.data['eg1'] = eg1
        self.mb.data['xg2'] = xg2
        self.mb.data['fg2'] = fg2
        self.mb.data['eg2'] = eg2
        return
    

    def get_weight(self, zbes, LW0=[]):
        """"""
        wht = self.mb.dict['fy'] * 0
        con_wht = (self.mb.dict['ey']>0)
        wht[con_wht] = 1./np.square(self.mb.dict['ey'][con_wht])
        wht3 = check_line_man(self.mb.dict['fy'], self.mb.dict['x'], wht, self.mb.dict['fy'], zbes, LW0)
        self.mb.dict['wht'] = wht
        self.mb.dict['wht3'] = wht3
        return wht, wht3


    def plot_sed_tau(self, flim=0.01, fil_path='./', scale=1e-19, figpdf=False, save_sed=True, 
        mmax=300, dust_model=0, DIR_TMP='./templates/', f_label=False, f_bbbox=False, verbose=False, f_silence=True, 
        f_fill=False, f_fancyplot=False, f_Alog=True, dpi=300, f_plot_filter=True, f_plot_resid=False, NRbb_lim=10000,
        f_apply_igm=True, show_noattn=False,
        lam_b=1350, lam_r=3000, x1min=4000,
        return_figure=False, percs=[16,50,84], 
        col_dat='r', col_dia='blue',
        lcb = '#4682b4', # line color, blue
        sigma=1.0, use_pickl=True,
        clean_files=True,
        ):
        '''
        Parameters
        ----------
        self.mb.SNlim : float
            SN limit to show flux or up lim in SED.
        f_chind : bool
            If include non-detection in chi2 calculation, using Sawicki12.
        mmax : int
            Nuself.mber of mcmc realization for plot. Not for calculation.
        f_fancy : bool
            plot each SED component.
        f_fill : bool
            if True, and so is f_fancy, fill each SED component.

        Returns
        -------
        plots
        '''
        self.mb.logger.info('Computing the posterior SED...')

        MB = self.mb
        fnc = self.mb.fnc
        age = self.mb.age
        self.f_plot_resid = f_plot_resid
        self.mb.meta_sed = {}
        
        nstep_plot = 1
        if self.mb.f_bpass:
            nstep_plot = 30

        SNlim = self.mb.SNlim

        ################
        # RF colors.
        c = self.mb.c
        m0set = self.mb.m0set
        Mpc_cm = self.mb.Mpc_cm
        
        ###########################
        # Open result file
        ###########################
        hdul = read_params(self.mb.DIR_OUT, self.mb.ID) 
        self._hdul = hdul
        
        ndim_eff = hdul[0].header['NDIM']
        vals = {}

        # Redshift MC
        zp16  = hdul[1].data['zmc'][0]
        zp50  = hdul[1].data['zmc'][1]
        zp84  = hdul[1].data['zmc'][2]
        vals['zmc'] = zp50

        # Stellar mass MC
        M16 = hdul[1].data['ms'][0]
        M50 = hdul[1].data['ms'][1]
        M84 = hdul[1].data['ms'][2]
        if verbose:
            _logger.debug('Total stellar mass is %.2e'%(M50))

        # Amplitude MC
        A50 = np.zeros(len(age), dtype=float)
        A16 = np.zeros(len(age), dtype=float)
        A84 = np.zeros(len(age), dtype=float)
        for aa in range(len(age)):
            A16[aa] = 10**hdul[1].data['A'+str(aa)][0]
            A50[aa] = 10**hdul[1].data['A'+str(aa)][1]
            A84[aa] = 10**hdul[1].data['A'+str(aa)][2]
            vals['A'+str(aa)] = np.log10(A50[aa])

        Asum  = np.sum(A50)

        # TAU MC
        # AGE MC
        TAU50 = np.zeros(len(age), dtype=float)
        TAU16 = np.zeros(len(age), dtype=float)
        TAU84 = np.zeros(len(age), dtype=float)
        AGE50 = np.zeros(len(age), dtype=float)
        AGE16 = np.zeros(len(age), dtype=float)
        AGE84 = np.zeros(len(age), dtype=float)
        for aa in range(len(age)):
            TAU16[aa] = 10**hdul[1].data['TAU'+str(aa)][0]
            TAU50[aa] = 10**hdul[1].data['TAU'+str(aa)][1]
            TAU84[aa] = 10**hdul[1].data['TAU'+str(aa)][2]
            AGE16[aa] = 10**hdul[1].data['AGE'+str(aa)][0]
            AGE50[aa] = 10**hdul[1].data['AGE'+str(aa)][1]
            AGE84[aa] = 10**hdul[1].data['AGE'+str(aa)][2]
            vals['TAU'+str(aa)] = np.log10(TAU50[aa])
            vals['AGE'+str(aa)] = np.log10(AGE50[aa])

        aa = 0
        Av16 = hdul[1].data['AV'+str(aa)][0]
        Av50 = hdul[1].data['AV'+str(aa)][1]
        Av84 = hdul[1].data['AV'+str(aa)][2]
        AAv = [Av50]
        vals['AV0'] = Av50

        Z50 = np.zeros(len(age), dtype=float)
        Z16 = np.zeros(len(age), dtype=float)
        Z84 = np.zeros(len(age), dtype=float)
        for aa in range(len(age)):
            Z16[aa] = hdul[1].data['Z'+str(aa)][0]
            Z50[aa] = hdul[1].data['Z'+str(aa)][1]
            Z84[aa] = hdul[1].data['Z'+str(aa)][2]
            vals['Z'+str(aa)] = Z50[aa]

        # FIR Dust;
        if self.mb.f_dust:
            MD16 = hdul[1].data['MDUST'][0]
            MD50 = hdul[1].data['MDUST'][1]
            MD84 = hdul[1].data['MDUST'][2]
            AD16 = hdul[1].data['ADUST'][0]
            AD50 = hdul[1].data['ADUST'][1]
            AD84 = hdul[1].data['ADUST'][2]
            TD16 = hdul[1].data['TDUST'][0]
            TD50 = hdul[1].data['TDUST'][1]
            TD84 = hdul[1].data['TDUST'][2]
            nTD16 = hdul[1].data['nTDUST'][0]
            nTD50 = hdul[1].data['nTDUST'][1]
            nTD84 = hdul[1].data['nTDUST'][2]
            DFILT = self.mb.inputs['FIR_FILTER'] # filter band string.
            DFILT = [x.strip() for x in DFILT.split(',')]
            # DFWFILT = fil_fwhm(DFILT, DIR_FILT)
            if verbose:
                _logger.debug('Total dust mass is %.2e'%(MD50))
            f_dust = True
        else:
            DFILT = []
            f_dust = False
            MD50 = 0
            TD50 = 0
        self.dfilts = DFILT

        Cz0 = hdul[0].header['Cz0']
        Cz1 = hdul[0].header['Cz1']
        Cz2 = hdul[0].header['Cz2']
        zbes = zp50 
        zscl = (1.+zbes)

        ###############################
        # Data taken from
        ###############################
        if self.mb.f_dust:
            self.mb.dict = self.mb.read_data(Cz0, Cz1, Cz2, zbes, add_fir=True)
        else:
            self.mb.dict = self.mb.read_data(Cz0, Cz1, Cz2, zbes)
        
        f_grsm, _ = self.check_grism(NRbb_lim=NRbb_lim)

        # Weight is set to zero for those no data (ey<0).
        self.get_weight(zbes)

        ######################
        # Mass-to-Light ratio.
        ######################
        af = self.mb.af
        sedpar = af['ML']
        try:
            self.isochrone = af['isochrone']
            self.library = af['library']
            self.nimf = af['nimf']
        except:
            self.isochrone = ''
            self.library = ''
            self.nimf = ''

        # Initiate figure;
        _ = self.define_axis_sed(f_grsm=f_grsm, f_dust=self.mb.f_dust, f_plot_filter=f_plot_filter)

        # Determine scale here;
        if scale == None:
            conbb_hs = (self.mb.dict['fybb']/self.mb.dict['eybb'] > SNlim)
            if len(self.mb.dict['fybb'][conbb_hs])>0:
                scale = 10**(int(np.log10(np.nanmax(self.mb.dict['fybb'][conbb_hs] * c / np.square(self.mb.dict['xbb'][conbb_hs])) / self.mb.d))) / 10
            else:
                scale = 1e-19
                self.mb.logger.info('no data point has SN > %.1f. Setting scale to %.1e'%(SNlim, scale))
        d_scale = self.mb.d * scale

        # Plot BB data points;
        _, _leng = self.plot_bb_sed(d_scale, SNlim, c=c, col_dat=col_dat, f_bbbox=f_bbbox, sigma=sigma)

        # Get beta from obs;
        # Detection and rest-frame;
        beta_obs_percs,nbeta_obs = self.get_uvbeta_obs(zp50, lam_b=lam_b, lam_r=lam_r, snlim=SNlim, d_scale=d_scale, percs=percs)

        # For any data removed fron fit (i.e. IRAC excess):
        f_exclude = self.plot_flux_excess(d_scale)

        #####################################
        # Open ascii file and stock to array.
        _ = self.setup_sed_library()

        if self.mb.f_dust:
            _, _, y0d_cut, y0d, x0d = self.plot_dust_sed(AD50, nTD50, zp50, c=c, d_scale=d_scale, SNlim=SNlim)

        #
        # This is for UVJ color time evolution.
        #
        Asum = np.sum(A50[:])

        # Get total templates
        y0p, _ = self.mb.fnc.get_template(vals, f_val=False, check_bound=False)
        y0, x0 = self.mb.fnc.get_template(vals, f_val=False, check_bound=False, lib_all=True)

        ysum = y0
        f_50_comp = y0 * c / np.square(x0) /d_scale

        ysump = y0p
        nopt = len(ysump)

        if f_dust:
            ysump[:] += y0d_cut[:nopt]
            ysump = np.append(ysump,y0d_cut[nopt:])
            f_50_comp_dust = y0d * c / np.square(x0d) /d_scale

        if self.mb.fneb: 
            # Only at one age pixel;
            y0p, x0p = self.mb.fnc.get_template(vals, f_val=False, check_bound=False, f_neb=True)
            y0_r, x0_tmp = self.mb.fnc.get_template(vals, f_val=False, check_bound=False, f_neb=True, lib_all=True)
            ysum += y0_r
            ysump[:nopt] += y0p

        # Plot each best fit:
        vals_each = vals.copy()
        for aa in range(len(age)):
            vals_each['A%d'%aa] = -99
        for aa in range(len(age)):
            vals_each['A%d'%aa] = vals['A%d'%aa]
            y0tmp, x0tmp = self.mb.fnc.get_template(vals_each, f_val=False, check_bound=False, lib_all=True)
            if aa == 0:
                y0keep = y0tmp
            else:
                y0keep += y0tmp
            self.axes['ax1'].plot(x0tmp, y0tmp * c / np.square(x0tmp) /d_scale, linestyle='--', lw=0.5, color=self.col[aa])
            vals_each['A%d'%aa] = 0

        # Plot best fit;
        self.axes['ax1'].plot(x0, f_50_comp, linestyle='-', lw=0.5, color='k')

        #############
        # Main result
        #############
        if self.mb.has_photometry:
            conbb_ymax = (self.mb.dict['xbb']>0) & (self.mb.dict['fybb']>0) & (self.mb.dict['eybb']>0) & (self.mb.dict['fybb']/self.mb.dict['eybb']>SNlim)
            if len(self.mb.dict['fybb'][conbb_ymax]):
                ymax = np.nanmax(self.mb.dict['fybb'][conbb_ymax]*c/np.square(self.mb.dict['xbb'][conbb_ymax])/d_scale) * 1.6
            else:
                ymax = np.nanmax(self.mb.dict['fybb']*c/np.square(self.mb.dict['xbb'])/d_scale) * 1.6
        else:
            ymax = None

        x1max = 100000
        if self.mb.has_photometry:
            if x1max < np.nanmax(self.mb.dict['xbb']):
                x1max = np.nanmax(self.mb.dict['xbb']) * 1.5
            if len(self.mb.dict['fybb'][conbb_ymax]):
                if x1min > np.nanmin(self.mb.dict['xbb'][conbb_ymax]):
                    x1min = np.nanmin(self.mb.dict['xbb'][conbb_ymax]) / 1.5
        else:
            x1min = 2000
        self.mb.dict['x1min'], self.mb.dict['x1max'], self.mb.dict['ymax'] = x1min, x1max, ymax

        #############
        # Plot
        #############
        ms = np.zeros(len(age), dtype=float)
        af = self.mb.af
        sedpar = af['ML']

        eAAl = np.zeros(len(age),dtype=float)
        eAAu = np.zeros(len(age),dtype=float)
        eAMl = np.zeros(len(age),dtype=float)
        eAMu = np.zeros(len(age),dtype=float)
        MSsum = np.sum(ms)
        Asum = np.sum(A50)
        A50 /= Asum
        A16 /= Asum
        A84 /= Asum

        AM50 = A50 * M50 * ms / MSsum
        CM = M50/np.sum(AM50)

        AM50 = A50 * M50 * ms / MSsum * CM
        AM16 = A16 * M50 * ms / MSsum * CM
        AM84 = A84 * M50 * ms / MSsum * CM

        AC50 = A50 * 0 # Cumulative
        for ii in range(len(A50)):
            eAAl[ii] = A50[ii] - A16[ii]
            eAAu[ii] = A84[ii] - A50[ii]
            eAMl[ii] = AM50[ii] - AM16[ii]
            eAMu[ii] = AM84[ii] - AM50[ii]
            AC50[ii] = np.sum(AM50[ii:])

        ####################
        # For cosmology
        ####################
        self.DL = self.mb.cosmo.luminosity_distance(zbes).value * Mpc_cm
        if f_grsm:
            _logger.debug('write_lines needs to be revised.')
            PLOT.write_lines(self.mb.ID, zbes, DIR_OUT=self.mb.DIR_OUT)

        ##########################
        # Zoom in Line regions
        ##########################
        if f_grsm:
            self.plot_sed_grism(zscl, d_scale, NRbb_lim=NRbb_lim)

        #
        # From MCMC chain
        #
        ndim, Nburn, samples = PLOT.read_mcmc_chain(self.mb.ID, samplepath=self.mb.DIR_OUT, use_pickl=use_pickl)

        # Saved template;
        ytmp = np.zeros((mmax,len(ysum)), dtype=float)
        # Each age template per sample: used only by the fancy plot (f_fancyplot), and large
        # (samples x wavelengths x ages), so kept only then.
        keep_each = bool(f_fancyplot)
        ytmp_each = np.zeros((mmax,len(ysum),len(age)), dtype=float) if keep_each else None
        ytmp_nl = np.zeros((mmax,len(ysum)), dtype=float) # no line
        ytmp_noatn = np.zeros((mmax,len(ysum)), dtype=float) # no attenuation

        # MUV;
        Fuv = np.zeros(mmax, dtype=float) # For Muv
        wl_Luv_min = 1500
        wl_Luv_max = 2800
        Luv1600 = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Luv1600_nl = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Luv1600_noatn = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Fuv2800 = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        Lbol = np.zeros(mmax, dtype=float) # For bolometric L
        Lir = np.zeros(mmax, dtype=float) # For L(8-1000um)
        UVJ = np.zeros((mmax,4), dtype=float) # For UVJ color;
        Cmznu = 10**((48.6+m0set)/(-2.5)) # Conversion from m0_25 to fnu
        betas = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        AVs = np.zeros(mmax, dtype=float) # For Fuv(1500-2800)
        _xhis = np.zeros(mmax, dtype=float)
        results_line = None
        results_line_noatn = None

        # From random chain;
        for kk in range(0,mmax,1):
            nr = np.random.randint(Nburn, len(samples['A%d'%self.mb.aamin[0]]))

            if self.mb.fxhi:
                xhi = samples['xhi'][nr]
            else:
                xhi = self.mb.x_HI_input
            _xhis[kk] = xhi

            if self.mb.has_AVFIX:
                Av_tmp = self.mb.AVFIX
            else:
                try:
                    Av_tmp = samples['AV0'][nr]
                except:
                    Av_tmp = samples['AV'][nr]
            vals['AV0'] = Av_tmp
            AVs[kk] = Av_tmp

            try:
                zmc = samples['zmc'][nr]
            except:
                zmc = zbes
            vals['zmc'] = zmc

            # Tau model;
            vals['TAU0'] = samples['TAU0'][nr]
            vals['AGE0'] = samples['AGE0'][nr]

            for ss in self.mb.aamin:
                try:
                    AA_tmp = 10**samples['A'+str(ss)][nr]
                except:
                    AA_tmp = 0
                vals['A%d'%ss] = np.log10(AA_tmp)

                if ss == 0 or self.mb.ZEVOL:
                    try:
                        ZZtmp = samples['Z%d'%ss][nr]
                    except:
                        ZZtmp = self.mb.ZFIX
                    vals['Z%d'%ss] = ZZtmp

            mod0_tmp, xm_tmp = self.mb.fnc.get_template(vals, f_val=False, check_bound=False, lib_all=True)
            fm_tmp = mod0_tmp.copy()
            fm_tmp_nl = mod0_tmp.copy()
            fm_tmp_noatn, _ = self.mb.fnc.get_template(vals, f_val=False, check_bound=False, lib_all=True, f_apply_igm=False)

            if self.mb.fneb:
                Aneb_tmp = 10**samples['Aneb'][nr]
                if not self.mb.logUFIX == None:
                    logU_tmp = self.mb.logUFIX
                else:
                    logU_tmp = samples['logU'][nr]

                mod0_tmp, _ = fnc.get_template_single(Aneb_tmp, Av_tmp, vals['TAU0'], vals['AGE0'], ZZtmp, zmc, self.mb.lib_neb_all, logU=logU_tmp, f_apply_igm=f_apply_igm, xhi=xhi)

                fm_tmp += mod0_tmp
                # Make no emission line template;
                mod0_tmp_nl, _ = fnc.get_template_single(0, Av_tmp, vals['TAU0'], vals['AGE0'], ZZtmp, zmc, self.mb.lib_neb_all, logU=logU_tmp, f_apply_igm=f_apply_igm, xhi=xhi)
                fm_tmp_nl += mod0_tmp_nl

                # Nebular, attenuation free template;
                mod0_tmp_noatn, _ = fnc.get_template_single(Aneb_tmp, Av_tmp, vals['TAU0'], vals['AGE0'], ZZtmp, zmc, self.mb.lib_neb_all, logU=logU_tmp, f_apply_dust=False, f_apply_igm=False, xhi=xhi)
                fm_tmp_noatn += mod0_tmp_noatn

            #
            # Dust component;
            #
            if f_dust:
                # TBD; can this be a function?
                if kk == 0:
                    par = Parameters()
                    par.add('MDUST',value=samples['MDUST'][nr])
                    try:
                        par.add('TDUST',value=samples['TDUST'][nr])
                    except:
                        par.add('TDUST',value=0)

                par['MDUST'].value = samples['MDUST'][nr]
                if not self.mb.TDUSTFIX == None:
                    par['TDUST'].value = self.mb.NTDUST
                else:
                    par['TDUST'].value = samples['TDUST'][nr]

                model_dust, x1_dust = fnc.tmp04_dust(par.valuesdict())
                model_dust_full, x1_dust_full = fnc.tmp04_dust(par.valuesdict(), return_full=True)
                # print(par['MDUST'].value, samples['MDUST'][nr], np.nanmax(model_dust_full * c/np.square(x1_dust_full)/d_scale))

                if kk == 0:
                    deldt = (x1_dust[1] - x1_dust[0])
                    x1_tot = np.append(xm_tmp,np.arange(np.max(xm_tmp),np.max(x1_dust)*2,deldt))
                    _diff_wl = np.diff(x1_tot / (1+zmc))
                    # Redefine??
                    ytmp = np.zeros((mmax,len(x1_tot)), dtype=float)
                    ytmp_nl = np.zeros((mmax,len(x1_tot)), dtype=float)
                    ytmp_noatn = np.zeros((mmax,len(x1_tot)), dtype=float)
                    ytmp_dust = np.zeros((mmax,len(x1_dust)), dtype=float)
                    ytmp_dust_full = np.zeros((mmax,len(model_dust_full)), dtype=float)

                ytmp_dust[kk,:] = model_dust * c/np.square(x1_dust)/d_scale
                ytmp_dust_full[kk,:] = model_dust_full * c/np.square(x1_dust_full)/d_scale # flambda * 1e-20

                fint = interpolate.interp1d(x1_dust, model_dust, kind='nearest', fill_value="extrapolate")
                flux_dust_tmp = fint(x1_tot)
                # flux_dust_tmp = np.interp(x1_tot,x1_dust,model_dust)

                fint = interpolate.interp1d(xm_tmp,fm_tmp, kind='nearest', fill_value="extrapolate")
                flux_stel_tmp = fint(x1_tot)
                model_tot = flux_stel_tmp + flux_dust_tmp

                fint = interpolate.interp1d(xm_tmp,fm_tmp_nl, kind='nearest', fill_value="extrapolate")
                flux_stel_tmp = fint(x1_tot)
                model_tot_nl = flux_stel_tmp + flux_dust_tmp
                # model_tot_nl = np.interp(x1_tot,xx_tmp,fm_tmp_nl) + flux_dust_tmp

                fint = interpolate.interp1d(xm_tmp,fm_tmp_noatn, kind='nearest', fill_value="extrapolate")
                flux_stel_tmp = fint(x1_tot)
                model_tot_noatn = flux_stel_tmp + flux_dust_tmp
                # model_tot_noatn = np.interp(x1_tot,xx_tmp,fm_tmp_noatn) + flux_dust_tmp

                ytmp[kk,:] = model_tot[:] * c/np.square(x1_tot[:])/d_scale
                ytmp_nl[kk,:] = model_tot_nl[:] * c/np.square(x1_tot[:])/d_scale
                ytmp_noatn[kk,:] = model_tot_noatn[:] * c/np.square(x1_tot[:])/d_scale

            else:
                x1_tot = xm_tmp
                _diff_wl = np.diff(x1_tot)
                conv = c / np.square(xm_tmp[:]) / d_scale # fnu to flambda (scaled), once per sample
                ytmp[kk,:] = fm_tmp[:] * conv
                ytmp_nl[kk,:] = fm_tmp_nl[:] * conv
                ytmp_noatn[kk,:] = fm_tmp_noatn[:] * conv
                model_tot = x1_tot
                
            # plot random sed;
            plot_mc = True
            if plot_mc:
                self.axes['ax1'].plot(x1_tot, ytmp[kk,:], '-', lw=1, color='gray', zorder=-2, alpha=0.02)

            # Get FUV and etc;
            Fuv[kk], Fuv2800[kk], Lir[kk], Luv1600[kk], Luv1600_nl[kk], Luv1600_noatn[kk], betas[kk], UVJ[kk,:] = self.get_rf_sed(
                x1_tot, ytmp[kk,:], ytmp_nl[kk,:], ytmp_noatn[kk,:], scale, d_scale, Cmznu,
                lam_b=lam_b, lam_r=lam_r, wl_Luv_min=wl_Luv_min, wl_Luv_max=wl_Luv_max
                )
            Lbol[kk] = np.nansum( (ytmp[kk,:]*scale / (1+zmc) * (4 * np.pi * self.DL**2))[:-1] * _diff_wl) / self.mb.Lsun

            results_line = get_line_flux(x1_tot, (ytmp[kk,:])*scale, zmc, 
                                              lines=self.lines_dict, 
                                              results=results_line, 
                                              fl_noline=None)#ytmp_nl[kk,:]*scale)
            results_line_noatn = get_line_flux(x1_tot, (ytmp_noatn[kk,:])*scale, zmc, 
                                              lines=self.lines_dict, 
                                              results=results_line_noatn, 
                                              fl_noline=None)#ytmp_nl[kk,:]*scale)

            # Do stuff...
            # time.sleep(0.01)
            # Update Progress Bar
            printProgressBar(kk+1, mmax, prefix = 'Posterior SED', suffix = '', length = 40)


        # Pack necessary objects;
        self.dict_model = {'ysum':ysum, 'x0':x0, 'ytmp':ytmp, 'ytmp_nl':ytmp_nl, 'ytmp_noatn':ytmp_noatn,
                           'x1_tot':x1_tot, 'xm_tmp':xm_tmp, 'ytmp_each':ytmp_each, 'ysump':ysump, 
                           'f_50_comp':f_50_comp,
                           'Fuv':Fuv, 'Fuv2800':Fuv2800, 'Lbol':Lbol, 'Lir':Lir, 'Luv1600':Luv1600, 'Luv1600_nl':Luv1600_nl, 'Luv1600_noatn':Luv1600_noatn,
                           'betas':betas, 'UVJ':UVJ, 'AVs':AVs, 'nbeta_obs':nbeta_obs, 'beta_obs_percs':beta_obs_percs,
                           'xhis':_xhis, 'xhis_percs':np.percentile(_xhis, percs),
                           'MD50':MD50, 'TD50':TD50,
                           }
        if self.mb.f_dust:
            self.dict_model.update({
                'ytmp_dust':ytmp_dust,
                'ytmp_dust_full':ytmp_dust_full,
                'x1_dust_full':x1_dust_full, 
                'model_tot':model_tot,
            })

        # File writing;
        tree_spec = self.write_files_sed(zbes, ndim_eff, scale, d_scale, percs=percs, nstep_plot=nstep_plot, 
                             wl_Luv_min=wl_Luv_min, wl_Luv_max=wl_Luv_max, SNlim=SNlim, wave_spec_max=self.wave_spec_max,
                             col_dat=col_dat, col_dia=col_dia,
                             show_noattn=show_noattn, f_fancyplot=f_fancyplot, f_fill=f_fill,
                             f_chind=MB.f_chind, f_exclude=f_exclude, f_plot_filter=f_plot_filter, f_label=f_label, 
                             verbose=verbose, taumodel=True, line_fluxes=results_line, line_fluxes_noatn=results_line_noatn)

        ####################
        ## Save
        ####################
        if figpdf:
            self._save_classic(self.mb.DIR_OUT + 'gsf_spec_' + self.mb.ID + '.pdf', dpi=dpi)
        else:
            self._save_classic(self.mb.DIR_OUT + 'gsf_spec_' + self.mb.ID + '.png', dpi=dpi)

        if return_figure:
            return self.axes['fig']

        self.axes['fig'].clear()
        plt.close(self.axes['fig'])

        # Clean;
        if clean_files:
            self._clean_files()

        return tree_spec


    def plot_bb_sed(self, d_scale, SNlim, c=3e5, col_dat = 'r', f_bbbox=False, sigma=1.0):
        """"""
        xbb, fybb, eybb, exbb, NRbb = self.mb.dict['xbb'], self.mb.dict['fybb'], self.mb.dict['eybb'], self.mb.dict['exbb'], self.mb.dict['NRbb']
        #######################################
        # D.Kelson like Box for BB photometry
        #######################################
        # Arrow length for upper limits; set here so that it is defined in both modes.
        conbb_hs = (fybb/eybb>SNlim)
        if len(fybb[conbb_hs]):
            leng = np.nanmax(fybb[conbb_hs] * c / np.square(xbb[conbb_hs]) /d_scale) * 0.05 #0.2
        else:
            leng = None

        if f_bbbox:
            for ii in range(len(xbb)):
                if eybb[ii]<100 and fybb[ii]/eybb[ii]>1:
                    xx = [xbb[ii]-exbb[ii],xbb[ii]-exbb[ii]]
                    yy = [(fybb[ii]-eybb[ii])*c/np.square(xbb[ii])/d_scale, (fybb[ii]+eybb[ii])*c/np.square(xbb[ii])/d_scale]
                    self.axes['ax1'].plot(xx, yy, color='k', linestyle='-', linewidth=0.5, zorder=3)
                    xx = [xbb[ii]+exbb[ii],xbb[ii]+exbb[ii]]
                    yy = [(fybb[ii]-eybb[ii])*c/np.square(xbb[ii])/d_scale, (fybb[ii]+eybb[ii])*c/np.square(xbb[ii])/d_scale]
                    self.axes['ax1'].plot(xx, yy, color='k', linestyle='-', linewidth=0.5, zorder=3)
                    xx = [xbb[ii]-exbb[ii],xbb[ii]+exbb[ii]]
                    yy = [(fybb[ii]-eybb[ii])*c/np.square(xbb[ii])/d_scale, (fybb[ii]-eybb[ii])*c/np.square(xbb[ii])/d_scale]
                    self.axes['ax1'].plot(xx, yy, color='k', linestyle='-', linewidth=0.5, zorder=3)
                    xx = [xbb[ii]-exbb[ii],xbb[ii]+exbb[ii]]
                    yy = [(fybb[ii]+eybb[ii])*c/np.square(xbb[ii])/d_scale, (fybb[ii]+eybb[ii])*c/np.square(xbb[ii])/d_scale]
                    self.axes['ax1'].plot(xx, yy, color='k', linestyle='-', linewidth=0.5, zorder=3)
        else: # Normal BB plot;
            # Detection;
            self.axes['ax1'].errorbar(xbb[conbb_hs], fybb[conbb_hs] * c / np.square(xbb[conbb_hs]) /d_scale, \
            yerr=eybb[conbb_hs]*c/np.square(xbb[conbb_hs])/d_scale, color='k', linestyle='', linewidth=0.5, zorder=4)
            self.axes['ax1'].plot(xbb[conbb_hs], fybb[conbb_hs] * c / np.square(xbb[conbb_hs]) /d_scale, \
            marker='.', color=col_dat, linestyle='', linewidth=0, zorder=4, ms=8)#, label='Obs.(BB)')
            try:
                # For any data removed fron fit (i.e. IRAC excess):
                #data_ex = ascii.read(DIR_TMP + 'bb_obs_' + ID + '_removed.cat')
                NR_ex = self.mb.data['bb_obs_removed']['NR']# data_ex['col1']
            except:
                NR_ex = []

            # Upperlim;
            conebb_ls = (fybb/eybb<=SNlim) & (eybb>0)
            
            for ii in range(len(xbb)):
                if NRbb[ii] in NR_ex[:]:
                    conebb_ls[ii] = False

            self.axes['ax1'].errorbar(xbb[conebb_ls], eybb[conebb_ls] * c / np.square(xbb[conebb_ls]) /d_scale * sigma, yerr=leng,\
                uplims=eybb[conebb_ls] * c / np.square(xbb[conebb_ls]) /d_scale * sigma, linestyle='', color=col_dat, marker='', ms=4, label='', zorder=4, capsize=3)

        self.leng = leng
        self.sigma = sigma
        return self.axes['ax1'], leng


    def setup_sed_library(self):
        """"""
        self.mb.lib = self.mb.fnc.open_spec_fits(fall=0)
        self.mb.lib_all = self.mb.fnc.open_spec_fits(fall=1, orig=True)
        if self.mb.f_dust:
            self.mb.lib_dust = self.mb.fnc.open_spec_dust_fits(fall=0)
            self.mb.lib_dust_all = self.mb.fnc.open_spec_dust_fits(fall=1)
        if self.mb.fneb:
            self.mb.lib_neb = self.mb.fnc.open_spec_fits(fall=0, f_neb=True)
            self.mb.lib_neb_all = self.mb.fnc.open_spec_fits(fall=1, orig=True, f_neb=True)
        if self.mb.fagn:
            self.mb.lib_agn = self.mb.fnc.open_spec_fits(fall=0, f_agn=True)
            self.mb.lib_agn_all = self.mb.fnc.open_spec_fits(fall=1, orig=True, f_agn=True)
        return self.mb


    @staticmethod
    def write_lines(ID, zbes, R_grs=45, dw=4, umag=1.0, ldw = 7, DIR_OUT='./'):
        '''
        TBD
        '''
        dlw = R_grs * dw # Can affect the SFR.
        
        ###################################
        # To add lines in the plot,
        # ,manually edit the following file
        # so as Fcont50 have >0.
        ###################################
        flw = open(DIR_OUT + ID + '_lines_fit.txt', 'w')
        flw.write('# LW flux_line eflux_line flux_cont EW eEW L_line eL_line\n')
        flw.write('# (AA) (Flam_1e-18) (Flam_1e-18) (Flam_1e-18) (AA) (AA) (erg/s) (erg/s)\n')
        flw.write('# Error in EW is 1sigma, by pm eflux_line.\n')
        flw.write('# If EW=-99, it means gaussian fit failed.\n')
        flw.write('# and flux is the sum of excess at WL pm %.1f AA.\n'%(dlw))
        flw.write('# Magnification is corrected; mu=%.3f\n'%(umag))
        try:
            fl = np.loadtxt(DIR_OUT + 'table_' + ID + '_lines.txt', comments='#')
            LW      = fl[:,2]
            Fcont50 = fl[:,3]
            Fline50 = fl[:,6]
            for ii in range(len(LW)):
                if Fcont50[ii] > 0:
                    WL = LW[ii] * (1.+zbes)
                    if ii == 7:
                        contmp = (x > WL - dlw) & (x < WL + dlw*1.5)
                    else:
                        contmp = (x > WL - dlw) & (x < WL + dlw)
                    FLW[ii] = 1

                    xx   = x[contmp]
                    yy   = (fy - ysum_cut)[contmp]
                    eyy  = ey[contmp]
                    yy2  = (ysum_cut)[contmp]

                    xyzip = zip(xx,yy,eyy,yy2)
                    xyzip = sorted(xyzip)

                    xxs  = np.array([p1 for p1,p2,p3,p4 in xyzip])
                    yys  = np.array([p2 for p1,p2,p3,p4 in xyzip])
                    eyys = np.array([p3 for p1,p2,p3,p4 in xyzip])
                    yy2s = np.array([p4 for p1,p2,p3,p4 in xyzip])

                    flux = np.zeros(len(xxs), dtype=float)
                    efl  = np.zeros(len(xxs), dtype=float)
                    for ff in range(len(xxs)):
                        flux[ff] = yy2s[ff]/np.square(xxs[ff]) * c/d_scale
                        efl[ff]  = np.square(eyys[ff]/np.square(xxs[ff]) * c/d_scale)

                    fmed = np.median(flux) # Median of continuum, model flux
                    esum = np.sqrt(simps(efl, xxs))

                    try:
                        popt,pcov = curve_fit(gaus,xxs,yys,p0=[Fline50[ii],WL,10],sigma=eyys)
                        xxss = xxs/zscl

                        if ii == 7:
                            popt,pcov = curve_fit(gaus,xxs,yys,p0=[Fline50[ii],WL+20,10],sigma=eyys)
                            xxss = xxs/zscl

                        if f_grsm:
                            ax2t.plot(xxs/zscl, (gaus(xxs,*popt)+yy2s) * c/np.square(xxs)/d_scale, '#4682b4', linestyle='-', linewidth=1, alpha=0.8, zorder=20)

                        I1 = simps((gaus(xxs,*popt)) * c/np.square(xxs)/d_scale, xxs)
                        I2 = I1 - simps((gaus(xxs,*popt)) * c/np.square(xxs)/d_scale, xxs)
                        fline = I1

                        Flum = fline*Cons*1e-18 # luminosity in erg/s.
                        elum = esum *Cons*1e-18 # luminosity in erg/s.
                        SFR  = Flum * 6.58*1e-42
                        _logger.debug('SFR is %s'%(SFR/umag))
                        EW_tmp   = simps( ((gaus(xxs,*popt)) * c/np.square(xxs)/d_scale)/yy2s, xxs)
                        EW_tmp_u = simps( ((gaus(xxs,*popt) + eyys/np.sqrt(len(xxs))) * c/np.square(xxs)/d_scale)/yy2s, xxs)

                        if ii == 7:
                            contmp2 = (xxs/zscl>4320.) & (xxs/zscl<4380.)
                            popt,pcov = curve_fit(gaus,xxs[contmp2], yys[contmp2], p0=[Fline50[ii],WL,10], sigma=eyys[contmp2])

                            I1 = simps((gaus(xxs[contmp2],*popt)) * c/np.square(xxs[contmp2])/d_scale, xxs[contmp2])
                            I2 = I1 - simps((gaus(xxs[contmp2],*popt)) * c/np.square(xxs[contmp2])/d_scale, xxs[contmp2])
                            fline = I1

                            Flum = fline*Cons*1e-18 # luminosity in erg/s.
                            elum = esum *Cons*1e-18 # luminosity in erg/s.
                            SFR  = Flum * 6.58*1e-42
                            _logger.debug('SFR, updated, is %s'%(SFR/umag))
                            EW_tmp   = simps( ((gaus(xxs[contmp2],*popt)) * c/np.square(xxs[contmp2])/d_scale)/yy2s[contmp2], xxs[contmp2])
                            EW_tmp_u = simps( ((gaus(xxs[contmp2],*popt) + eyys[contmp2]/np.sqrt(len(xxs[contmp2]))) * c/np.square(xxs[contmp2])/d_scale)/yy2s[contmp2], xxs[contmp2])

                        flw.write('%d %.2f %.2f %.2f %.2f %.2f %.2e %.2e %.2f\n'%(LW[ii],fline/umag, esum/umag, fmed/umag, EW_tmp,(EW_tmp_u-EW_tmp), Flum*1e-18/umag, elum*1e-18/umag, SFR/umag))

                    except Exception:
                        fsum = np.zeros(len(xxs))
                        for ff in range(len(fsum)):
                            fsum[ff] = (yys[ff]+yy2s[ff])/np.square(xxs[ff])

                        fline = np.sum(fsum) /d_scale*c
                        flw.write('%d %.2f %.2f %.2f %d %d %d %d %d\n'%(LW[ii],fline,esum,fmed, -99, 0, -99, 0, 0))
                        pass

        except:
            pass
        flw.close()


    @staticmethod
    def read_mcmc_chain(ID, samplepath='', use_pickl=True):
        '''Posterior samples of `ID` from `samplepath` (`use_pickl` is ignored; kept for compatibility).'''
        data = read_chain(samplepath, ID)

        try:
            ndim   = data['ndim']     # By default, use ndim and burnin values contained in the cpkl file, if present.
            burnin = data['burnin']
            nmc    = data['niter']
            nwalk  = data['nwalkers']
            Nburn  = burnin
            if use_pickl:
                samples = data['chain'][:]
            else:
                samples = data['chain']
            return ndim, Nburn, samples
        except:
            msg = 'Could not read the chain from the cpkl file.'
            print_err(msg, exit=False)
            return False, False, False


    def show_chi2(self, hdul, ysump, wht3, ndim_eff, SNlim=3, f_chind=True, f_exclude=False):
        """ based on Sawick12 """
        fy, ey, x = self.mb.dict['fy'], self.mb.dict['ey'], self.mb.dict['x']
        x_ex = self.mb.dict['x_ex']

        if f_chind:
            conw = (wht3>0) & (ey>0) & (fy/ey>SNlim)
        else:
            conw = (wht3>0) & (ey>0) & (fy/ey>SNlim)

        try:
            logf = hdul[1].data['logf'][1]
            ey_revised = np.sqrt(ey**2+ ysump**2 * np.exp(logf)**2)
        except:
            ey_revised = ey

        resid = ((fy-ysump) / ey_revised)[conw]
        chi2 = np.sum(resid**2)

        f_ex = np.zeros(len(fy), 'int')
        if f_exclude:
            for ii in range(len(fy)):
                if x[ii] in x_ex:
                    f_ex[ii] = 1

        con_up = (ey>0) & (fy/ey<=SNlim) & (f_ex == 0)
        chi_nd = 0.0
        if f_chind:
            # SKIPFILT bands are limited at their measured flux, which is stored as their error.
            NR = self.mb.dict['NR'] if 'NR' in self.mb.dict else np.zeros(len(fy))
            removed = (getattr(self.mb, 'data', None) or {}).get('bb_obs_removed')
            nsigma = np.full(len(fy), float(SNlim))
            if removed is not None:
                nsigma[np.isin(np.asarray(NR), np.asarray(removed['NR']))] = 1.0
            chi_nd = _chi_nondetection(ey_revised[con_up], ysump[con_up], nsigma[con_up])

        # Number of degree;
        con_nod = (wht3>0) & (ey>0) #& (fy/ey>SNlim)
        nod = int(len(wht3[con_nod])-ndim_eff)

        # BIC
        from astropy.stats.info_theory import bayesian_info_criterion
        from astropy.stats import akaike_info_criterion
        if f_chind and len(fy[con_up])>0:
            lnlike = -0.5 * (np.sum(resid**2) - 2 * chi_nd)
        else:
            lnlike = -0.5 * (np.sum(resid**2))
        try:
            bic = bayesian_info_criterion(lnlike, ndim_eff, len(wht3[conw]))
        except:
            _logger.warning('BIC calculation failed; set to -99.')
            bic = -99
        try:
            aic = akaike_info_criterion(lnlike, ndim_eff, len(wht3[conw]))
        except:
            _logger.warning('AIC calculation failed; set to -99.')
            aic = -99

        if nod>0:
            fin_chi2 = (chi2 - 2 * chi_nd) / nod
        else:
            fin_chi2 = -99
        n_nd = len(ey[con_up]) if f_chind else 0
        _logger.debug('Posterior model: chi2/nu = %.2f (chi2 = %.1f; %d detections, %d non-detections, %d parameters); BIC = %.1f, AIC = %.1f'%(
            fin_chi2, chi2 - 2 * chi_nd, len(wht3[conw]), n_nd, ndim_eff, bic, aic))

        return chi2, conw, con_up, chi_nd, nod, fin_chi2, bic, aic


    def plot_bbmodel_sed(self, zbes, x1_tot, ytmp16, ytmp50, ytmp84, 
                         SFILT, DFILT, DIR_FILT, scale, d_scale, DL, leng, sigma, 
                         SNlim=2, c=3e5, col_dat='r', col_dia='blue'):
        """"""
        xbb, fybb, eybb, x_ex, fy_ex, ey_ex = self.mb.dict['xbb'], self.mb.dict['fybb'], self.mb.dict['eybb'], self.mb.dict['x_ex'], self.mb.dict['fy_ex'], self.mb.dict['ey_ex']

        # EW from excess bands; computed only for the non-FIR case below.
        EW16, EW50, EW84, EW50_er1, EW50_er2, cnt16, cnt50, cnt84, L16, L50, L84 = None, None, None, None, None, None, None, None, None, None, None
        ew_label = []

        if self.mb.f_dust:
            ALLFILT = np.append(SFILT,DFILT)
            lbb, fbb, lfwhm = filconv(ALLFILT, x1_tot, ytmp50, DIR_FILT, fw=True, MB=self.mb, f_regist=False)
            lbb, fbb16, lfwhm = filconv(ALLFILT, x1_tot, ytmp16, DIR_FILT, fw=True, MB=self.mb, f_regist=False)
            lbb, fbb84, lfwhm = filconv(ALLFILT, x1_tot, ytmp84, DIR_FILT, fw=True, MB=self.mb, f_regist=False)

            self.axes['ax1'].plot(x1_tot, ytmp50, '--', lw=0.5, color='purple', zorder=-1, label='')
            self.axes['ax3t'].plot(x1_tot, ytmp50, '--', lw=0.5, color='purple', zorder=-1, label='')

            iix = []
            for ii in range(len(fbb)):
                iix.append(ii)
            con_sed = ()
            self.axes['ax1'].scatter(lbb[iix][con_sed], fbb[iix][con_sed], lw=0.5, color='none', edgecolor=col_dia, zorder=3, alpha=1.0, marker='d', s=50)

            # plot FIR range;
            self.axes['ax3t'].scatter(lbb, fbb, lw=0.5, color='none', edgecolor=col_dia, \
            zorder=2, alpha=1.0, marker='d', s=50)

        else:
            lbb, fbb, lfwhm = filconv(SFILT, x1_tot, ytmp50, DIR_FILT, fw=True, MB=self.mb, f_regist=False)
            lbb, fbb16, lfwhm = filconv(SFILT, x1_tot, ytmp16, DIR_FILT, fw=True, MB=self.mb, f_regist=False)
            lbb, fbb84, lfwhm = filconv(SFILT, x1_tot, ytmp84, DIR_FILT, fw=True, MB=self.mb, f_regist=False)

            iix = []
            for ii in range(len(fbb)):
                iix.append(np.argmin(np.abs(lbb[ii]-xbb[:])))
            con_sed = (eybb>0)
            self.axes['ax1'].scatter(lbb[iix][con_sed], fbb[iix][con_sed], lw=0.5, color='none', edgecolor=col_dia, zorder=3, alpha=1.0, marker='d', s=50)

            if self.f_plot_resid:
                axes = self.axes['axes']
                conbb_hs = (fybb/eybb>SNlim)
                axes['B'].scatter(lbb[iix][conbb_hs], ((fybb*c/np.square(xbb)/d_scale - fbb)/(eybb*c/np.square(xbb)/d_scale))[iix][conbb_hs], lw=0.5, color='none', edgecolor='r', zorder=3, alpha=1.0, marker='.', s=50)
                conbb_hs = (fybb/eybb<=SNlim) & (eybb>0)
                # (limit - model)/sigma, with the limit at `sigma` sigma as in the SED panel.
                axes['B'].errorbar(lbb[iix][conbb_hs], ((sigma*eybb*c/np.square(xbb)/d_scale - fbb)/(eybb*c/np.square(xbb)/d_scale))[iix][conbb_hs], yerr=0.5,\
                    uplims=True, linestyle='',\
                    color=col_dat, lw=0.5, marker='', ms=4, label='', zorder=4, capsize=1.5)
                axes['B'].set_xscale(self.axes['ax1'].get_xscale())
                axes['B'].set_xlim(self.axes['ax1'].get_xlim())
                axes['B'].set_xticks(self.axes['ax1'].get_xticks())
                axes['B'].set_xticklabels(self.axes['ax1'].get_xticklabels())
                axes['B'].set_xlabel(self.axes['ax1'].get_xlabel())
                xx = np.arange(axes['B'].get_xlim()[0],axes['B'].get_xlim()[1],100)
                axes['B'].plot(xx,xx*0,linestyle='--',lw=0.5,color='k')
                axes['B'].set_ylabel('Residual / $\\sigma$')
                axes['A'].set_xlabel('')
                axes['A'].set_xticks(self.axes['ax1'].get_xticks())
                axes['A'].set_xticklabels('')

            # Calculate EW, if there is excess band;
            try:
                iix2 = []
                for ii in range(len(fy_ex)):
                    iix2.append(np.argmin(np.abs(lbb[:]-x_ex[ii])))

                # Rest-frame EW;
                # Note about 16/84 in fbb
                EW16 = (fy_ex * c / np.square(x_ex) /d_scale - fbb84[iix2]) / (fbb[iix2]) * lfwhm[iix2] / (1.+zbes)
                EW50 = (fy_ex * c / np.square(x_ex) /d_scale - fbb[iix2]) / (fbb[iix2]) * lfwhm[iix2] / (1.+zbes)
                EW84 = (fy_ex * c / np.square(x_ex) /d_scale - fbb16[iix2]) / (fbb[iix2]) * lfwhm[iix2] / (1.+zbes)

                EW50_er1 = ((fy_ex-ey_ex) * c / np.square(x_ex) /d_scale - fbb[iix2]) / (fbb[iix2]) * lfwhm[iix2] / (1.+zbes)
                EW50_er2 = ((fy_ex+ey_ex) * c / np.square(x_ex) /d_scale - fbb[iix2]) / (fbb[iix2]) * lfwhm[iix2] / (1.+zbes)

                cnt50 = fbb[iix2] # in Flam
                cnt16 = fbb16[iix2] # in Flam
                cnt84 = fbb84[iix2] # in Flam
    
                # Luminosity;
                #Lsun = 3.839 * 1e33 #erg s-1
                L16 = EW16 * cnt16 * (4.*np.pi*DL**2) * scale * (1+zbes) # A * erg/s/A/cm2 * cm2
                L50 = EW50 * cnt50 * (4.*np.pi*DL**2) * scale * (1+zbes) # A * erg/s/A/cm2 * cm2
                L84 = EW84 * cnt84 * (4.*np.pi*DL**2) * scale * (1+zbes) # A * erg/s/A/cm2 * cm2

                ew_label = []
                for ii in range(len(fy_ex)):
                    lres = self.mb.band['%s_lam'%self.mb.filts[iix2[ii]]][:]
                    fres = self.mb.band['%s_res'%self.mb.filts[iix2[ii]]][:]
                    ew_label.append(self.mb.filts[iix2[ii]])

                    _logger.debug('EW of %s: %d (16th), %d (50th), %d (84th); flux-error-only uncertainty %d'%(x_ex[ii], EW16[ii], EW50[ii], EW84[ii], EW50[ii]-EW50_er1[ii]))
            except:
                _logger.debug('EW calculation failed.')
                EW16, EW50, EW84, EW50_er1, EW50_er2, cnt16, cnt50, cnt84, L16, L50, L84 = None, None, None, None, None, None, None, None, None, None, None
                ew_label = []
                pass

        return lbb, fbb, fbb16, fbb84, ew_label, EW16, EW50, EW84, EW50_er1, EW50_er2, cnt16, cnt50, cnt84, L16, L50, L84


    def plot_dust_sed(self, AD50, nTD50, zp50, c=3e5, d_scale=1, SNlim=3):
        """"""
        par = Parameters()
        par.add('MDUST',value=AD50)
        par.add('TDUST',value=nTD50)
        par.add('zmc',value=zp50)

        y0d, x0d = self.mb.fnc.tmp04_dust(par.valuesdict())#, zbes, lib_dust_all)
        y0d_cut, _ = self.mb.fnc.tmp04_dust(par.valuesdict())#, zbes, lib_dust)

        # data;
        xbbd, fybbd, eybbd = self.mb.data['spec_fir_obs']['x'], self.mb.data['spec_fir_obs']['fy'], self.mb.data['spec_fir_obs']['ey']

        try:
            conbbd_hs = (fybbd/eybbd>SNlim)
            self.axes['ax1'].errorbar(xbbd[conbbd_hs], fybbd[conbbd_hs] * c / np.square(xbbd[conbbd_hs]) /d_scale, \
            yerr=eybbd[conbbd_hs]*c/np.square(xbbd[conbbd_hs])/d_scale, color='k', linestyle='', linewidth=0.5, zorder=4)
            self.axes['ax1'].plot(xbbd[conbbd_hs], fybbd[conbbd_hs] * c / np.square(xbbd[conbbd_hs]) /d_scale, \
            '.r', linestyle='', linewidth=0, zorder=4)#, label='Obs.(BB)')
            self.axes['ax3t'].plot(xbbd[conbbd_hs], fybbd[conbbd_hs] * c / np.square(xbbd[conbbd_hs]) /d_scale, \
            '.r', linestyle='', linewidth=0, zorder=4)#, label='Obs.(BB)')
        except:
            pass

        try:
            conebbd_ls = (fybbd/eybbd<=SNlim)
            self.axes['ax1'].errorbar(xbbd[conebbd_ls], eybbd[conebbd_ls] * c / np.square(xbbd[conebbd_ls]) /d_scale, \
            yerr=fybbd[conebbd_ls]*0+np.max(fybbd[conebbd_ls]*c/np.square(xbbd[conebbd_ls])/d_scale)*0.05, \
            uplims=eybbd[conebbd_ls]*c/np.square(xbbd[conebbd_ls])/d_scale, color='r', linestyle='', linewidth=0.5, zorder=4)
            self.axes['ax3t'].errorbar(xbbd[conebbd_ls], eybbd[conebbd_ls] * c / np.square(xbbd[conebbd_ls]) /d_scale, \
            yerr=fybbd[conebbd_ls]*0+np.max(fybbd[conebbd_ls]*c/np.square(xbbd[conebbd_ls])/d_scale)*0.05, \
            uplims=eybbd[conebbd_ls]*c/np.square(xbbd[conebbd_ls])/d_scale, color='r', linestyle='', linewidth=0.5, zorder=4)
        except:
            pass

        return self.axes['ax1'], self.axes['ax3t'], y0d_cut, y0d, x0d


    def save_files_sed(self, percs=[16,50,84]):
        gsf_dict = {}
        gsf_dict['primary_params'] = {}

        # a single ASDF;
        tree_shf = _read_asdf_tree(os.path.join(self.mb.DIR_OUT, 'gsf_sfh_%s.asdf'%(self.mb.ID)))
        gsf_dict['sfh'] = {}
        gsf_dict = PLOT.modify_keys_sed(tree_shf, 'sfh', gsf_dict=gsf_dict)
        tsets_SFR = tree_shf['header']['tsets_SFR'].split(',')
        tsets_SFR = [float(s) for s in tsets_SFR]

        tree_sed = _read_asdf_tree(os.path.join(self.mb.DIR_OUT, 'gsf_spec_%s.asdf'%(self.mb.ID)))
        gsf_dict['sed'] = {}

        lbls_sed_skip = ['header']
        lbls_sed_skip = [s.upper() for s in lbls_sed_skip]
        key_skip = ['BITPIX', 'EXTEND', 'SIMPLE', 'NAXIS']
        key_skip += lbls_sed_skip

        label = 'sed'
        gsf_dict = PLOT.modify_keys_sed(tree_sed, label, gsf_dict=gsf_dict, key_skip=key_skip)

        keys_param_sed = ['MUV', 'SFRUV', 'SFRUV_STEL', 'SFRUV_BETA', 'SFRUV_UNCOR', 'UVBETA', 'UVBETA_OBS', 'UV', 'VJ']
        keys_param_sfh = ['ZMC', 'MSTEL', 'T_LW', 'T_MW', 'Z_LW', 'Z_MW', 'AV0']
        for key in keys_param_sed:
            for perc in percs:
                try:
                    gsf_dict['primary_params']['%s_%d'%(key, perc)] = gsf_dict['sed']['%s_%d'%(key, perc)]
                except:
                    _logger.debug('%s_%d cannot be found'%(key, perc))

        for key in keys_param_sfh:
            for perc in percs:
                try:
                    gsf_dict['primary_params']['%s_%d'%(key, perc)] = gsf_dict['sfh']['%s_%d'%(key, perc)]
                except:
                    _logger.debug('%s_%d cannot be found'%(key, perc))

        key = 'SFR'
        for t in range(len(tsets_SFR)):
            for perc in percs:
                gsf_dict['primary_params']['%s_%dMYR_%d'%(key, tsets_SFR[t]*1e3, perc)] = gsf_dict['sfh']['%s_%dMYR_%d'%(key, tsets_SFR[t]*1e3, perc)]

        # Into the output file, next to the fit results (params, chain, zprob) written by the fitting step.
        update_output(self.mb.DIR_OUT, self.mb.ID, gsf_dict)
        return gsf_dict


    def _clean_files(self):
        ''''''
        for name in ['gsf_spec_%s.fits', 'gsf_spec_%s.asdf', 'SFH_%s.fits', 'gsf_sfh_%s.asdf']:
            file = self.mb.DIR_OUT + name%(self.mb.ID)
            if os.path.exists(file):
                os.remove(file)
        return


    @staticmethod
    def modify_keys_sed(fd_sfh, label, gsf_dict=None, key_skip=['BITPIX', 'EXTEND', 'SIMPLE', 'NAXIS']):
        '''
        label : 'sfh' or 'sed' 
        '''
        q_labels = []
        percs = [16,50,84]
        
        if gsf_dict == None:
            gsf_dict = {}
            gsf_dict[label] = {}
            
        if label not in gsf_dict:
            gsf_dict[label] = {}

        for key in fd_sfh['header'].keys():
            key_mod = key
            for perc in percs:
                key_mod = key_mod.replace('_%d'%perc,'%d'%perc)
                key_mod = key_mod.replace('%d'%perc,'_%d'%perc)
            key_mod = key_mod.upper()

            if key_mod in key_skip:
                continue

            gsf_dict[label][key_mod] = fd_sfh['header'][key]

            key_q = key_mod
            for perc in percs:
                key_q = key_q.replace('_%d'%perc,'')
            if key_q not in q_labels:
                q_labels.append(key_q)

        for key in fd_sfh.keys():
            key_mod = key
            for perc in percs:
                key_mod = key_mod.replace('_%d'%perc,'%d'%perc)
                key_mod = key_mod.replace('%d'%perc,'_%d'%perc)
            key_mod = key_mod.upper()

            if key_mod in key_skip:
                continue

            gsf_dict[label][key_mod] = fd_sfh[key]

            key_q = key_mod
            for perc in percs:
                key_q = key_q.replace('_%d'%perc,'')
            if key_q not in q_labels:
                q_labels.append(key_q)

        gsf_dict[label]['quantities'.upper()] = q_labels
        return gsf_dict


    def update_axis_sed(self, x1min, x1max, ymax, scale, d_scale, wht3, f_plot_filter=False):
        """"""
        self.axes['ax1'].set_xlabel('Observed wavelength [$\\mathrm{\\mu m}$]', fontsize=11)
        self.axes['ax1'].set_ylabel('$f_\\lambda$ [$10^{%d}\\mathrm{erg}/\\mathrm{s}/\\mathrm{cm}^{2}/\\mathrm{\\AA}$]'%(np.log10(scale)),fontsize=11,labelpad=2)

        xticks = [2500, 5000, 10000, 20000, 40000, 80000, x1max]
        xlabels= ['0.25', '0.5', '1', '2', '4', '8', '']
        if self.mb.f_dust:
            x1max = 400000
            xticks = [2500, 5000, 10000, 20000, 40000, 80000, 400000]
            xlabels= ['0.25', '0.5', '1', '2', '4', '8', '']

        if x1min > 2500:
            xticks = xticks[1:]
            xlabels = xlabels[1:]

        self.axes['ax1'].set_xlim(x1min, x1max)
        self.axes['ax1'].set_xscale('log')
        if f_plot_filter:
            scl_yaxis = 0.2
        else:
            scl_yaxis = 0.1

        if ymax is not None:
            self.axes['ax1'].set_ylim(-ymax*scl_yaxis,ymax)

        self.axes['ax1'].set_xticks(xticks)
        self.axes['ax1'].set_xticklabels(xlabels)

        ###############
        # Line name
        ###############
        if False:
            add_line_names()

        # Filters
        ind_remove = np.where((wht3<=0) | (self.mb.dict['ey']<=0))[0]
        # Filter curves are scaled by ymax, which is None without photometry.
        if f_plot_filter and ymax is not None:
            _ = self.plot_filter(ymax, scl=scl_yaxis, ind_remove=ind_remove)

        xx = np.arange(100,400000)
        yy = xx * 0
        self.axes['ax1'].plot(xx, yy, ls='--', lw=0.5, color='k')
        _legend_if_labeled(self.axes['ax1'], loc=1, fontsize=11)
        self.axes['ax1'].xaxis.labelpad = -3

        if self.f_grsm:
            x0, ysum = self.dict_model['x0'], self.dict_model['ysum']

            conlim = (x0>10000) & (x0<25000)
            xgmin, xgmax = np.min(x0[conlim]),np.max(x0[conlim]), #7500, 17000
            self.axes['ax2t'].set_xlabel('')
            self.axes['ax2t'].set_xlim(xgmin, xgmax)

            conaa = (x0>xgmin-50) & (x0<xgmax+50)
            ymaxzoom = np.max(ysum[conaa]*c/np.square(x0[conaa])/d_scale) * 1.15
            yminzoom = np.min(ysum[conaa]*c/np.square(x0[conaa])/d_scale) / 1.15

            self.axes['ax2t'].set_ylim(yminzoom, ymaxzoom)
            self.axes['ax2t'].xaxis.labelpad = -2
            if xgmax>20000:
                self.axes['ax2t'].set_xticks([8000, 12000, 16000, 20000, 24000])
                self.axes['ax2t'].set_xticklabels(['0.8', '1.2', '1.6', '2.0', '2.4'])
            else:
                self.axes['ax2t'].set_xticks([8000, 10000, 12000, 14000, 16000])
                self.axes['ax2t'].set_xticklabels(['0.8', '1.0', '1.2', '1.4', '1.6'])

        if self.mb.f_dust:
            self.axes['ax3t'].set_xlim(1e4, 3e7)
            self.axes['ax3t'].set_xscale('log')
            self.axes['ax3t'].set_xticks([10000, 1000000, 10000000])
            self.axes['ax3t'].set_xticklabels(['1', '100', '1000'])

        return self.axes['ax1'] #ax1t, ax2, ax2t


    def plot_filter(self, ymax, scl=0.3, cmap='gist_rainbow', alp=0.4, 
                    ind_remove=[], nmax=1000, plot_log=False):
        '''
        Add filter response curve to ax1.
        '''
        ax, filt_responses = self.plot_filter_core(ymax, scl=scl, cmap=cmap, alp=alp, 
                    ind_remove=ind_remove, nmax=nmax, plot_log=plot_log)
        self.mb.filt_responses = filt_responses
        return ax


    def plot_filter_core(self, ymax, scl=0.3, cmap='gist_rainbow', alp=0.4, 
                    ind_remove=[], nmax=1000, plot_log=False):
        ''''''
        filts = []
        for key0 in self.mb.band.keys():
            key = key0.split('_')[0]
            if key not in filts:
                filts.append(key)

        NUM_COLORS = len(filts)
        cm = plt.get_cmap(cmap)
        cols = [cm(1 - 1.*i/NUM_COLORS) for i in range(NUM_COLORS)]

        filt_responses = {'colors':[],'filters':{}}
        wavecen = []
        for ii,filt in enumerate(filts):
            wave = self.mb.band['%s_lam'%filt]
            flux = self.mb.band['%s_res'%filt]
            con = (flux/flux.max()>0.1)
            wavecen.append(np.min(wave[con]))
        wavecen = np.asarray(wavecen)
        wavecen_sort = np.sort(wavecen)

        for ii,filt in enumerate(filts):
            iix = np.argmin(np.abs(wavecen_sort[:]-wavecen[ii]))
            col = cols[iix]
            wave = self.mb.band['%s_lam'%filt]
            flux = self.mb.band['%s_res'%filt]
            
            if len(wave) > nmax:
                nthin = int(len(wave)/nmax)
            else:
                nthin = 1

            filt_responses['filters'][filt] = {}
            wave_tmp = np.zeros(len(wave[::nthin]), float)
            res_tmp = np.zeros(len(wave[::nthin]), float)

            wave_tmp[:] = wave[::nthin]
            res_tmp[:] = flux[::nthin]

            filt_responses['filters'][filt]['wave'] = wave_tmp
            filt_responses['filters'][filt]['response'] = res_tmp

            # Get fwhm;
            fsum = np.nansum(res_tmp)
            fcum = np.zeros(len(res_tmp), dtype=float)
            lam0,lam1 = 0,0
            wave_median = 0
            for jj in range(len(res_tmp)):
                fcum[jj] = np.nansum(res_tmp[:jj])/fsum
                if lam0 == 0 and fcum[jj]>0.05:
                    lam0 = wave_tmp[jj]
                if lam1 == 0 and fcum[jj]>0.95:
                    lam1 = wave_tmp[jj]
                if wave_median == 0 and fcum[jj]>0.50:
                    wave_median = wave_tmp[jj]
            fwhm = lam1 - lam0
            filt_responses['filters'][filt]['wave_mean'] = wave_median
            filt_responses['filters'][filt]['fwhm'] = fwhm
            filt_responses['colors'].append(col)

            if ii in ind_remove:
                continue

            if not plot_log:
                self.axes['ax1'].plot(wave, ((flux / np.nanmax(flux))*0.8 - 1) * ymax * scl, linestyle='-', color='k', lw=0.2)
                self.axes['ax1'].fill_between(wave, (wave*0 - ymax)*scl, ((flux / np.nanmax(flux))*0.8 - 1) * ymax * scl, linestyle='-', lw=0, color=col, alpha=alp)
            else:
                self.axes['ax1'].plot(wave, ((flux / np.nanmax(flux))*0.8 - 1) * ymax * scl, linestyle='-', color='k', lw=0.2)
                self.axes['ax1'].fill_between(wave, ((flux / np.nanmax(flux))*0.8 - 1) * ymax * scl * 0.001, ((flux / np.nanmax(flux))*0.8 - 1) * ymax * scl, linestyle='-', lw=0, color=col, alpha=alp)

        return self.axes['ax1'],filt_responses
