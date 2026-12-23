import numpy as np
import logging
# import sys
# import scipy.integrate as integrate
# from scipy.integrate import cumtrapz
from scipy import stats
from numpy import exp as np_exp
from numpy import log as np_log
from scipy.special import erf, log_ndtr
from scipy.stats import lognorm,norm
from .function import get_line_flux,fnutolam


def upper_limit_lnlike(model, sigma, nsigma=1.0):
    '''
    Log-likelihood of non-detections (Sawicki 2012): the sum of ln P(flux < limit | model), with
    limit = nsigma * sigma and Gaussian noise `sigma`, i.e. ln Phi((limit - model) / sigma).

    `nsigma` is ``SNLIM``: a non-detection is a point measured below nsigma * sigma. The term is a
    probability, so it does not depend on the flux units, and is ~0 for models well below the limit.

    scipy's log_ndtr stays finite (and keeps decreasing) for models far above the limit, where
    1 + erf(x) underflows to 0.
    '''
    model = np.asarray(model, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return np.sum(log_ndtr(nsigma - model / sigma))


class Post():
    '''
    Class function for MCMC
    '''
    def __init__(self, mainbody):
        self.mb = mainbody
        self.scale = 1
        self.gauss_Mdyn = None
        self.Na = len(self.mb.age)
        self.mb.prior = None
        self._vary_out = None
        self._vary_keys = None
        self._vary_min = None
        self._vary_max = None


    def _get_data_masks(self, fy, ey, wht, NR, SNlim, NRbb_lim):
        '''(wht>0)&(fy>0)&(ey>0), and the non-detection mask; cached per data set.'''
        key = (id(fy), id(ey), id(wht), id(NR), SNlim, NRbb_lim)
        cache = getattr(self, '_mask_cache', None)
        if cache is None or cache[0] != key or cache[1] is not fy or cache[2] is not ey or cache[3] is not wht or cache[4] is not NR:
            with np.errstate(divide='ignore', invalid='ignore'):
                con_data = (wht>0) & (fy>0) & (ey>0)
                con_up = (ey>0) & (fy/ey<=SNlim) & (NR>=NRbb_lim)
            cache = (key, fy, ey, wht, NR, con_data, con_up)
            self._mask_cache = cache
        return cache[5], cache[6]


    def _get_nsigma_limit(self, NR, SNlim):
        '''Upper limit of each data point in units of its error: `SNlim`, or 1 for the filters in ``SKIPFILT``,
        whose error is set to the measured flux (`gsf.templates`), so that the limit is the measured flux.'''
        cache = getattr(self, '_nsigma_cache', None)
        if cache is None or cache[0] is not NR or cache[1] != SNlim:
            removed = (getattr(self.mb, 'data', None) or {}).get('bb_obs_removed')
            nsigma = np.full(len(NR), float(SNlim))
            if removed is not None:
                nsigma[np.isin(np.asarray(NR), np.asarray(removed['NR']))] = 1.0
            cache = (NR, SNlim, nsigma)
            self._nsigma_cache = cache
        return cache[2]


    def _like_terms(self, resid, model, fy, ey, wht, NR, SNlim, NRbb_lim, f_chind, logf):
        '''Terms of the log-likelihood used in `lnprob_emcee`.

        Returns
        -------
        chi2 : float
            Sum of resid**2 over the detections.
        lognorm : float
            Sum of log(2 pi sigma**2) over the detections.
        chi_nd : float
            Upper-limit term of Sawicki (2012) for the non-detections (0 unless `f_chind`).
        n_det, n_nd : int
            Numbers of detections and non-detections used.

        The log-likelihood is -0.5 * (chi2 + lognorm - 2 * chi_nd).
        '''
        # Masks that depend only on the data; computed once per data set.
        con_data, con_up = self._get_data_masks(fy, ey, wht, NR, SNlim, NRbb_lim)
        con_res = (model>=0) & con_data
        if f_chind:
            # Non-detections enter only through the upper-limit term, not also as detections.
            con_res &= ~con_up
        sig_con = np.sqrt(ey[con_res]**2 + model[con_res]**2 * np_exp(2 * logf))
        chi2 = np.sum(resid[con_res]**2)
        lognorm = np.sum(np_log(2 * np.pi * sig_con**2))
        chi_nd = 0.0
        n_nd = 0
        if f_chind and np.any(con_up):
            chi_nd = upper_limit_lnlike(model[con_up], ey[con_up], self._get_nsigma_limit(NR, SNlim)[con_up])
            n_nd = int(np.count_nonzero(con_up))
        return chi2, lognorm, chi_nd, int(np.count_nonzero(con_res)), n_nd


    def goodness_of_fit(self, pars, fy, ey, wht, NR, f_fir, ndim, SNlim=1.0, NRbb_lim=10000, f_chind=True):
        '''Chi-square and log-likelihood of the model for `pars`, as in the likelihood of the fit.

        Parameters
        ----------
        pars : lmfit Parameters
            E.g. the posterior medians.
        ndim : int
            Number of free parameters, for the degrees of freedom and the BIC.

        Returns
        -------
        dict with
            chi2 : sum of squared residuals of the detections.
            chi2_nd : -2 x the upper-limit term of the non-detections (Sawicki 2012).
            n_det, n_nd : numbers of detections and non-detections.
            dof : n_det + n_nd - ndim.
            chi2nu : (chi2 + chi2_nd) / dof, or -99 if dof < 1.
            lnlike : log-likelihood, as sampled.
            bic : -2 lnlike + ndim ln(n_det + n_nd).
        '''
        logf = float(pars['logf']) if self.mb.ferr == 1 and 'logf' in pars else -np.inf
        resid, model = self.residual(pars, fy, ey, wht, f_fir, out=True, f_val=True, f_penlize=False)
        chi2, lognorm, chi_nd, n_det, n_nd = self._like_terms(resid, model, fy, ey, wht, NR, SNlim, NRbb_lim, f_chind, logf)
        lnlike = -0.5 * (chi2 + lognorm - 2 * chi_nd)
        n = n_det + n_nd
        dof = n - ndim
        chi2_nd = -2. * chi_nd
        return {'chi2':float(chi2), 'chi2_nd':float(chi2_nd), 'n_det':n_det, 'n_nd':n_nd, 'dof':int(dof),
                'chi2nu':float((chi2 + chi2_nd) / dof) if dof > 0 else -99.,
                'lnlike':float(lnlike), 'bic':float(-2 * lnlike + ndim * np.log(n)) if n > 0 else -99.}


    def _get_vary(self, out):
        '''Names and bounds of the varying parameters of `out`, cached per result object.'''
        if self._vary_out is not out:
            keys, mins, maxs = [], [], []
            for key in out.params:
                if out.params[key].vary:
                    keys.append(key)
                    mins.append(out.params[key].min)
                    maxs.append(out.params[key].max)
            self._vary_keys = keys
            self._vary_min = np.asarray(mins, dtype=float)
            self._vary_max = np.asarray(maxs, dtype=float)
            self._vary_out = out
        return self._vary_keys, self._vary_min, self._vary_max


    def residual(self, pars, fy:float, ey:float, wht:float, f_fir:bool, out:bool=False, 
        f_val:bool=False, f_penlize:bool=True, f_only_spec:bool=False, verbose=False):
        '''
        Parameters
        ----------
        out : 
            model as second output. For lnprob func.
        f_fir : bool
            If dust component is on or off.

        Returns
        -------
        residual of model and data.
        '''
        if f_val:
            vals = pars
        else:
            vals = pars.valuesdict()

        if self.mb.fxhi:
            if 'xhi' in vals:
                xhi = float(vals['xhi'])
            else:
                xhi = None
        else:
            xhi = self.mb.x_HI_input

        model, x1 = self.mb.fnc.get_template(vals, xhi=xhi)

        if self.mb.f_dust:
            model_dust, x1_dust = self.mb.fnc.tmp04_dust(vals)
            n_optir = self.mb.n_optir

            # Add dust flux to opt/IR grid.
            model[:] += model_dust[:n_optir]
            # then append only FIR flux grid.
            model = np.append(model,model_dust[n_optir:])
            x1 = np.append(x1,x1_dust[n_optir:])

        if self.mb.fneb:
            n_optir = self.mb.n_optir
            model_neb, _ = self.mb.fnc.get_template(vals, f_neb=True, xhi=xhi)
            # import matplotlib.pyplot as plt
            # plt.plot(x1, model)
            # plt.plot(x1, model_neb)
            # plt.show()
            # hoge
            model[:n_optir] += model_neb

        if self.mb.fagn:
            n_optir = self.mb.n_optir
            model_agn, _ = self.mb.fnc.get_template(vals, f_agn=True, xhi=xhi)
            model[:n_optir] += model_agn

        if self.mb.ferr:
            try:
                logf = vals['logf']
            except:
                logf = -np.inf
        else:
            logf = -np.inf # temporary... (if f is param, then take from vals dictionary.)

        if f_only_spec:
            contmp = (self.mb.dict['NR']<self.mb.NRbb_lim)
            fy = fy[contmp]
            ey = ey[contmp]
            wht = wht[contmp]
            model = model[contmp]

        sig = wht[:] * 0
        con_res = (wht>0)
        con_res_r = (wht==0)
        if logf == -np.inf and np.all(con_res | con_res_r):
            # Common case (no error-inflation parameter); same values, fewer operations.
            sig = np.where(con_res, ey**2, np.inf)
        else:
            sig[con_res] = ey[con_res]**2 + model[con_res]**2 * np_exp(logf)**2
            sig[con_res_r] = wht[con_res_r] * 0 + np.inf

        if fy is None:
            if verbose:
                logging.getLogger('gsf.posterior').debug('Data is none')
            resid = model
        else:
            resid = (model - fy) / np.sqrt(sig)

        if self.mb.ferr and f_penlize:
            # Penalize redisual; sig is a variance here, so the normalisation is log(2*pi*sig).
            tmp = (model - fy)**2 / sig + np_log(2*np.pi*sig)
            con_res = (tmp>0) & (~np.isinf(tmp))
            resid[con_res] = np.sqrt(tmp[con_res])

        # @@@;
        if False:#True:#False:#'Aneb' in vals:
            # try:
            #     vals['Aneb'] = 1.0
            # except:
            #     vals['Aneb'].value = 1.0
            model_full, x1_full = self.mb.fnc.get_template(vals, f_neb=False, xhi=xhi, lib_all=True)
            model_full_neb, _ = self.mb.fnc.get_template(vals, f_neb=True, xhi=xhi, lib_all=True)
            model_full_lam = fnutolam(x1_full, model_full+model_full_neb, m0set=self.mb.m0set)
            results_line = get_line_flux(x1_full, model_full_lam, self.mb.zgal, 
                                                lines={'H1_4861.32':4861.32}, 
                                                fl_noline=None,)#ytmp_nl[kk,:]*scale)
            flux_hb = 2.264e-18
            fluxerr_hb = 0.365e-18
            resid_lines = (results_line['H1_4861.32']['flux'][0]-flux_hb) / fluxerr_hb #* 10
            con_res = (wht>0)
            resid[con_res] += resid_lines/(len(resid[con_res]))
            # print(resid_lines/(len(resid[con_res])))
            # print(results_line['H1_4861.32']['flux'][0], flux_hb, resid_lines)#, resid

        if not out:
            return resid # i.e. residual/sigma. Because is_weighted = True.
        else:
            return resid, model # i.e. residual/sigma. Because is_weighted = True.


    def func_tmp(self, xint, eobs, fmodel):
        '''
        A function used for chi2 calculation for non-detection in lnprob.
        '''
        int_tmp = np_exp(-0.5 * ((xint-fmodel)/eobs)**2)
        return int_tmp


    def swap_pars(self, pars):
        '''
        '''
        Amax = -99
        aamax = 0
        for aa in range(self.Na):
            if pars['A%d'%aa]>Amax:
                Amax = pars['A%d'%aa]
                aamax = aa
        if aamax>0:
            Amax2 = pars['A%d'%(aamax-1)]
            pars['A%d'%(aamax-1)] = Amax
            pars['A%d'%aamax] = Amax2
        return pars


    def swap_pars_inv(self, pars):
        '''
        '''
        Amax = -99
        aamax = self.Na-1
        for aa in range(self.Na):
            if pars['A%d'%aa]>Amax:
                Amax = pars['A%d'%aa]
                aamax = aa
        if aamax<self.Na-1:
            Amax2 = pars['A%d'%(aamax+1)]
            pars['A%d'%(aamax+1)] = Amax
            pars['A%d'%aamax] = Amax2
        return pars


    def get_lw_age(self, vals):
        '''
        '''
        tlw_tmp = 0
        amp_tmp = 0
        for nn in range(len(self.mb.age)):
            key = 'A%d'%nn
            tlw_tmp += 10**vals[key].value * self.mb.age[nn]
            amp_tmp += 10**vals[key].value
        tlw_tmp /= amp_tmp
        return tlw_tmp, amp_tmp


    def lnprob_emcee(self, pos, pars, fy:float, ey:float, wht:float, NR:float, f_fir:bool, f_chind:bool=True, SNlim:float=1.0, f_scale:bool=False, 
        lnpreject=-np.inf, f_like:bool=False, flat_prior:bool=False, gauss_prior:bool=True, f_val:bool=True, nsigma:float=1.0, out=None,
        f_prior_sfh=False, alpha_sfh_prior=100, norder_sfh_prior=3, verbose=False, NRbb_lim=10000, skip_priors=()):
        '''
        Parameters
        ----------
        f_chind : bool
            If true, includes non-detection in likelihood calculation.
        lnpreject : 
            A replaced value when lnprob gets -inf value.
        flat_prior : 
            Assumes flat prior for Mdyn. Used only when MB.f_Mdyn==True.
        gauss_prior : 
            Assumes gaussian prior for Mdyn. Used only when MB.f_Mdyn==True.
        pos : 
            This is a critical parameter, to make use of EMCEE, while keeping pars a dictionary obtained by lmfit.
            This is pos of sampler.run_mcmc(pos, self.nmc, progress=True).
        out : 
            Just for keywords.
        skip_priors : 
            Priors to leave out, because the caller applies them otherwise (the prior transform of
            nested sampling, see posterior_nested.py): 'zmc' (redshift prior), 'key_params' (the
            normal/lognormal priors of key_params_prior).

        Returns:
        --------
        If f_like, log Likelihood. Else, log Posterior prob.
        '''
        if f_val:
            vals = pars
        else:
            vals = pars.valuesdict()
        if self.mb.ferr == 1:
            logf = vals['logf']
        else:
            logf = -np.inf

        if False:
            # Checking multiple peak model
            if self.mb.SFH_FORM != -99 and self.mb.npeak>1:
                for aa in range(0,self.mb.npeak-1,1):
                    if vals['A'+str(aa)] > vals['A'+str(aa+1)]:
                        return lnpreject

        # Check range:
        if out is not None:
            keys, cmin, cmax = self._get_vary(out)
            pos = np.asarray(pos, dtype=float)
            # Also rejects NaN;
            if not np.all((pos >= cmin) & (pos <= cmax)):
                return lnpreject
            for ii, key in enumerate(keys):
                vals[key].value = pos[ii]

        resid, model = self.residual(vals, fy, ey, wht, f_fir, out=True, f_val=f_val, f_penlize=False)

        chi2, lognorm, chi_nd, _, _ = self._like_terms(resid, model, fy, ey, wht, NR, SNlim, NRbb_lim, f_chind, logf)
        lnlike = -0.5 * (chi2 + lognorm - 2 * chi_nd)

        # Scale likeligood; Do not make this happen yet.
        if f_scale:
            if self.scale == 1:
                self.scale = np.abs(lnlike) * 0.001
                if verbose:
                    logging.getLogger('gsf.posterior').debug('scale is set to %s'%self.scale)
            lnlike += self.scale

        if np.isinf(np.abs(lnlike)):
            if verbose:
                logging.getLogger('gsf.posterior').debug('Infinite lnlike')
            return lnpreject

        # If no prior, return log likeligood.
        if f_like:
            return lnlike

        # Prior
        respr = 0

        if self.mb.f_Mdyn:
            # Prior from dynamical mass:
            if gauss_prior and self.gauss_Mdyn == None:
                self.gauss_Mdyn = stats.norm(self.mb.logMdyn, self.mb.elogMdyn)
            logMtmp = self.mb.logMtmp
            if flat_prior:
                if logMtmp > self.mb.logMdyn + self.mb.elogMdyn * nsigma:
                    return lnpreject
                else:
                    respr += 0
            elif gauss_prior:
                if logMtmp > self.mb.logMdyn + self.mb.elogMdyn * nsigma:
                    pass
                p_gauss = self.gauss_Mdyn.pdf(logMtmp) #/ self.gauss_cnst
                respr += np_log(p_gauss)

        # Prior for redshift:
        if self.mb.fzmc == 1 and 'zmc' not in skip_priors:
            zprior = self.mb.z_prior
            prior = self.mb.p_prior

            nzz = np.argmin(np.abs(zprior-vals['zmc']))
            # For something unacceptable;
            if nzz<0 or prior[nzz]<=0:
                # print('z Posterior unacceptable.')
                return lnpreject
            else:
                respr += np_log(prior[nzz])

        # Prior for SFH;
        if f_prior_sfh:
            respr += self.get_sfh_prior(vals, norder=norder_sfh_prior, alpha=alpha_sfh_prior)

        # lognormal-prior for any params;
        for ii,key_param in enumerate(self.mb.key_params_prior if 'key_params' not in skip_priors else []):
            if key_param[:2] == 'AV':
                sigma = self.mb.key_params_prior_sigma[ii]
                respr += self.get_normal_prior(vals, key_param, sigma=sigma, mu=0)
            else:
                sigma = self.mb.key_params_prior_sigma[ii]
                respr += self.get_lognormal_prior(vals, key_param, sigma=sigma, mu=0)

        # Prior for emission line template??;
        # Still in experiment;
        if self.mb.neb_correlate:
            respr += self.get_prior_neb(vals)

        lnposterior = lnlike + respr

        if not np.isfinite(lnposterior):
            return lnpreject

        return lnposterior
    

    def get_prior_neb(self, vals, alpha=1.0):
        '''
        '''
        tlw_tmp, amp_tmp = self.get_lw_age(vals)
        # respr = np.log(tlw_tmp * 10**vals['Aneb']) #self.get_lognormal_prior(vals, key_param, sigma=sigma, mu=0)
        Aneb_predict = np.log10(1/tlw_tmp) / (np.log10(self.mb.age.max()) - np.log10(self.mb.age.min()))
        respr = -0.5 * ((Aneb_predict-(vals['Aneb']+np.log10(amp_tmp)))**2 * alpha)
        return respr


    def get_sfh_prior(self, vals, norder=3, alpha=100.0):
        '''
        Fit SFH with an n-order polynomial and reflect the residual to the prior.
        Fit should be done in log-log space.
        '''
        t = np.log10(self.mb.age)
        y = []
        vary = []
        for aa in range(self.Na):
            y.append(vals['A%d'%aa])
            vary.append(vals['A%d'%aa].vary)
        y = np.asarray(y)

        con = (vary)
        z = np.polyfit(t[con], y[con], norder)
        yfit = np.polyval(z,t[con])
        yres = (y[con] - yfit)

        if False:
            import matplotlib.pyplot as plt
            plt.plot(t,y)
            plt.plot(t[con],yfit)
            plt.show()
            hoge

        lnprior = -0.5 * (np.sum(yres**2) * alpha)

        return lnprior
    

    def get_lognormal_prior(self, vals, key_param, mu=0, sigma=100.0, check_prior=False):
        '''
        '''
        y = vals[key_param]

        if self.mb.prior == None:
            self.mb.prior = {}
            for key_param_tmp in self.mb.fit_params:
                self.mb.prior[key_param_tmp] = None

        if self.mb.prior[key_param] == None:
            self.mb.logger.info('Using lognormal prior for %s'%key_param)
            self.mb.prior[key_param] = lognorm(sigma)
            if check_prior:
                import matplotlib.pyplot as plt
                plt.close()
                yy = np.arange(0,4,0.1)
                plt.plot(yy, np.log(self.mb.prior[key_param].pdf(yy)))
                plt.show()

        respr = np.log(self.mb.prior[key_param].pdf(y))

        if not np.isfinite(respr):
            respr = -1e10

        return respr
    
    def get_normal_prior(self, vals, key_param, mu=0, sigma=100.0, check_prior=False):
        '''
        '''
        y = vals[key_param]

        if self.mb.prior == None:
            self.mb.prior = {}
            for key_param_tmp in self.mb.fit_params:
                self.mb.prior[key_param_tmp] = None

        if self.mb.prior[key_param] == None:
            self.mb.logger.info('Using normal prior for %s'%key_param)
            self.mb.prior[key_param] = norm()
            if check_prior:
                import matplotlib.pyplot as plt
                plt.close()
                yy = np.arange(-2,2,0.1)
                plt.plot(yy, np.log(self.mb.prior[key_param].pdf((yy-mu) * np.sqrt(2) / sigma)), label='$\\sigma=%.1f$'%(sigma))
                plt.legend(loc=0)
                plt.show()
                hoge

        respr = np.log(self.mb.prior[key_param].pdf((y-mu) * np.sqrt(2) / sigma))

        if not np.isfinite(respr):
            respr = -1e10

        return respr