import os
import numpy as np
from astropy.io import fits
from astropy import units as u
import asdf
import gsf
from .function import filconv, calc_Dn4


def get_param(self, res, fitc, tcalc=1., burnin=-1, gof=None):
    '''
    Purpose
    -------
    Write a parameter file.

    Parameters
    ----------
    fitc : list
        chi2 and reduced chi2 of the initial (least-squares) fit; written as CHI2_INI and CHI2NU_INI.
    gof : dict, optional
        From `Post.goodness_of_fit` for the posterior-median parameters; written as CHI2, CHI2NU, etc.
        If None, CHI2 and CHI2NU are those of the initial fit, as before.

    '''
    print('##########################')
    print('### Writing parameters ###')
    print('##########################')
    # lib_all = self.lib_all
    tree = {}
    if self.fneb and self.fneb_tied and 'Aneb' not in res.flatchain.keys():
        res.flatchain['Aneb'] = res.flatchain['A%d'%self.fneb_tied_iix] + res.flatchain['mni_factor']

    # Those are from redshiftfit;
    zrecom = self.zgal
    Czrec0 = self.Cz0
    Czrec1 = self.Cz1
    Czrec2 = self.Cz2

    if self.fzvis and self.fzmc == 1:
        z_cz = self.z_cz_prev
        scl_cz0 = self.scl_cz0
        scl_cz1 = self.scl_cz1
        scl_cz2 = self.scl_cz2
    else: # When redshift fit is skipped.
        z_cz = np.asarray([self.zgal,self.zgal,self.zgal])
        scl_cz0 = np.asarray([self.Cz0,self.Cz0,self.Cz0])
        scl_cz1 = np.asarray([self.Cz1,self.Cz1,self.Cz1])
        scl_cz2 = np.asarray([self.Cz2,self.Cz2,self.Cz2])

    # tau0 = self.tau0
    ID0 = self.ID
    age = self.age
    # Zall = self.Zall
    # fnc  = self.fnc 
    bfnc = self.bfnc 
    DIR_TMP = self.DIR_TMP
    # fil_path = self.DIR_FILT
    nmc  = self.nmc
    ndim = self.ndim
    nwalker = self.nwalk

    #samples = res.chain[:, :, :].reshape((-1, ndim))
    samples = res.flatchain
    if burnin < 0:
         burnin = int(samples.shape[0]/2.)

    ##############################
    # Best parameters
    Amc = np.zeros((len(age),3), dtype='float')
    Ab = np.zeros(len(age), dtype='float')
    Zmc = np.zeros((len(age),3), dtype='float')
    Zb = np.zeros(len(age), dtype='float')
    NZbest = np.zeros(len(age), dtype='int')
    AGEmc = np.zeros((len(age),3), dtype='float')
    TAUmc = np.zeros((len(age),3), dtype='float')
    if self.f_dust:
        Mdustmc = np.zeros(3, dtype='float')
        nTdustmc= np.zeros(3, dtype='float')
        Tdustmc = np.zeros(3, dtype='float')
    
    # ASDF;
    af = self.af
    sedpar = af['ML']

    ms = np.zeros(len(age), dtype='float')
    try:
        msmc0 = np.zeros(len(res.flatchain['A%d'%self.aamin[0]][burnin:]), dtype='float')
    except:
        msmc0 = np.zeros(len(res.flatchain['AV0'][burnin:]), dtype='float')

    for aa in range(len(age)):
        try:
            Ab[aa] = res.params['A'+str(aa)].value
            Amc[aa,:] = np.percentile(res.flatchain['A'+str(aa)][burnin:], [16,50,84])
        except:
            Ab[aa] = -99
            Amc[aa,:] = [-99,-99,-99]
            pass
        if aa == 0 or self.ZEVOL:
            if not self.has_ZFIX:
                try:
                    Zb[aa] = res.params['Z'+str(aa)].value
                    Zmc[aa,:] = np.percentile(res.flatchain['Z'+str(aa)][burnin:], [16,50,84])
                except:
                    Zb[aa] = -99
                    Zmc[aa,:] = [-99,-99,-99]
            else:
                ZFIX = self.ZFIX
                Zb[aa] = ZFIX
                Zmc[aa,:] = [ZFIX, ZFIX, ZFIX]
        else:
            Zb[aa] = Zb[0]
            Zmc[aa,:] = Zmc[0,:]

        if self.SFH_FORM == -99:
            NZbest = bfnc.Z2NZ(Zb[aa])
            ms[aa] = sedpar['ML_' +  str(NZbest)][aa]
            try:
                msmc0[:] += 10**res.flatchain['A' + str(aa)][burnin:] * ms[aa]
            except:
                pass
        else:
            taub = res.params['TAU'+str(aa)].value
            ageb = res.params['AGE'+str(aa)].value
            NZbest,NTAU,NAGE = bfnc.Z2NZ(Zb[aa],taub,ageb)
            ms[aa] = sedpar['ML_%d_%d'%(NZbest, NTAU)][NAGE]
            try:
                msmc0[:] += 10**res.flatchain['A' + str(aa)][burnin:] * ms[aa]
            except:
                pass

            # Do debug..
            try:
                AGEmc[aa,:] = np.percentile(res.flatchain['AGE'+str(aa)][burnin:], [16,50,84])
            except:
                AGEFIX = self.AGEFIX
                AGEmc[aa,:] = [AGEFIX, AGEFIX, AGEFIX]

            try:
                TAUmc[aa,:] = np.percentile(res.flatchain['TAU'+str(aa)][burnin:], [16,50,84])
            except:
                TAUFIX = self.TAUFIX
                TAUmc[aa,:] = [TAUFIX, TAUFIX, TAUFIX]

    msmc = np.percentile(msmc0, [16,50,84])
    try:
        Avb = res.params['AV0'].value
        Avmc = np.percentile(res.flatchain['AV0'][burnin:], [16,50,84])
    except:
        Avb = self.AVFIX
        Avmc = [self.AVFIX,self.AVFIX,self.AVFIX]

    AAvmc = [Avmc]
    if self.fzmc:
        zmc = np.percentile(res.flatchain['zmc'][burnin:], [16,50,84])
    else:
        zmc = z_cz

    if self.ferr:
        logf = np.percentile(res.flatchain['logf'][burnin:], [16,50,84])
    else:
        logf = [-99,-99,-99]

    # AA_tmp = np.zeros(len(age), dtype='float')
    # ZZ_tmp = np.zeros(len(age), dtype='float')
    NZbest = np.zeros(len(age), dtype='int')

    ############
    # Get SN.
    ############
    nrs, lams, fsp, esp = self.data['spec_obs']['NR'], self.data['spec_obs']['x'], self.data['spec_obs']['fy'], self.data['spec_obs']['ey']

    consp = (nrs<10000) & (lams/(1.+zrecom)>3600) & (lams/(1.+zrecom)<4200) & (esp>0)
    NSN = len(fsp[consp])
    if NSN>0:
        SN = np.median((fsp/esp)[consp])
    else:
        SN = 0

    ######################
    # Write in Fits table.
    ######################
    # Header
    # meta
    tree_meta = {
        'ID':ID0, 
        'Cz0':Czrec0,
        'Cz1':Czrec1,
        'Cz2':Czrec2,
        'z':zrecom,
        'zmc':zmc[1],
        'SN':SN,
        'nSN':NSN,
        'NDIM':ndim,
        'tcalc':(tcalc, 'in second'),
        'chi2':(gof['chi2'] if gof else fitc[0], 'posterior median, detections' if gof else 'initial fit'),
        'chi2nu':(gof['chi2nu'] if gof else fitc[1], '(chi2+chi2_nd)/dof' if gof else 'initial fit'),
        }
    if gof:
        tree_meta.update({
        'chi2_nd':(gof['chi2_nd'], 'non-detections, -2 x Sawicki (2012) term'),
        'ndet':(gof['n_det'], 'detections in the likelihood'),
        'nnd':(gof['n_nd'], 'non-detections in the likelihood'),
        'dof':(gof['dof'], 'ndet + nnd - ndim'),
        'lnlike':(gof['lnlike'], 'log-likelihood, posterior median'),
        })
    tree_meta.update({
        'chi2_ini':(fitc[0], 'initial fit'),
        'chi2nu_ini':(fitc[1], 'initial fit'),
        'bic':(gof['bic'], '-2 lnlike + ndim ln(ndet + nnd)') if gof else res.bic,
        'nmc':nmc,
        'nwalker':nwalker,
        'version':gsf.__version__
        })
    if hasattr(res, 'logz'):
        # Nested sampling: log-evidence and run statistics.
        tree_meta.update({'logz':(res.logz, 'ln evidence (nested sampling)'),
                          'logzerr':(res.logzerr, 'error of logz'),
                          'nlive':res.nlive, 'ncall':res.ncall})
    # fits;
    prihdr = fits.Header()
    for key in tree_meta.keys():
        prihdr[key] = tree_meta[key]
    # prihdr['ID']     = ID0
    # prihdr['Cz0']    = Czrec0
    # prihdr['Cz1']    = Czrec1
    # prihdr['Cz2']    = Czrec2
    # prihdr['z']      = zrecom
    # prihdr['zmc']    = zmc[1]
    # prihdr['SN']     = SN
    # prihdr['nSN']    = NSN
    # prihdr['NDIM']   = ndim
    # prihdr['tcalc']  = (tcalc, 'in second')
    # prihdr['chi2']   = fitc[0]
    # prihdr['chi2nu'] = fitc[1]
    # prihdr['bic'] = res.bic
    # prihdr['nmc'] = nmc
    # prihdr['nwalker'] = nwalker
    # prihdr['version'] = gsf.__version__
    prihdu = fits.PrimaryHDU(header=prihdr)

    # Data
    tree_main = {}
    col01 = []
    for aa in range(len(age)):
        col50 = fits.Column(name='A'+str(aa), format='E', unit='', array=Amc[aa][:])
        col01.append(col50)
        tree_main['A'+str(aa)] = Amc[aa][:]

    for aa in range(len(AAvmc)):
        col50 = fits.Column(name='AV'+str(aa), format='E', unit='mag', array=AAvmc[aa][:])
        col01.append(col50)
        tree_main['AV'+str(aa)] = AAvmc[aa][:]

    for aa in range(len(Zmc)):
        col50 = fits.Column(name='Z'+str(aa), format='E', unit='logZsun', array=Zmc[aa][:])
        col01.append(col50)
        tree_main['Z'+str(aa)] = Zmc[aa][:]

    for aa in range(len(AGEmc)):
        col50 = fits.Column(name='AGE'+str(aa), format='E', unit='logGyr', array=AGEmc[aa][:])
        col01.append(col50)
        tree_main['AGE'+str(aa)] = AGEmc[aa][:]
        
    for aa in range(len(TAUmc)):
        col50 = fits.Column(name='TAU'+str(aa), format='E', unit='logGyr', array=TAUmc[aa][:])
        col01.append(col50)
        tree_main['TAU'+str(aa)] = TAUmc[aa][:]

    if self.fxhi:
        col50 = fits.Column(name='xhi', format='E', unit='', array=np.percentile(res.flatchain['xhi'][burnin:], [16,50,84]))
        col01.append(col50)
        tree_main['xhi'] = np.percentile(res.flatchain['xhi'][burnin:], [16,50,84])

    if self.f_dust:
        Mdust_per_temp = self.af['spec_dust']['Mdust']
        if self.DT0 == self.DT1 or self.DT0 + self.dDT >= self.DT1:
            nTdustmc[:] = [0,0,0]
            Tdustmc[:] = [self.DT0,self.DT0,self.DT0]
        else:
            if not self.TDUSTFIX == None:
                nTdustmc[:] = [self.NTDUST,self.NTDUST,self.NTDUST]
            else:
                nTdustmc[:] = np.percentile(res.flatchain['TDUST'][burnin:], [16,50,84])
            Tdustmc[:] = self.DT0 + self.dDT * nTdustmc[:]

        Mdustmc[:] = np.percentile(res.flatchain['MDUST'][burnin:], [16,50,84])
        col50 = fits.Column(name='ADUST', format='E', unit='Msun', array=Mdustmc[:])
        col01.append(col50)
        tree_main['ADUST'] = Mdustmc[:]

        # Then M2Light ratio;
        Mdustmc[0] += np.log10(Mdust_per_temp[int(nTdustmc[0])])
        Mdustmc[1] += np.log10(Mdust_per_temp[int(nTdustmc[1])])
        Mdustmc[2] += np.log10(Mdust_per_temp[int(nTdustmc[2])])

        col50 = fits.Column(name='MDUST', format='E', unit='Msun', array=Mdustmc[:])
        col01.append(col50)
        tree_main['MDUST'] = Mdustmc[:]
        col50 = fits.Column(name='nTDUST', format='E', unit='', array=nTdustmc[:])
        col01.append(col50)
        tree_main['nTDUST'] = nTdustmc[:]
        col50 = fits.Column(name='TDUST', format='E', unit='K', array=Tdustmc[:])
        col01.append(col50)
        tree_main['TDUST'] = Tdustmc[:]

    if self.fneb:
        Anebmc = np.zeros(3, dtype=float)
        logUmc = np.zeros(3, dtype=float)
        Anebmc[:] = np.percentile(res.flatchain['Aneb'][burnin:], [16,50,84])
        if not self.logUFIX == None:
            logUmc[:] = [self.logUFIX,self.logUFIX,self.logUFIX]
        else:
            logUmc[:] = np.percentile(res.flatchain['logU'][burnin:], [16,50,84])
        col50 = fits.Column(name='Aneb', format='E', unit='', array=Anebmc[:])
        col01.append(col50)
        tree_main['Aneb'] = Anebmc[:]
        col50 = fits.Column(name='logU', format='E', unit='', array=logUmc[:])
        col01.append(col50)
        tree_main['logU'] = logUmc[:]

    if self.fagn:
        Aagnmc = np.zeros(3, dtype=float)
        AGNTAUmc = np.zeros(3, dtype=float)
        Aagnmc[:] = np.percentile(res.flatchain['Aagn'][burnin:], [16,50,84])
        if not self.AGNTAUFIX == None:
            AGNTAUmc[:] = [self.AGNTAUFIX,self.AGNTAUFIX,self.AGNTAUFIX]
        else:
            AGNTAUmc[:] = np.percentile(res.flatchain['AGNTAU'][burnin:], [16,50,84])
        col50 = fits.Column(name='Aagn', format='E', unit='', array=Aagnmc[:])
        col01.append(col50)
        tree_main['Aagn'] = Aagnmc[:]
        col50 = fits.Column(name='AGNTAU', format='E', unit='', array=AGNTAUmc[:])
        col01.append(col50)
        tree_main['AGNTAU'] = AGNTAUmc[:]

    # zmc
    col50 = fits.Column(name='zmc', format='E', unit='', array=zmc[:])
    col01.append(col50)
    tree_main['zmc'] = zmc[:]

    # Mass
    col50 = fits.Column(name='ms', format='E', unit='Msun', array=msmc[:])
    col01.append(col50)
    tree_main['ms'] = msmc[:]

    # zmc
    col50 = fits.Column(name='z_cz', format='E', unit='', array=z_cz[:])
    col01.append(col50)
    tree_main['z_cz'] = z_cz[:]

    # Chi
    col50 = fits.Column(name='chi', format='E', unit='', array=fitc[:])
    col01.append(col50)
    tree_main['chi'] = fitc[:]

    # C0 scale
    col50 = fits.Column(name='Cscale0', format='E', unit='', array=scl_cz0[:])
    col01.append(col50)
    tree_main['Cscale0'] = scl_cz0[:]

    # C1 scale
    col50 = fits.Column(name='Cscale1', format='E', unit='', array=scl_cz1[:])
    col01.append(col50)
    tree_main['Cscale1'] = scl_cz1[:]

    # C2 scale
    col50 = fits.Column(name='Cscale2', format='E', unit='', array=scl_cz2[:])
    col01.append(col50)
    tree_main['Cscale2'] = scl_cz2[:]

    col50 = fits.Column(name='logf', format='E', unit='', array=logf)
    col01.append(col50)
    tree_main['logf'] = logf[:]

    colms = fits.ColDefs(col01)
    dathdu = fits.BinTableHDU.from_columns(colms)
    hdu = fits.HDUList([prihdu, dathdu])
    hdu.writeto(self.DIR_OUT + 'gsf_params_' + ID0 + '.fits', overwrite=True)

    # Values only (the FITS comments are dropped), except tcalc, which was always stored with its comment.
    meta_asdf = {key: (val[0] if isinstance(val, tuple) and key != 'tcalc' else val) for key, val in tree_meta.items()}
    tree = {'meta':meta_asdf,'main':tree_main}
    af = asdf.AsdfFile(tree)
    af.write_to(os.path.join(self.DIR_OUT, 'gsf_params_' + ID0 + '.asdf'), all_array_compression='zlib')
