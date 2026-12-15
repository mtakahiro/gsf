import numpy as np
import scipy.interpolate as interpolate

from .function import *
from .function import _sorted_filter, _sorted_spectrum, _pixel_in_band
# from .basic_func import Basic
from .function_igm import dijkstra_igm_abs
from .function_igm import inoue_igm
# from .maketmp_filt import maketemp


_KEYS_A = ['A%d'%aa for aa in range(1000)]
_KEYS_Z = ['Z%d'%aa for aa in range(1000)]


def _get_zmc(par, zdefault):
    '''Redshift from a parameter container (lmfit Parameters, a fit result, or a values dict).'''
    if hasattr(par, 'params'):
        par = par.params
    try:
        zmc = par['zmc']
    except (KeyError, TypeError):
        return zdefault
    return float(getattr(zmc, 'value', zmc))


IGM_MODELS = ('INOUE', 'DIJKSTRA')


class _ModelProjection():
    '''Shared by `Func` and `Func_tau`: turns a model spectrum into the model for the data.

    IGM absorption and dust attenuation are applied to the full-resolution spectrum, in the rest frame.
    The result is then integrated over each filter at the trial redshift, with the weighting of `filconv`
    (R/lambda), on a fixed grid for each filter at which the spectrum is linearly interpolated (see
    `_filter_grid`). Spectral pixels are taken from the data library at the rest-frame wavelength of each
    pixel. The model is therefore a continuous function of `zmc`, and the IGM and dust curves are averaged
    over each filter instead of being evaluated at the filter centre.

    The IGM model is set by `MB.igm_model` (key ``IGM_MODEL``): ``INOUE`` (Inoue et al. 2014, default) or
    ``DIJKSTRA`` (Dijkstra 2014). Only the latter depends on the neutral fraction of the IGM.
    '''
    @staticmethod
    def _igm_use_inoue(MB, use_inoue=None):
        if use_inoue is not None:
            return bool(use_inoue)
        return str(getattr(MB, 'igm_model', 'INOUE')).upper() != 'DIJKSTRA'

    def _igm_transmission(self, lam_r, zmc, xhi=None):
        '''IGM transmission at rest-frame wavelengths `lam_r`, for a source at `zmc`.

        xhi : float or None
            log of the neutral fraction. Used by the Dijkstra model only; if None, `MB.x_HI_input`
            and then the default redshift evolution (`get_XI`) are used.
        '''
        if self.use_inoue:
            x_HI_lin = None # Inoue+14 has no neutral fraction.
        else:
            if xhi is None:
                xhi = self.MB.x_HI_input
            x_HI_lin = 10**xhi if xhi is not None else None

        # A few grids are in use at a time (spectral pixels, full spectrum), so keep one entry per grid.
        grid = (len(lam_r), float(lam_r[0]), float(lam_r[-1]))
        key = (float(zmc), x_HI_lin)
        cache = self.__dict__.setdefault('_igm_cache', {})
        hit = cache.get(grid)
        if hit is not None and hit[0] == key:
            trans, x_HI = hit[1], hit[2]
        else:
            ones = np.ones(len(lam_r), dtype=float)
            if self.use_inoue:
                trans, x_HI = self.cls_inoue.inoue_igm_abs(lam_r, ones, zmc, cosmo=self.MB.cosmo)
            else:
                trans, x_HI = dijkstra_igm_abs(lam_r, ones, zmc, cosmo=self.MB.cosmo, x_HI=x_HI_lin)
            if len(cache) > 8:
                cache.clear()
            cache[grid] = (key, trans, x_HI)
        self.MB.x_HI = x_HI
        return trans

    def _dust_factor(self, lam_r, Av):
        '''Dust attenuation factor at rest-frame wavelengths `lam_r`, in the input order.'''
        n = len(lam_r)
        idx = np.arange(n, dtype=float)
        yyd, _, nrd = apply_dust(np.ones(n, dtype=float), lam_r, idx, Av, dust_model=self.dust_model)
        fac = np.empty(n, dtype=float)
        fac[np.asarray(nrd).astype(int)] = yyd
        return fac

    def _filter_grid(self):
        '''Integration grids of the filters in `MB.filts`, as in `filconv` (independent of redshift).

        Each filter uses `filter_grid`, with the pixel of the full-resolution model at ZMC, so that at
        ZMC the band fluxes equal the broadband templates made with `filconv`. Returns a dict with the
        concatenated grids (`lam`), weights (`w`) and filter index of each point (`fid`); cached.
        '''
        MB = self.MB
        filts = [str(b) for b in MB.filts]
        fg = getattr(self, '_fg_cache', None)
        if fg is not None and fg['filts'] == filts:
            return fg

        lib_all = getattr(MB, 'lib_all', None)
        lam_full = np.zeros(0) if lib_all is None else _sorted_spectrum(lib_all[:,1], lib_all[:,1])[0]
        lams, ws, fids, lmins, lmaxs = [], [], [], [], []
        for kk, b in enumerate(filts):
            fd = np.loadtxt(MB.DIR_FILT + '%s.fil'%b, comments='#')
            lfil, ffil = _sorted_filter(fd[:,1], fd[:,2])
            lam, w = filter_grid(lfil, ffil, dlam_spec=_pixel_in_band(lam_full, lfil[0], lfil[-1]))
            lams.append(lam); ws.append(w); fids.append(np.full(len(lam), kk))
            lmins.append(lfil[0]); lmaxs.append(lfil[-1])
        fg = {'filts': filts, 'lam': np.concatenate(lams), 'w': np.concatenate(ws),
              'fid': np.concatenate(fids), 'nfilt': len(filts),
              'lmin': np.array(lmins), 'lmax': np.array(lmaxs)}
        self._fg_cache = fg
        return fg

    def _band_fluxes(self, lam_r, fnu, zmc):
        '''Flux of `fnu` (rest-frame grid `lam_r`, sorted) in each filter of `MB.filts`, for a source at `zmc`.

        Same as `band_average` for each filter, vectorised: the spectrum is interpolated linearly at
        the rest-frame wavelength of each grid point, so the band fluxes are continuous in `zmc`.
        '''
        fg = self._filter_grid()
        lam_q = fg['lam'] / (1. + zmc)
        inside = (lam_q >= lam_r[0]) & (lam_q <= lam_r[-1])
        w = np.where(inside, fg['w'], 0.)
        f = np.interp(lam_q, lam_r, fnu)
        nfilt = fg['nfilt']
        num = np.bincount(fg['fid'], weights=w * f, minlength=nfilt)
        den = np.bincount(fg['fid'], weights=w, minlength=nfilt)
        npt = np.bincount(fg['fid'], weights=inside.astype(float), minlength=nfilt)
        ok = (den > 0) & (npt >= 2)
        return np.where(ok, num / np.where(ok, den, 1.), 0.)

    def _distance_factor(self, zmc):
        '''Flux scaling from the template redshift `MB.zgal` to `zmc`.

        Templates are made for a source at `MB.zgal`, with fnu = L_nu * (1+z) / (4 pi D_L^2), so that each
        amplitude is a mass. Moving the source to `zmc` scales the flux by
        [(1+zmc)/D_L(zmc)^2] / [(1+zgal)/D_L(zgal)^2]; with this, the amplitudes mean the same mass for
        any template redshift (e.g. templates remade at the best-fit redshift after the fit).
        '''
        zgal = float(self.MB.zgal)
        zmc = float(zmc)
        if zmc == zgal:
            return 1.
        key = (zgal, zmc, id(self.MB.cosmo))
        hit = getattr(self, '_dist_cache', None)
        if hit is not None and hit[0] == key:
            return hit[1]
        cosmo = self.MB.cosmo
        dl_g = cosmo.luminosity_distance(zgal).value
        dl_m = cosmo.luminosity_distance(zmc).value
        fac = (1. + zmc) / (1. + zgal) * (dl_g / dl_m)**2
        self._dist_cache = (key, fac)
        return fac

    def _attenuate(self, lam_r, yy, zmc, Av, xhi, f_apply_igm, f_apply_dust):
        if f_apply_igm:
            yy = yy * self._igm_transmission(lam_r, zmc, xhi=xhi)
        if f_apply_dust:
            yy = yy * self._dust_factor(lam_r, Av)
        return yy

    def _project(self, nr, xx, yy, zmc, Av, xhi=None, f_apply_igm=True, f_apply_dust=True,
                 lib_all=False, full=None):
        '''Model at redshift `zmc` for library rows (`nr`, `xx`, `yy`).

        Parameters
        ----------
        nr, xx, yy : arrays
            Row index, observed wavelength at `MB.zgal`, and flux (fnu) from a template library.
        lib_all : bool
            If True, `xx`/`yy` are the full-resolution spectrum, and the attenuated spectrum is returned
            at observed wavelengths for `zmc`.
        full : tuple (xx_full, yy_full), or callable returning it
            The full-resolution spectrum of the same model; needed for the broadband rows.

        Returns
        -------
        nr, yy, xx : arrays
            For the data library, `xx` is unchanged (data wavelengths and filter centres).
        '''
        zgal = self.MB.zgal
        if lib_all:
            lam_r = xx / (1. + zgal)
            yy = self._attenuate(lam_r, yy, zmc, Av, xhi, f_apply_igm, f_apply_dust)
            return nr, yy * self._distance_factor(zmc), lam_r * (1. + zmc)

        NRbb_lim = self.MB.NRbb_lim
        yy_out = np.zeros(len(yy), dtype=float)

        # Spectra; take the library at the rest-frame wavelength of each data pixel.
        con_spec = (nr < NRbb_lim)
        if np.any(con_spec):
            xs = xx[con_spec]
            ys = yy[con_spec]
            lam_r = xs / (1. + zmc)
            if zmc != zgal:
                order = np.argsort(xs, kind='mergesort')
                ys = np.interp(lam_r, xs[order] / (1. + zgal), ys[order])
            yy_out[con_spec] = self._attenuate(lam_r, ys, zmc, Av, xhi, f_apply_igm, f_apply_dust)

        # Broadband; integrate the attenuated full spectrum over each filter.
        con_bb = ~con_spec
        if np.any(con_bb):
            if callable(full):
                full = full()
            xx_full, yy_full = full
            lam_r = xx_full / (1. + zgal)
            yf = self._attenuate(lam_r, yy_full, zmc, Av, xhi, f_apply_igm, f_apply_dust)
            fbb = self._band_fluxes(lam_r, yf, zmc)
            jj = (nr[con_bb] - NRbb_lim).astype(int)
            ok = (jj >= 0) & (jj < len(fbb))
            tmp = np.zeros(len(jj), dtype=float)
            tmp[ok] = fbb[jj[ok]]
            yy_out[con_bb] = tmp

        return nr, yy_out * self._distance_factor(zmc), xx

    def _bb_lib(self, name):
        '''Rows of the full library `MB.<name>_all` that any filter can see within the redshift range.'''
        MB = self.MB
        full = getattr(MB, name + '_all')
        cache = self.__dict__.setdefault('_bb_lib_cache', {})
        hit = cache.get(name)
        if hit is not None and hit[0] is full:
            return hit[1]
        lam_r = full[:,1] / (1. + MB.zgal)
        if getattr(MB, 'fzmc', 0) == 1:
            zlo = min(MB.zgal, getattr(MB, 'zmcmin', MB.zgal))
            zhi = max(MB.zgal, getattr(MB, 'zmcmax', MB.zgal))
        else:
            zlo = zhi = MB.zgal
        fc = self._filter_grid()
        sub = full
        if len(lam_r) > 1 and np.all(np.diff(lam_r) > 0) and len(fc['lmin']) > 0:
            i0 = max(int(np.searchsorted(lam_r, np.min(fc['lmin']) / (1. + zhi))) - 2, 0)
            i1 = min(int(np.searchsorted(lam_r, np.max(fc['lmax']) / (1. + zlo))) + 2, len(lam_r))
            if i1 > i0:
                sub = full[i0:i1]
        cache[name] = (full, sub)
        return sub

    def _full_lib(self, lib):
        '''The full-resolution library that goes with the data library `lib`.'''
        MB = self.MB
        for name in ['lib', 'lib_neb', 'lib_agn']:
            if getattr(MB, name, None) is lib:
                return getattr(MB, name + '_all', None)
        return None

    def _single(self, A00, Av, coln, zgal, lib, f_apply_dust, f_apply_igm, xhi):
        '''Shared part of get_template_single.'''
        nr = lib[:,0]
        xx = lib[:,1] # observed wavelength at MB.zgal
        yy = lib[:,coln]
        lib_full = self._full_lib(lib)
        f_lib_all = lib_full is None
        full = None if f_lib_all else (lib_full[:,1], lib_full[:,coln])
        nr, yy, xx = self._project(nr, xx, yy, zgal, Av, xhi=xhi, f_apply_igm=f_apply_igm,
                                   f_apply_dust=f_apply_dust, lib_all=f_lib_all, full=full)
        return A00 * yy, xx


class Func(_ModelProjection):
    '''
    The list of (possible) `Func` attributes is given below:

    Attributes
    ----------
    '''
    def __init__(self, MB, use_inoue=None):
        '''
        Parameters
        ----------
        dust_model : int
            0 for Calzetti.
        '''
        self.ID = MB.ID
        self.ZZ = MB.Zall
        self.age = MB.age
        self.AA = MB.nage
        self.tau0 = MB.tau0
        self.MB = MB
        # IGM model; Inoue+14 unless IGM_MODEL is DIJKSTRA (or use_inoue is given).
        self.use_inoue = self._igm_use_inoue(MB, use_inoue)
        if self.use_inoue:
            self.cls_inoue = inoue_igm(self.MB)

        self.dust_model = MB.dust_model
        self.DIR_TMP = MB.DIR_TMP

        if MB.f_dust:
            self.Temp = MB.Temp

        try:
            self.filts = MB.filts
            self.DIR_FIL = MB.DIR_FILT
        except:
            pass

        # Already Read or not;
        self.f_af = False
        self.f_af0 = False


    def open_spec_fits(self, fall:int=0, orig:bool=False, f_neb=False, f_agn=False):
        '''Load template in obs range.

        Parameters
        ----------
        fall : int
            If 1, returns full spectra.
        orig : :obj:`bool`
            If True, returns the original spectra.

        Returns
        -------
        lib : float array
            
        '''
        # ID0 = self.MB.ID
        # DIR_TMP = self.DIR_TMP
        ZZ = self.ZZ
        AA = self.AA
        bfnc = self.MB.bfnc
        tau0 = np.arange(0,1,1)
        ntau0 = len(tau0)

        # ASDF;
        if fall == 0:
            # app = ''
            hdu0 = self.MB.af['spec']
        elif fall == 1:
            # app = 'all_'
            hdu0 = self.MB.af['spec_full']

        if f_neb:
            NZ = len(ZZ)
            NU = len(self.MB.logUs)
            for zz,Z in enumerate(ZZ):
                for uu,logU in enumerate(self.MB.logUs):
                    if zz == 0 and uu == 0:
                        nr = hdu0['colnum']
                        xx = hdu0['wavelength']
                        coln = int(2 + NZ * NU)
                        lib = np.zeros((len(nr), coln), dtype=float)
                        lib[:,0] = nr[:]
                        lib[:,1] = xx[:]
                    if orig:
                        colname = 'fspec_orig_nebular_Z%d'%zz + '_logU%d'%uu
                    else:
                        colname = 'fspec_nebular_Z%d'%zz + '_logU%d'%uu
                    colnall = int(2 + zz * NU + uu) # 2 takes account of wavelength and AV columns.
                    lib[:,colnall] = hdu0[colname]
        elif f_agn:
            NZ = len(ZZ)
            NU = len(self.MB.AGNTAUs)
            for zz,Z in enumerate(ZZ):
                for uu,logU in enumerate(self.MB.AGNTAUs):
                    if zz == 0 and uu == 0:
                        nr = hdu0['colnum']
                        xx = hdu0['wavelength']
                        coln = int(2 + NZ * NU)
                        lib = np.zeros((len(nr), coln), dtype=float)
                        lib[:,0] = nr[:]
                        lib[:,1] = xx[:]
                    if orig:
                        colname = 'fspec_orig_agn_Z%d'%zz + '_AGNTAU%d'%uu
                    else:
                        colname = 'fspec_agn_Z%d'%zz + '_AGNTAU%d'%uu
                    colnall = int(2 + zz * NU + uu) # 2 takes account of wavelength and AV columns.
                    lib[:,colnall] = hdu0[colname]
        else:
            for pp in range(ntau0):
                for zz in range(len(ZZ)):
                    Z = ZZ[zz]
                    NZ = bfnc.Z2NZ(Z)
                    if zz == 0 and pp == 0:
                        nr = hdu0['colnum']
                        xx = hdu0['wavelength']
                        lib = np.zeros((len(nr), 2+len(AA)*len(ZZ)*len(tau0)), dtype='float')
                        lib[:,0] = nr[:]
                        lib[:,1] = xx[:]

                    for aa in range(self.MB.npeak):
                        coln = int(2+aa)
                        if orig:
                            colname = 'fspec_orig_' + str(zz) + '_' + str(aa) + '_' + str(pp)
                        else:
                            colname = 'fspec_' + str(zz) + '_' + str(aa) + '_' + str(pp)
                        colnall = int(2 + pp*len(ZZ)*len(AA) + zz*len(AA) + aa) # 2 takes account of wavelength and AV columns.
                        lib[:,colnall] = hdu0[colname]

        return lib


    def open_spec_dust_fits(self, fall:int = 0, orig:bool = False):
        '''Loads dust template in obs range.
        `orig` is accepted for symmetry with open_spec_fits; dust templates have no separate original version.
        '''
        if fall == 0:
            hdu0 = self.MB.af['spec_dust']
        elif fall == 1:
            hdu0 = self.MB.af['spec_dust_full']

        nr = hdu0['colnum']
        xx = hdu0['wavelength']
        
        lib = np.zeros((len(nr), 2+len(self.Temp)), dtype='float')
        lib[:,0] = nr[:]
        lib[:,1] = xx[:]

        for aa in range(len(self.Temp)):
            coln = int(2 + aa)
            colname = 'fspec_' + str(aa)
            colnall = int(2 + aa)
            lib[:,colnall] = hdu0[colname]
        return lib


    def get_total_flux(self, par, f_Alog=True, lib_all=True, pp=0, lib=None, f_get_Mtot=False, f_check_limit=True):
        '''get total flux for a given set of parameter.

        Parameters
        ----------
        par : library
            contains parameters. Needs to include: ['Z','A']

        Returns
        -------
        nr, xx, yy : float arrays
            xx is OBSERVED wavelength at z=MB.zgal
        '''
        Mtot:float = 0
        if lib is None:
            if lib_all:
                lib = self.MB.lib_all
            else:
                lib = self.MB.lib

        MB = self.MB
        nZZ, nAA = len(self.ZZ), len(self.AA)
        for aa in range(MB.npeak):
            kA, kZ = _KEYS_A[aa], _KEYS_Z[aa]
            if MB.ZEVOL==1 or aa == 0:
                Z = par[kZ]
                NZ = MB.bfnc.Z2NZ(Z)

            if f_check_limit:
                # Check limit;
                if par[kA] < MB.Amin:
                    par[kA] = MB.Amin
                if par[kA] > MB.Amax:
                    par[kA] = MB.Amax
                # Z limit:
                if aa == 0 or MB.ZEVOL == 1:
                    if par[kZ] < MB.Zmin:
                        par[kZ] = MB.Zmin
                    if par[kZ] > MB.Zmax:
                        par[kZ] = MB.Zmax

            # Is A in logspace?
            if f_Alog:
                A00 = 10**par[kA]
            else:
                A00 = par[kA]

            coln = int(2 + pp*nZZ*nAA + NZ*nAA + aa)

            if f_get_Mtot:
                mslist = MB.af['ML']['ML_'+str(NZ)][aa]
                Mtot += 10**(par[kA] + np.log10(mslist))

            if aa == 0:
                nr = lib[:,0]
                xx = lib[:,1] # This is OBSERVED wavelength range at z=zgal
                yy = A00 * lib[:,coln]
            else:
                yy += A00 * lib[:,coln]

        if f_get_Mtot:
            return nr, xx, yy, Mtot
        else:
            return nr, xx, yy


    def get_total_flux_agn(self, par, f_Alog=True, lib_all=True, lib=None):
        '''get total flux for a given set of parameter.

        Parameters
        ----------
        par : library
            contains parameters
        '''
        if lib is None:
            if lib_all:
                lib = self.MB.lib_agn_all
            else:
                lib = self.MB.lib_agn

        aa = 0
        if self.MB.ZEVOL==1 or aa == 0:
            Z = par['Z'+str(aa)]
            NZ = self.MB.bfnc.Z2NZ(Z)

        try:
            Aagn = par['Aagn']
            AGNTAU = par['AGNTAU']
            nAGNTAU = np.argmin(np.abs(self.MB.AGNTAUs - AGNTAU))
        except: # This is exception for initial minimizing;
            Aagn = -99
            AGNTAU = self.MB.AGNTAUs[0]
            nAGNTAU = 0

        # AGNTAU
        NAGNT = self.MB.nAGNTAU

        # Check limit;
        if Aagn < self.MB.Amin:
            Aagn = self.MB.Amin
        if Aagn > self.MB.Amax:
            Aagn = self.MB.Amax

        # Z limit:
        if aa == 0 or self.MB.ZEVOL == 1:
            if par['Z%d'%aa] < self.MB.Zmin:
                par['Z%d'%aa] = self.MB.Zmin
            if par['Z%d'%aa] > self.MB.Zmax:
                par['Z%d'%aa] = self.MB.Zmax

        # Is A in logspace?
        if f_Alog:
            A00 = 10**Aagn
        else:
            A00 = Aagn

        coln = int(2 + NZ*NAGNT + nAGNTAU)

        if aa == 0:
            nr = lib[:,0]
            xx = lib[:,1] # This is OBSERVED wavelength range at z=zgal
            yy = A00 * lib[:,coln]
        # else:
        #     yy += A00 * lib[:,coln]

        # if True:#lib_all:
        #     import matplotlib.pyplot as plt
        #     plt.close()
        #     plt.plot(xx, yy, ls='None', marker='o')
        #     plt.show()
        #     hoge

        return nr, xx, yy


    def get_total_flux_neb(self, par, f_Alog=True, lib_all=True, lib=None):
        '''get total flux for a given set of parameter.

        Parameters
        ----------
        par : library
            contains parameters
        '''
        if lib is None:
            if lib_all:
                lib = self.MB.lib_neb_all
            else:
                lib = self.MB.lib_neb

        aa = 0
        if self.MB.ZEVOL==1 or aa == 0:
            Z = par['Z'+str(aa)]
            NZ = self.MB.bfnc.Z2NZ(Z)

        try:
            Aneb = par['Aneb']
            logU = par['logU']
            nlogU = np.argmin(np.abs(self.MB.logUs - logU))
        except: # This is exception for initial minimizing;
            Aneb = -99
            logU = self.MB.logUs[0]
            nlogU = 0

        # try:
        #     Aagn = par['Aagn']
        #     AGNTAU = par['AGNTAU']
        #     nAGNTAU = np.argmin(np.abs(self.MB.AGNTAUs - AGNTAU))
        # except: # This is exception for initial minimizing;
        #     Aagn = -99
        #     AGNTAU = self.MB.AGNTAUs[0]
        #     nAGNTAU = 0

        # logU
        NU = self.MB.nlogU
        # # AGNTAU
        # NAGNT = self.MB.nAGNTAU

        # Check limit;
        if Aneb < self.MB.Amin:
            Aneb = self.MB.Amin
        if Aneb > self.MB.Amax:
            Aneb = self.MB.Amax

        # if Aagn < self.MB.Amin:
        #     Aagn = self.MB.Amin
        # if Aagn > self.MB.Amax:
        #     Aagn = self.MB.Amax

        # Z limit:
        if aa == 0 or self.MB.ZEVOL == 1:
            if par['Z%d'%aa] < self.MB.Zmin:
                par['Z%d'%aa] = self.MB.Zmin
            if par['Z%d'%aa] > self.MB.Zmax:
                par['Z%d'%aa] = self.MB.Zmax

        # Is A in logspace?
        if f_Alog:
            A00 = 10**Aneb
            # Aagn00 = 10**Aagn
        else:
            A00 = Aneb
            # Aagn00 = Aagn

        coln = int(2 + NZ*NU + nlogU)

        if aa == 0:
            nr = lib[:,0]
            xx = lib[:,1] # This is OBSERVED wavelength range at z=zgal
            yy = A00 * lib[:,coln]
        # else:
        #     yy += A00 * lib[:,coln]

        return nr, xx, yy


    def get_template_single(self, A00, Av, index_age, Z, zgal, lib, logU=None, AGNTAU=None, f_apply_dust=True, EBVratio=2.27,
                            f_apply_igm=True, xhi=None):
        '''
        Parameters
        ----------
        EBVratio : float
            E(B-V)_neb / E(B-V)_st. 
            Useful table in https://iopscience.iop.org/article/10.3847/1538-4357/aba35e/pdf

        Returns
        -------
        A00 * yyd_sort, xxd_sort : float arrays
            Flux (fnu) and wavelength (AA; observed frame)

        Notes
        -----
        This function is only used in plot_sed.py.
        Common function for mebular and nonnebular temlates.
        '''
        tau0 = self.tau0
        ZZ = self.ZZ
        AA = self.AA
        bfnc = self.MB.bfnc
        NZ = bfnc.Z2NZ(Z)

        pp0 = np.random.uniform(low=0, high=len(tau0), size=(1,))
        pp = int(pp0[0])
        if pp>=len(tau0):
            pp += -1

        if logU is not None:
            NU = len(self.MB.logUs)
            # Dust attenuation to nebulae
            Av *= EBVratio
            nlogU = np.argmin(np.abs(self.MB.logUs - logU))
            coln = int(2 + NZ*NU + nlogU)
        elif AGNTAU is not None:
            NU = len(self.MB.AGNTAUs)
            nAGNTAU = np.argmin(np.abs(self.MB.AGNTAUs - AGNTAU))
            coln = int(2 + NZ*NU + nAGNTAU)
        else:
            coln = int(2 + pp*len(ZZ)*len(AA) + NZ*len(AA) + index_age)

        return self._single(A00, Av, coln, zgal, lib, f_apply_dust, f_apply_igm, xhi)


    def get_template(self, par, f_Alog:bool=True, nprec:int=1, f_val:bool=False, lib_all:bool=False, f_nrd:bool=False, 
        f_apply_dust:bool=True, f_apply_igm=True, xhi=None, deltaz_lim=0.1, f_neb=False, EBVratio:float=2.27, f_agn=False):
        '''Makes model template for a given parameter set, ``par``.

        Parameters
        ----------
        nprec, deltaz_lim :
            Not used; kept for backward compatibility.
        lib_all : bool
            If True, returns the full-resolution model spectrum (observed wavelengths at the redshift of `par`).
            Otherwise, the model for the data: spectral pixels and broadband fluxes (filter averages), on the
            data wavelengths. See `_ModelProjection`.
        xhi : float
            log of the IGM neutral fraction; used by the Dijkstra IGM model only.
        f_apply_dust : bool
            Apply dust attenuation to nebular emission.
        EBVratio : float
            E(B-V)_neb / E(B-V)_st. 
            Useful table in https://iopscience.iop.org/article/10.3847/1538-4357/aba35e/pdf
        f_neb : bool
            Expect to explore nebular template or not.

        Notes
        -----
        This function is only used in plot_sed.py.
        Common function for mebular and nonnebular temlates.
        '''
        ZZ = self.ZZ
        AA = self.AA
        bfnc = self.MB.bfnc

        if f_val:
            par = par.params

        if self.MB.fzmc == 1:
            zmc = _get_zmc(par, self.MB.zgal)
        else:
            zmc = self.MB.zgal

        # AV limit;
        if par['AV0'] < self.MB.Avmin:
            par['AV0'] = self.MB.Avmin
        if par['AV0'] > self.MB.Avmax:
            par['AV0'] = self.MB.Avmax
        Av = par['AV0']

        if f_neb:
            # Dust attenuation to nebulae
            Av *= EBVratio

        if f_neb:
            # Get total flux;
            nr, xx, yy = self.get_total_flux_neb(par, f_Alog=f_Alog, lib_all=lib_all)
        elif f_agn:
            nr, xx, yy = self.get_total_flux_agn(par, f_Alog=f_Alog, lib_all=lib_all)
        else:
            nr, xx, yy = self.get_total_flux(par, f_Alog=f_Alog, lib_all=lib_all)

        if lib_all:
            full = None
        else:
            def full():
                # Only the part of the full spectrum that the filters can see;
                if f_neb:
                    out = self.get_total_flux_neb(par, f_Alog=f_Alog, lib_all=True, lib=self._bb_lib('lib_neb'))
                elif f_agn:
                    out = self.get_total_flux_agn(par, f_Alog=f_Alog, lib_all=True, lib=self._bb_lib('lib_agn'))
                else:
                    out = self.get_total_flux(par, f_Alog=f_Alog, lib_all=True, lib=self._bb_lib('lib'))
                return out[1], out[2]

        nr, yy, xx = self._project(nr, xx, yy, zmc, Av, xhi=xhi, f_apply_igm=f_apply_igm,
                                   f_apply_dust=f_apply_dust, lib_all=lib_all, full=full)
        if not f_nrd:
            return yy, xx
        else:
            return nr, yy, xx


    def tmp04_dust(self, par, nprec=1, return_full=False):
        '''
        Makes model template with a given param setself.
        Also dust attenuation.
        '''
        try:
            m_dust = par['MDUST']
            t_dust = par['TDUST']
        except: # This is exception for initial minimizing;
            m_dust = -99
            t_dust = 0

        if return_full:
            lib = self.MB.lib_dust_all
        else:
            lib = self.MB.lib_dust

        nr = lib[:,0]
        xx = lib[:,1] # This is OBSERVED wavelength range at z=zgal
        coln = 2+int(t_dust+0.5)
        yy = 10**m_dust * lib[:,coln]

        if self.MB.fzmc == 1:
            zmc = _get_zmc(par, self.MB.zgal)
        else:
            zmc = self.MB.zgal

        if return_full:
            return yy, xx

        # How much does this cost in time?
        if round(zmc,nprec) != round(self.MB.zgal,nprec):
            xx_s = xx / (1+self.MB.zgal) * (1+zmc)
            yy_s = interp_nearest(xx, yy, xx_s) * self._distance_factor(zmc)
        else:
            xx_s = xx
            yy_s = yy

        return yy_s, xx_s


class Func_tau(_ModelProjection):
    '''
    '''
    def __init__(self, MB, use_inoue=None):
        '''
        Parameters
        ----------
        dust_model : int
            0 for Calzetti. 1 for MW. 4 for Kriek Conroy
        '''
        self.MB = MB
        self.ID = MB.ID
        self.ZZ = MB.Zall
        self.AA = MB.nage
        self.tau = MB.tau

        self.dust_model = MB.dust_model
        self.DIR_TMP = MB.DIR_TMP
        # IGM model; Inoue+14 unless IGM_MODEL is DIJKSTRA (or use_inoue is given).
        self.use_inoue = self._igm_use_inoue(MB, use_inoue)
        if self.use_inoue:
            self.cls_inoue = inoue_igm(self.MB)

        if MB.f_dust:
            self.Temp = MB.Temp

        try:
            self.filts = MB.filts
            self.DIR_FIL = MB.DIR_FILT
        except:
            pass

        # Already Read or not;
        self.f_af = False
        self.f_af0 = False


    def open_spec_dust_fits(self, fall:int = 0, orig:bool = False):
        '''
        Load dust template in obs range.
        `orig` is accepted for symmetry with open_spec_fits; dust templates have no separate original version.
        '''
        ID0 = self.MB.ID
        tau0= self.MB.tau0
        ZZ = self.ZZ
        AA = self.AA
        bfnc = self.MB.bfnc #Basic(ZZ)

        # self.MB.af = asdf.open(self.DIR_TMP + 'spec_all_' + self.ID + '.asdf')
        # self.MB.af0 = asdf.open(self.DIR_TMP + 'spec_all.asdf')

        if fall == 0:
            app = ''
            hdu0 = self.MB.af['spec_dust']
        elif fall == 1:
            app = 'all_'
            hdu0 = self.MB.af['spec_dust_full']

        DIR_TMP = self.DIR_TMP
        nr = hdu0['colnum']
        xx = hdu0['wavelength']
        
        lib = np.zeros((len(nr), 2+len(self.Temp)), dtype='float')
        lib[:,0] = nr[:]
        lib[:,1] = xx[:]

        for aa in range(len(self.Temp)):
            coln = int(2 + aa)
            colname = 'fspec_' + str(aa)
            colnall = int(2 + aa) # 2 takes account of wavelength and AV columns.
            lib[:,colnall] = hdu0[colname]
            if fall==1 and False:
                import matplotlib.pyplot as plt
                plt.close()
                plt.plot(lib[:,1],lib[:,coln],linestyle='-')
                plt.show()
        return lib


    def open_spec_fits(self, fall=0, orig=False, f_neb=False, f_agn=False):
        '''
        Loads template in obs range.
        '''
        ZZ = self.ZZ
        NZ = len(ZZ)

        # ASDF;
        if fall == 0:
            # app = ''
            hdu0 = self.MB.af['spec']
        elif fall == 1:
            # app = 'all_'
            hdu0 = self.MB.af['spec_full']

        if f_neb:
            NU = len(self.MB.logUs)
            for zz,Z in enumerate(ZZ):
                for uu,logU in enumerate(self.MB.logUs):
                    if zz == 0 and uu == 0:
                        nr = hdu0['colnum']
                        xx = hdu0['wavelength']
                        coln = int(2 + NZ * NU)
                        lib = np.zeros((len(nr), coln), dtype=float)
                        lib[:,0] = nr[:]
                        lib[:,1] = xx[:]
                    if orig:
                        colname = 'fspec_orig_nebular_Z%d'%zz + '_logU%d'%uu
                    else:
                        colname = 'fspec_nebular_Z%d'%zz + '_logU%d'%uu
                    colnall = int(2 + zz * NU + uu) # 2 takes account of wavelength and AV columns.
                    lib[:,colnall] = hdu0[colname]
        elif f_agn:
            NU = len(self.MB.AGNTAUs)
            for zz,Z in enumerate(ZZ):
                for uu,AGNTAU in enumerate(self.MB.AGNTAUs):
                    if zz == 0 and uu == 0:
                        nr = hdu0['colnum']
                        xx = hdu0['wavelength']
                        coln = int(2 + NZ * NU)
                        lib = np.zeros((len(nr), coln), dtype=float)
                        lib[:,0] = nr[:]
                        lib[:,1] = xx[:]
                    if orig:
                        colname = 'fspec_orig_agn_Z%d'%zz + '_AGNTAU%d'%uu
                    else:
                        colname = 'fspec_agn_Z%d'%zz + '_AGNTAU%d'%uu
                    colnall = int(2 + zz * NU + uu) # 2 takes account of wavelength and AV columns.
                    lib[:,colnall] = hdu0[colname]
        else:
            NT = self.MB.ntau
            NA = self.MB.nage
            for zz,Z in enumerate(ZZ):
                for tt,TT in enumerate(self.MB.tau):                
                    for ss,TA in enumerate(self.MB.ageparam):
                        if zz == 0 and tt == 0 and ss == 0:
                            nr = hdu0['colnum']
                            xx = hdu0['wavelength']
                            coln = int(2 + NZ * NT * NA)
                            lib = np.zeros((len(nr), coln), dtype=float)
                            lib[:,0] = nr[:]
                            lib[:,1] = xx[:]
                        if orig:
                            colname = 'fspec_orig_' + str(zz) + '_' + str(tt) + '_' + str(ss)
                        else:
                            colname = 'fspec_' + str(zz) + '_' + str(tt) + '_' + str(ss)
                        colnall = int(2 + zz * NT * NA + tt * NA + ss) # 2 takes account of wavelength and AV columns.
                        lib[:,colnall] = hdu0[colname]
        return lib


    def get_total_flux(self, par, f_Alog=True, lib_all=True, pp=0, lib=None, f_get_Mtot=False, f_check_limit=True):
        '''
        '''
        Mtot = 0
        if lib is None:
            lib = self.MB.lib_all if lib_all else self.MB.lib
        for aa in range(self.MB.npeak):
            if self.MB.ZEVOL==1 or aa == 0:
                if f_check_limit:
                    # Z limit:
                    if par['Z%d'%aa] < self.MB.Zmin:
                        par['Z%d'%aa] = self.MB.Zmin
                    if par['Z%d'%aa] > self.MB.Zmax:
                        par['Z%d'%aa] = self.MB.Zmax
                Z = par['Z%d'%aa]
            else:
                pass

            if f_check_limit:
                # A
                if par['A'+str(aa)] < self.MB.Amin:
                    par['A'+str(aa)] = self.MB.Amin
                if par['A'+str(aa)] > self.MB.Amax:
                    par['A'+str(aa)] = self.MB.Amax

                if par['TAU'+str(aa)] < self.MB.taumin:
                    par['TAU'+str(aa)] = self.MB.taumin
                if par['TAU'+str(aa)] > self.MB.taumax:
                    par['TAU'+str(aa)] = self.MB.taumax

                if par['AGE'+str(aa)] < self.MB.agemin:
                    par['AGE'+str(aa)] = self.MB.agemin
                if par['AGE'+str(aa)] > self.MB.agemax:
                    par['AGE'+str(aa)] = self.MB.agemax

            # Is A in logspace?
            if f_Alog:
                A00 = 10**par['A'+str(aa)]
            else:
                A00 = par['A'+str(aa)]

            tau,age = par['TAU%d'%aa],par['AGE%d'%aa]

            NZ, NT, NA = self.MB.bfnc.Z2NZ(Z,tau,age)
            # Library columns are ordered as (Z, tau, age-grid); see open_spec_fits.
            coln = int(2 + NZ*self.MB.ntau*self.MB.nage + NT*self.MB.nage + NA)
            mslist = self.MB.af['ML']['ML_'+str(NZ)+'_'+str(NT)][NA]
            Mtot += 10**(par['A%d'%aa] + np.log10(mslist))

            if aa == 0:
                nr = lib[:, 0]
                xx = lib[:, 1] # This is OBSERVED wavelength range at z=zgal
                yy = A00 * lib[:, coln]
            else:
                yy += A00 * lib[:, coln]

        if f_get_Mtot:
            return nr, xx, yy, Mtot
        else:
            return nr, xx, yy


    def get_total_flux_agn(self, par, f_Alog=True, lib_all=True, pp=0, lib=None, f_get_Mtot=False, f_check_limit=True):
        '''
        '''
        if lib is None:
            if lib_all:
                lib = self.MB.lib_agn_all
            else:
                lib = self.MB.lib_agn

        Mtot = 0
        try:
            Aagn = par['Aagn']
            AGNTAU = par['AGNTAU']
            nAGNTAU = np.argmin(np.abs(self.MB.AGNTAUs - AGNTAU))
        except: # This is exception for initial minimizing;
            Aagn = -99
            AGNTAU = self.MB.AGNTAUs[0]
            nAGNTAU = 0

        # logU
        NU = len(self.MB.AGNTAUs)
        # Check limit;
        if f_check_limit:
            if Aagn < self.MB.Amin:
                Aagn = self.MB.Amin
            if Aagn > self.MB.Amax:
                Aagn = self.MB.Amax

        # Is A in logspace?
        if f_Alog:
            A00 = 10**Aagn
        else:
            A00 = Aagn

        aa = 0
        if self.MB.ZEVOL==1 or aa == 0:
            if f_check_limit:
                # Z limit:
                if par['Z%d'%aa] < self.MB.Zmin:
                    par['Z%d'%aa] = self.MB.Zmin
                if par['Z%d'%aa] > self.MB.Zmax:
                    par['Z%d'%aa] = self.MB.Zmax
            Z = par['Z%d'%aa]
            NZ = np.argmin(np.abs(self.MB.Zall-Z))

        coln = int(2 + NZ*NU + nAGNTAU)
        if aa == 0:
            nr = lib[:, 0]
            xx = lib[:, 1] # This is OBSERVED wavelength range at z=zgal
            yy = A00 * lib[:, coln]
        else:
            yy += A00 * lib[:, coln]

        if f_get_Mtot:
            return nr, xx, yy, Mtot
        else:
            return nr, xx, yy


    def get_total_flux_neb(self, par, f_Alog=True, lib_all=True, lib=None, f_get_Mtot=False, f_check_limit=True):
        '''
        '''
        if lib is None:
            if lib_all:
                lib = self.MB.lib_neb_all
            else:
                lib = self.MB.lib_neb

        Mtot = 0
        try:
            Aneb = par['Aneb']
            logU = par['logU']
            nlogU = np.argmin(np.abs(self.MB.logUs - logU))
        except: # This is exception for initial minimizing;
            Aneb = -99
            logU = self.MB.logUs[0]
            nlogU = 0

        # logU
        NU = len(self.MB.logUs)
        # Check limit;
        if f_check_limit:
            if Aneb < self.MB.Amin:
                Aneb = self.MB.Amin
            if Aneb > self.MB.Amax:
                Aneb = self.MB.Amax

        # Is A in logspace?
        if f_Alog:
            A00 = 10**Aneb
        else:
            A00 = Aneb

        aa = 0
        if self.MB.ZEVOL==1 or aa == 0:
            if f_check_limit:
                # Z limit:
                if par['Z%d'%aa] < self.MB.Zmin:
                    par['Z%d'%aa] = self.MB.Zmin
                if par['Z%d'%aa] > self.MB.Zmax:
                    par['Z%d'%aa] = self.MB.Zmax
            Z = par['Z%d'%aa]
            NZ = np.argmin(np.abs(self.MB.Zall-Z))

        coln = int(2 + NZ*NU + nlogU)
        if aa == 0:
            nr = lib[:, 0]
            xx = lib[:, 1] # This is OBSERVED wavelength range at z=zgal
            yy = A00 * lib[:, coln]
        else:
            yy += A00 * lib[:, coln]

        if f_get_Mtot:
            return nr, xx, yy, Mtot
        else:
            return nr, xx, yy


    def get_template_single(self, A00, Av, tau, age, Z, zgal, lib, logU=None, AGNTAU=None, f_apply_dust=True, EBVratio=2.27,
                            f_apply_igm=True, xhi=None):
        '''
        Parameters
        ----------
        EBVratio : float
            E(B-V)_neb / E(B-V)_st. 
            Useful table in https://iopscience.iop.org/article/10.3847/1538-4357/aba35e/pdf

        Returns
        -------
        A00 * yyd_sort, xxd_sort : float arrays
            Flux (fnu) and wavelength (AA; observed frame)

        Notes
        -----
        This function is only used in plot_sed.py.
        Common function for mebular and nonnebular temlates.
        '''
        NZ, NT, NA = self.MB.bfnc.Z2NZ(Z,tau,age)

        if logU is not None:
            NU = len(self.MB.logUs)
            # Dust attenuation to nebulae
            Av *= EBVratio
            nlogU = np.argmin(np.abs(self.MB.logUs - logU))
            coln = int(2 + NZ*NU + nlogU)
        elif AGNTAU is not None:
            NU = len(self.MB.AGNTAUs)
            nAGNTAU = np.argmin(np.abs(self.MB.AGNTAUs - AGNTAU))
            coln = int(2 + NZ*NU + nAGNTAU)
        else:
            coln = int(2 + NZ*self.MB.ntau*self.MB.nage + NT*self.MB.nage + NA)

        return self._single(A00, Av, coln, zgal, lib, f_apply_dust, f_apply_igm, xhi)


    def tmp04_dust(self, par, nprec=1, return_full=False):
        '''
        Makes model template with a given param setself.
        Also dust attenuation.
        '''
        try:
            m_dust = par['MDUST']
            t_dust = par['TDUST']
        except: # This is exception for initial minimizing;
            m_dust = -99
            t_dust = 0

        if return_full:
            lib = self.MB.lib_dust_all
        else:
            lib = self.MB.lib_dust

        nr = lib[:,0]
        xx = lib[:,1] # This is OBSERVED wavelength range at z=zgal
        coln= 2+int(t_dust+0.5)
        yy = 10**m_dust * lib[:,coln]

        if return_full:
            return yy, xx

        if self.MB.fzmc == 1:
            zmc = _get_zmc(par, self.MB.zgal)
        else:
            zmc = self.MB.zgal

        # How much does this cost in time?
        if round(zmc,nprec) != round(self.MB.zgal,nprec):
            xx_s = xx / (1+self.MB.zgal) * (1+zmc)
            yy_s = interp_nearest(xx, yy, xx_s) * self._distance_factor(zmc)
        else:
            xx_s = xx
            yy_s = yy

        return yy_s, xx_s


    def get_template(self, par, f_Alog:bool=True, nprec:int=1, f_val:bool=False, lib_all:bool=False, f_nrd:bool=False, 
        f_apply_dust:bool=True, f_apply_igm=True, xhi=None, deltaz_lim=0.1, f_neb=False, EBVratio:float=2.27, f_agn=False,
        check_bound=False):
        '''
        Makes model template with a given param set.
        Also dust attenuation.

        Parameters:
        -----------
        nprec, deltaz_lim :
            Not used; kept for backward compatibility.
        lib_all : bool
            If True, returns the full-resolution model spectrum (observed wavelengths at the redshift of `par`).
            Otherwise, the model for the data: spectral pixels and broadband fluxes (filter averages), on the
            data wavelengths. See `_ModelProjection`.
        xhi : float
            log of the IGM neutral fraction; used by the Dijkstra IGM model only.
        '''
        if f_val:
            par = par.params

        if self.MB.fzmc == 1:
            zmc = _get_zmc(par, self.MB.zgal)
        else:
            zmc = self.MB.zgal

        if check_bound:
            # AV limit;
            if par['AV0'] < self.MB.Avmin:
                par['AV0'] = self.MB.Avmin
            if par['AV0'] > self.MB.Avmax:
                par['AV0'] = self.MB.Avmax
        Av = par['AV0']

        if f_neb:
            # Dust attenuation to nebulae
            Av *= EBVratio

        if f_neb:
            # @@@ Not clear why f_check_limit cannot work
            nr, xx, yy, Mtot = self.get_total_flux_neb(par, f_Alog=f_Alog, lib_all=lib_all, f_get_Mtot=True, f_check_limit=check_bound)#, f_check_limit=True)
        elif f_agn:
            nr, xx, yy, Mtot = self.get_total_flux_agn(par, f_Alog=f_Alog, lib_all=lib_all, f_get_Mtot=True, f_check_limit=check_bound)
        else:
            # @@@ Not clear why f_check_limit cannot work
            nr, xx, yy, Mtot = self.get_total_flux(par, f_Alog=f_Alog, lib_all=lib_all, f_get_Mtot=True, f_check_limit=check_bound)#, f_check_limit=True)

        if lib_all:
            full = None
        else:
            def full():
                # Only the part of the full spectrum that the filters can see;
                if f_neb:
                    out = self.get_total_flux_neb(par, f_Alog=f_Alog, lib_all=True, lib=self._bb_lib('lib_neb'))
                elif f_agn:
                    out = self.get_total_flux_agn(par, f_Alog=f_Alog, lib_all=True, lib=self._bb_lib('lib_agn'))
                else:
                    out = self.get_total_flux(par, f_Alog=f_Alog, lib_all=True, lib=self._bb_lib('lib'))
                return out[1], out[2]

        nr, yy, xx = self._project(nr, xx, yy, zmc, Av, xhi=xhi, f_apply_igm=f_apply_igm,
                                   f_apply_dust=f_apply_dust, lib_all=lib_all, full=full)
        if not f_nrd:
            return yy, xx
        else:
            return nr, yy, xx

