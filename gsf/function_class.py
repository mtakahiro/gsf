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


from .paths import filter_file
from . import native

IGM_MODELS = ('INOUE', 'DIJKSTRA')


def _grid_key(lam):
    '''Cheap identity of a wavelength grid (length and end points), as for the IGM cache.'''
    return (len(lam), float(lam[0]), float(lam[-1])) if len(lam) else (0, 0., 0.)


def _lib_columns(owner, lib):
    '''The flux columns of a template library, transposed and contiguous (one row per column).

    Summing templates over rows of this array is much faster than over strided columns of `lib`.
    Cached on `owner` per library object.
    '''
    cache = owner.__dict__.setdefault('_libT_cache', {})
    key = id(lib)
    hit = cache.get(key)
    if hit is not None and hit[0] is lib and hit[1] == lib.shape:
        return hit[2]
    libT = np.ascontiguousarray(np.asarray(lib[:,2:], dtype=float).T)
    if len(cache) > 8:
        cache.clear()
    cache[key] = (lib, lib.shape, libT)
    return libT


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
            nat = self._native_grid(lam_r, create=False) if self.use_inoue else None
            if nat is not None:
                trans, x_HI = nat.transmission(float(zmc)), None
            elif self.use_inoue:
                # Inoue+14: the optical depth is zero redward of its longest Lyman line, where the
                # transmission is exactly 1; evaluate only blueward of it.
                lam_max = getattr(self.cls_inoue, '_lam_max', None)
                blue = (lam_r < lam_max) if lam_max is not None else np.ones(len(lam_r), dtype=bool)
                if blue.all():
                    trans, x_HI = self.cls_inoue.inoue_igm_abs(lam_r, ones, zmc, cosmo=self.MB.cosmo)
                else:
                    trans, x_HI = ones, None
                    if blue.any():
                        trans[blue], x_HI = self.cls_inoue.inoue_igm_abs(lam_r[blue], ones[blue], zmc, cosmo=self.MB.cosmo)
            else:
                trans, x_HI = dijkstra_igm_abs(lam_r, ones, zmc, cosmo=self.MB.cosmo, x_HI=x_HI_lin)
            if len(cache) > 8:
                cache.clear()
            cache[grid] = (key, trans, x_HI)
        self.MB.x_HI = x_HI
        return trans

    def _dust_factor_direct(self, lam_r, Av):
        '''Dust attenuation factor at rest-frame wavelengths `lam_r`, in the input order (no cache).'''
        n = len(lam_r)
        idx = np.arange(n, dtype=float)
        yyd, _, nrd = apply_dust(np.ones(n, dtype=float), lam_r, idx, Av, dust_model=self.dust_model)
        fac = np.empty(n, dtype=float)
        fac[np.asarray(nrd).astype(int)] = yyd
        return fac

    def _dust_alam(self, lam_r, Av):
        '''A_lambda (mag) at rest-frame wavelengths `lam_r` (input order), from the dust law of `apply_dust`.'''
        n = len(lam_r)
        idx = np.arange(n, dtype=float)
        ones = np.ones(n, dtype=float)
        dm = self.dust_model
        if dm == 1:
            out = dust_mw(lam_r, ones, Av, idx, f_Alam=True)
        elif dm == 2:
            out = dust_gen(lam_r, ones, Av, idx, Rv=4.05, gamma=-0.06, Eb=2.8, f_Alam=True)
        elif dm == 3:
            out = dust_smc(lam_r, ones, Av, idx, Rv=2.74, x0=4.6, gamma=1.00, f_Alam=True)
        elif dm == 4:
            out = dust_kc(lam_r, ones, Av, idx, Rv=4.05, gamma=-0.2, f_Alam=True)
        else:
            out = dust_calz(lam_r, ones, Av, idx, f_Alam=True)
        alam = np.full(n, np.nan)
        alam[np.asarray(out[2]).astype(int)] = np.broadcast_to(np.asarray(out[3], dtype=float), (len(out[2]),))
        return alam

    def _dust_curve(self, lam_r):
        '''ln(attenuation) per unit Av on the grid `lam_r`, or None if the law is not of that form.

        All dust laws in gsf are A_lambda = Av * k(lambda), so the attenuation is exp(Av * c) with
        c = -0.4 ln(10) A_lambda(Av=1); taken from A_lambda directly, so that it does not underflow where the
        attenuation is extreme. The linearity in Av is checked once per grid; otherwise None is returned and
        the law is evaluated directly. Cached per grid (a few grids are in use at a time).
        '''
        cache = self.__dict__.setdefault('_dust_cache', {})
        key = (_grid_key(lam_r), self.dust_model)
        hit = cache.get(key)
        if hit is not None:
            return hit if hit is not False else None
        curve = False
        try:
            a1 = self._dust_alam(lam_r, 1.0)
            av_test = 2.3
            a2 = self._dust_alam(lam_r, av_test)
            if np.all(np.isfinite(a1)) and np.allclose(av_test * a1, a2, rtol=1e-12, atol=0):
                curve = -0.4 * np.log(10.) * a1
        except Exception:
            curve = False
        if len(cache) > 8:
            cache.clear()
        cache[key] = curve
        return curve if curve is not False else None

    def _dust_factor(self, lam_r, Av):
        '''Dust attenuation factor at rest-frame wavelengths `lam_r`, in the input order.'''
        c = self._dust_curve(lam_r)
        if c is None:
            return self._dust_factor_direct(lam_r, Av)
        return np.exp(float(Av) * c)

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
            fd = np.loadtxt(filter_file(b, MB.DIR_FILT), comments='#')
            lfil, ffil = _sorted_filter(fd[:,1], fd[:,2])
            lam, w = filter_grid(lfil, ffil, dlam_spec=_pixel_in_band(lam_full, lfil[0], lfil[-1]))
            lams.append(lam); ws.append(w); fids.append(np.full(len(lam), kk))
            lmins.append(lfil[0]); lmaxs.append(lfil[-1])
        fg = {'filts': filts, 'lam': np.concatenate(lams), 'w': np.concatenate(ws),
              'fid': np.concatenate(fids), 'nfilt': len(filts),
              'lmin': np.array(lmins), 'lmax': np.array(lmaxs)}
        # For the fast path of _band_fluxes (all grid points covered): segment starts and sums.
        npts = np.array([len(l) for l in lams])
        fg['npts'] = npts
        fg['starts'] = np.concatenate([[0], np.cumsum(npts)[:-1]]).astype(np.intp)
        fg['wsum'] = np.array([np.sum(w_) for w_ in ws])
        fg['lam_min'] = float(np.min(fg['lam'])) if len(fg['lam']) else 0.
        fg['lam_max'] = float(np.max(fg['lam'])) if len(fg['lam']) else 0.
        self._fg_cache = fg
        return fg

    def _native_grid(self, lam_r, create=True):
        '''C++ version of `_band_fluxes` and of the Inoue IGM for the grid `lam_r` (see gsf/native.py).

        Returns None to use the Python code: module not built or turned off, or grid not suitable. Made once
        per grid; with `create` False, only a grid already in use is returned.
        '''
        if not native.enabled():
            return None
        cache = self.__dict__.setdefault('_native_cache', {})
        key = _grid_key(lam_r)
        fg = self._filter_grid() if create else getattr(self, '_fg_cache', None)
        hit = cache.get(key)
        if hit is not None and hit[0] is fg and np.array_equal(hit[1], lam_r):
            return hit[2]
        if not create:
            return None
        lam = np.array(lam_r, dtype=float)
        grid = native.band_grid(lam, fg, igm=self.cls_inoue if self.use_inoue else None)
        if len(cache) > 8:
            cache.clear()
        cache[key] = (fg, lam, grid)
        return grid

    def _band_operator(self, lam_r, zmc):
        '''Sparse matrix B (filters x len(lam_r)) with B @ fnu = `_band_fluxes(lam_r, fnu, zmc)`.

        It holds the linear interpolation of the spectrum at each filter-grid point and the filter
        weights, normalised per filter. Cached for the last redshift on each grid, so repeated calls
        at a fixed redshift cost one sparse product.
        '''
        import scipy.sparse as sp
        cache = self.__dict__.setdefault('_band_op_cache', {})
        gkey = _grid_key(lam_r)
        hit = cache.get(gkey)
        zf = float(zmc)
        if hit is not None and hit[0] == zf:
            return hit[1]
        fg = self._filter_grid()
        n = len(lam_r)
        lam_q = fg['lam'] / (1. + zf)
        inside = (lam_q >= lam_r[0]) & (lam_q <= lam_r[-1])
        fid = fg['fid']
        nfilt = fg['nfilt']
        w = np.where(inside, fg['w'], 0.)
        den = np.bincount(fid, weights=w, minlength=nfilt)
        npt = np.bincount(fid, weights=inside.astype(float), minlength=nfilt)
        ok = (den > 0) & (npt >= 2)
        wn = w / np.where(ok, den, 1.)[fid] * ok[fid]
        # np.interp: index of the left neighbour and the fraction towards the right one.
        j = np.clip(np.searchsorted(lam_r, lam_q, side='right') - 1, 0, max(n - 2, 0))
        x0, x1 = lam_r[j], lam_r[np.minimum(j + 1, n - 1)]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(x1 > x0, (lam_q - x0) / (x1 - x0), 0.)
        t = np.clip(t, 0., 1.)
        # Many grid points fall in the same pixel: add them up on the (small) dense matrix, which needs no
        # sorting, and keep the non-zero elements.
        k = fid * n
        dense = np.bincount(k + j, weights=wn * (1. - t), minlength=nfilt * n)
        dense += np.bincount(k + np.minimum(j + 1, n - 1), weights=wn * t, minlength=nfilt * n)
        B = sp.csr_matrix(dense.reshape(nfilt, n))
        if len(cache) > 8:
            cache.clear()
        cache[gkey] = (zf, B)
        return B

    def _band_fluxes(self, lam_r, fnu, zmc):
        '''Flux of `fnu` (rest-frame grid `lam_r`, sorted) in each filter of `MB.filts`, for a source at `zmc`.

        Same as `band_average` for each filter, vectorised: the spectrum is interpolated linearly at
        the rest-frame wavelength of each grid point, so the band fluxes are continuous in `zmc`.

        At a redshift used in the previous call on the same grid (always, when the redshift is fixed),
        a cached sparse operator is used (`_band_operator`). For a new redshift, the interpolation is
        done directly, with the per-filter sums of the weights precomputed when every grid point is
        covered by the spectrum.

        With the C++ module, `_native_grid` does the same (at any redshift) for the grids it was made for.
        '''
        zf = float(zmc)
        nat = self._native_grid(lam_r, create=False)
        if nat is not None:
            return nat.bands(fnu, zf)
        hit = self.__dict__.get('_band_op_cache', {}).get(_grid_key(lam_r))
        if hit is not None and hit[0] == zf:
            return hit[1] @ fnu
        fg = self._filter_grid()
        lam_q = fg['lam'] / (1. + zf)
        nfilt = fg['nfilt']
        f = np.interp(lam_q, lam_r, fnu)
        if fg['lam_min'] / (1. + zf) >= lam_r[0] and fg['lam_max'] / (1. + zf) <= lam_r[-1]:
            # Every grid point is covered: the weights and their sums do not depend on zmc.
            num = np.add.reduceat(fg['w'] * f, fg['starts'])
            den = fg['wsum']
            ok = (den > 0) & (fg['npts'] >= 2)
            out = np.where(ok, num / np.where(ok, den, 1.), 0.)
        else:
            inside = (lam_q >= lam_r[0]) & (lam_q <= lam_r[-1])
            w = np.where(inside, fg['w'], 0.)
            num = np.bincount(fg['fid'], weights=w * f, minlength=nfilt)
            den = np.bincount(fg['fid'], weights=w, minlength=nfilt)
            npt = np.bincount(fg['fid'], weights=inside.astype(float), minlength=nfilt)
            ok = (den > 0) & (npt >= 2)
            out = np.where(ok, num / np.where(ok, den, 1.), 0.)
        # A redshift seen twice in a row on this grid (a fixed redshift) gets the cached operator from
        # the next call on; a redshift that changes at every call (sampling zmc) never pays for it.
        last = self.__dict__.setdefault('_band_last_z', {})
        gkey = _grid_key(lam_r)
        z_last, nrep = last.get(gkey, (None, 0))
        nrep = nrep + 1 if z_last == zf else 1
        if nrep >= self.BANDOP_MIN_REPEATS:
            self._band_operator(lam_r, zf)
        last[gkey] = (zf, nrep)
        return out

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
                 lib_all=False, full=None, component=None):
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
            fbb = None
            if component is not None:
                fbb = self._bb_moments_flux(component, zmc, Av, xhi, f_apply_igm, f_apply_dust)
            if fbb is None:
                if callable(full):
                    full = full()
                xx_full, yy_full = full
                lam_r = xx_full / (1. + zgal)
                self._native_grid(lam_r)
                yf = self._attenuate(lam_r, yy_full, zmc, Av, xhi, f_apply_igm, f_apply_dust)
                fbb = self._band_fluxes(lam_r, yf, zmc)
            jj = (nr[con_bb] - NRbb_lim).astype(int)
            ok = (jj >= 0) & (jj < len(fbb))
            tmp = np.zeros(len(jj), dtype=float)
            tmp[ok] = fbb[jj[ok]]
            yy_out[con_bb] = tmp

        return nr, yy_out * self._distance_factor(zmc), xx

    # Relative accuracy of the truncated series in _bb_moments, and the largest Av * (half-range of the
    # dust curve) covered by one series (beyond it, the terms of the series would cancel each other and
    # lose precision). A filter over which the dust curve changes more is split into sub-bands.
    _MOMENT_TOL = 1e-14
    _MOMENT_XMAX = 3.0
    # Spacing of the redshift nodes when zmc varies between calls (see _bb_moments_flux); None turns
    # the interpolation off (direct integration at every redshift).
    ZTAB_DZ = 1e-3
    # A node is made once the sampler has asked for it this many times (a node costs about as much as
    # ~25 direct evaluations); until then the model is integrated directly. Keeps a wide burn-in cheap.
    ZTAB_MIN_VISITS = 16
    # Calls in a row at the same redshift before the exact moments (_bb_moments) or the band operator
    # (_band_operator) are made for it; a redshift held for only a few calls (e.g. by a minimizer that
    # also moves zmc) is integrated directly.
    ZFIX_MIN_REPEATS = 20
    BANDOP_MIN_REPEATS = 8

    def _bb_moments(self, name, zmc, xhi, f_apply_igm, av_max, block):
        '''Broadband fluxes of templates `block` (c0, c1) of library `name` at redshift `zmc`, as a series in Av.

        With the attenuated spectrum f = g(lambda) exp(Av c(lambda)) sum_t A_t T_t(lambda) (g: IGM,
        c: dust curve per unit Av, see _dust_curve), the flux in filter k is

            F_k = exp(Av cbar_k) sum_n Av^n / n! sum_t A_t M_n[k, t],
            M_n[k, t] = sum_i B[k, i] g_i (c_i - cbar_k)^n T_t(lambda_i),

        with B the band operator (_band_operator) and cbar_k the middle of c over filter k. The series
        is exact; it is cut where the remainder is below _MOMENT_TOL for |Av| <= av_max. The matrices
        are small (orders x sub-bands x templates), so a call costs a few small products, independent of
        the resolution of the templates. Where the dust curve changes too much over a filter for one
        series (av_max * half-range > _MOMENT_XMAX; steep laws in the rest-frame UV), the pixels of the
        filter are grouped by their value of c into sub-bands that each satisfy the limit, and the flux
        of the filter is the sum over its sub-bands (`fid`: filter of each sub-band).
        Returns None if the dust law is not exponential in Av.
        '''
        import scipy.sparse as sp
        sub = self._bb_lib(name)
        lam_r = self._bb_lam(name)
        c = self._dust_curve(lam_r)
        if c is None:
            return None
        B = self._band_operator(lam_r, zmc).tocsr()
        g = self._igm_transmission(lam_r, zmc, xhi=xhi) if f_apply_igm else np.ones(len(lam_r))
        nfilt = B.shape[0]
        rows = np.repeat(np.arange(nfilt), np.diff(B.indptr))
        # Pixels that contribute (the IGM transmission is zero in the far UV, where c is steepest).
        base = B.data * g[B.indices]
        keep = base != 0
        rows, ipix, base = rows[keep], B.indices[keep], base[keep]
        cpix = c[ipix]
        # Sub-bands: one per filter, or bins of c no wider than the series allows.
        cmin = np.full(nfilt, np.inf)
        cmax = np.full(nfilt, -np.inf)
        np.minimum.at(cmin, rows, cpix)
        np.maximum.at(cmax, rows, cpix)
        width = 2. * self._MOMENT_XMAX / av_max
        nbin = np.ones(nfilt, dtype=np.intp)
        has = np.isfinite(cmin)
        nbin[has] = np.maximum(np.ceil((cmax[has] - cmin[has]) / width), 1).astype(np.intp)
        bin0 = np.concatenate([[0], np.cumsum(nbin)])
        cmin = np.where(has, cmin, 0.)
        ibin = np.minimum(((cpix - cmin[rows]) / width).astype(np.intp), nbin[rows] - 1)
        used, seg = np.unique(bin0[rows] + ibin, return_inverse=True)
        nseg = len(used)
        fid = np.searchsorted(bin0, used, side='right') - 1
        smin = np.full(nseg, np.inf)
        smax = np.full(nseg, -np.inf)
        np.minimum.at(smin, seg, cpix)
        np.maximum.at(smax, seg, cpix)
        cbar = 0.5 * (smin + smax)
        x = float(av_max * np.max(0.5 * (smax - smin))) if nseg else 0.
        # Smallest order with x^(N+1)/(N+1)! e^x below the tolerance.
        nmax, term = 0, 1.
        while True:
            term *= x / (nmax + 1)
            if term * np.exp(x) <= self._MOMENT_TOL:
                break
            nmax += 1
        c0, c1 = block
        # (wavelengths, templates), contiguous: the sparse products below read it row by row.
        Tt = np.ascontiguousarray(_lib_columns(self, sub)[c0:c1].T)
        # The operator of each order has the same pattern; only the values change.
        order = np.argsort(seg, kind='stable')
        ipix, val = ipix[order], base[order]
        delta = cpix[order] - cbar[seg[order]]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(seg, minlength=nseg))])
        M = np.empty((nmax + 1, nseg, c1 - c0), dtype=float)
        for n in range(nmax + 1):
            if n > 0:
                val = val * delta
            M[n] = sp.csr_matrix((val, ipix, indptr), shape=(nseg, len(lam_r))) @ Tt
        fact = np.cumprod(np.concatenate([[1.], np.arange(1, nmax + 1, dtype=float)]))
        return {'M': M, 'cbar': cbar, 'fact': fact, 'av_max': av_max, 'c0': c0, 'fid': fid, 'nfilt': nfilt}

    def _bb_lam(self, name):
        '''Rest-frame wavelengths of the broadband part of library `name` (see _bb_lib); cached.'''
        sub = self._bb_lib(name)
        cache = self.__dict__.setdefault('_bb_lam_cache', {})
        hit = cache.get(name)
        zgal = float(self.MB.zgal)
        if hit is not None and hit[0] is sub and hit[1] == zgal:
            return hit[2]
        lam_r = sub[:,1] / (1. + zgal)
        cache[name] = (sub, zgal, lam_r)
        return lam_r

    def _moment_eval(self, mom, cols, amps, Av):
        '''Broadband fluxes at the redshift of one set of moments (see _bb_moments).'''
        M = mom['M']
        nord, nseg, nt = M.shape
        cc = cols - mom['c0']
        k0 = int(cc[0])
        if len(cc) == 1 or (cc[-1] - k0 == len(cc) - 1 and np.all(np.diff(cc) == 1)):
            cc = slice(k0, k0 + len(cols)) # a view instead of a copy
        coef = Av ** np.arange(nord) / mom['fact']
        fseg = np.exp(Av * mom['cbar']) * (coef @ (M.reshape(nord * nseg, nt)[:, cc] @ amps).reshape(nord, nseg))
        return np.bincount(mom['fid'], weights=fseg, minlength=mom['nfilt'])

    def _bb_moments_flux(self, component, zmc, Av, xhi, f_apply_igm, f_apply_dust):
        '''Broadband fluxes of a model from cached moments (see _bb_moments), or None to integrate directly.

        At a fixed redshift (the same zmc for ZFIX_MIN_REPEATS calls in a row), the moments at that redshift
        are used: exact. When zmc changes between calls during MCMC sampling (`ztab_active`, set by the
        fitting code around emcee/zeus), the fluxes are interpolated (cubic) between moments made at
        redshift nodes ZTAB_DZ apart, each made once the sampler has asked for it ZTAB_MIN_VISITS times;
        the relative difference from the direct integration is ~1e-5 or less. Otherwise (minimizers,
        nested sampling), the model is integrated directly. With the C++ module, direct integration is
        faster than the nodes, and is used for every changing redshift.
        '''
        name, cols, amps = component
        if cols is None or len(cols) == 0:
            return None
        MB = self.MB
        if not self.use_inoue and getattr(MB, 'fxhi', 0):
            return None # Dijkstra IGM with a free neutral fraction: no caching in xhi.
        zf = float(zmc)
        Av = float(Av) if f_apply_dust else 0.
        av_max = 2.27 * max(abs(float(getattr(MB, 'Avmin', 0.))), abs(float(getattr(MB, 'Avmax', 4.)))) + 0.5
        if abs(Av) > av_max:
            return None
        cols = np.asarray(cols, dtype=np.intp)
        ncol = _lib_columns(self, self._bb_lib(name)).shape[0]
        # Template block: the metallicity block of these columns (all columns otherwise).
        nblk = len(self.AA) if name == 'lib' else ncol
        b0 = (int(cols.min()) // nblk) * nblk
        block = (b0, b0 + nblk) if int(cols.max()) < b0 + nblk else (0, ncol)
        xkey = None if self.use_inoue else xhi
        cache = self.__dict__.setdefault('_moment_cache', {})
        visits = self.__dict__.setdefault('_moment_visits', {})
        # Moments belong to one library: drop them when the templates are remade (new arrays).
        libs = self.__dict__.setdefault('_moment_libs', {})
        sub = self._bb_lib(name)
        if libs.get(name) is not sub:
            for d_ in (cache, visits):
                for k_ in [k_ for k_ in d_ if k_[0] == name]:
                    del d_[k_]
            libs[name] = sub
        if len(cache) > 3000:
            cache.clear()
            visits.clear()

        def get(zn):
            key = (name, zn, xkey, bool(f_apply_igm), block)
            mom = cache.get(key, False)
            if mom is False:
                mom = self._bb_moments(name, zn, xhi, f_apply_igm, av_max, block)
                cache[key] = mom
            return mom

        # Fixed redshift: the same zmc as in the last call. Sampled redshift: zmc changed in each of the
        # last calls; then interpolate between nodes. Otherwise (a new redshift once in a while), integrate
        # directly, which is exact.
        seen = self.__dict__.setdefault('_moment_seen', {})
        last, nchange, nsame = seen.get(name, (None, 0, 0))
        fixed = last == zf
        nchange = 0 if fixed else nchange + 1
        nsame = nsame + 1 if fixed else 0
        seen[name] = (zf, nchange, nsame)
        if fixed:
            key = (name, zf, xkey, bool(f_apply_igm), block)
            if key not in cache and nsame < self.ZFIX_MIN_REPEATS:
                return None
            mom = get(zf)
            if mom is None:
                return None
            return self._moment_eval(mom, cols, amps, Av)
        else:
            dz = self.ZTAB_DZ
            if native.enabled() or not dz or not getattr(self, 'ztab_active', False) or getattr(MB, 'fzmc', 0) != 1 or nchange < 3:
                return None
            i = int(np.floor(zf / dz))
            nodes = [round((i + j) * dz, 10) for j in (-1, 0, 1, 2)]
            ready = True
            for zn in nodes:
                key = (name, zn, xkey, bool(f_apply_igm), block)
                if key not in cache:
                    nv = visits.get(key, 0) + 1
                    visits[key] = nv
                    if nv < self.ZTAB_MIN_VISITS:
                        ready = False
            if not ready:
                return None
            moms = [get(zn) for zn in nodes]
            if any(m is None for m in moms):
                return None
            x = (zf - nodes[0]) / dz
            L = ((x-1)*(x-2)*(x-3)/-6., x*(x-2)*(x-3)/2., x*(x-1)*(x-3)/-2., x*(x-1)*(x-2)/6.)
            return sum(l * self._moment_eval(m, cols, amps, Av) for l, m in zip(L, moms))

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

    def _full_factor(self, lib, zmc, Av, xhi, f_apply_igm, f_apply_dust):
        '''IGM x dust x distance factor, and observed wavelengths at `zmc`, for the full library `lib`.

        The same for every template of a model (all ages share Av and zmc), so cached for the last few
        combinations: the posterior SED, which calls get_template_single for each age, computes it once per
        sample.
        '''
        zgal = float(self.MB.zgal)
        key = (id(lib), lib.shape, zgal, float(zmc), float(Av), xhi, bool(f_apply_igm), bool(f_apply_dust))
        cache = self.__dict__.setdefault('_full_factor_cache', {})
        hit = cache.get(key)
        if hit is not None and hit[0] is lib:
            return hit[1], hit[2]
        lam_r = lib[:,1] / (1. + zgal)
        fac = self._attenuate(lam_r, np.ones(len(lam_r)), zmc, Av, xhi, f_apply_igm, f_apply_dust) * self._distance_factor(zmc)
        xobs = lam_r * (1. + zmc)
        if len(cache) > 8:
            cache.clear()
        cache[key] = (lib, fac, xobs)
        return fac, xobs

    def _single(self, A00, Av, coln, zgal, lib, f_apply_dust, f_apply_igm, xhi):
        '''Shared part of get_template_single.'''
        nr = lib[:,0]
        xx = lib[:,1] # observed wavelength at MB.zgal
        yy = lib[:,coln]
        lib_full = self._full_lib(lib)
        f_lib_all = lib_full is None
        if f_lib_all:
            # Full-resolution spectrum: template x (IGM x dust x distance), the factor shared by all templates.
            # The template is read from the contiguous copy of the columns (a strided column of a library
            # with many templates is slow to read).
            fac, xobs = self._full_factor(lib, zgal, Av, xhi, f_apply_igm, f_apply_dust)
            return A00 * (_lib_columns(self, lib)[coln - 2] * fac), xobs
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
        cols = np.empty(MB.npeak, dtype=np.intp)
        amps = np.empty(MB.npeak, dtype=float)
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

            cols[aa] = coln - 2
            amps[aa] = A00

        self._last_amps = ('lib', cols, amps)
        nr = lib[:,0]
        xx = lib[:,1] # This is OBSERVED wavelength range at z=zgal
        libT = _lib_columns(self, lib)
        c0 = cols[0]
        if np.all(cols == np.arange(c0, c0 + len(cols))):
            yy = amps @ libT[c0:c0 + len(cols)]
        else:
            yy = amps @ libT[cols]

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
            yy = A00 * _lib_columns(self, lib)[coln - 2]
            self._last_amps = (None, np.array([coln - 2], dtype=np.intp), np.array([A00], dtype=float))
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
            yy = A00 * _lib_columns(self, lib)[coln - 2]
            self._last_amps = (None, np.array([coln - 2], dtype=np.intp), np.array([A00], dtype=float))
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

        name = 'lib_neb' if f_neb else ('lib_agn' if f_agn else 'lib')
        if lib_all:
            full = None
            component = None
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
            # Columns and amplitudes of this model, for the broadband moments (see _bb_moments).
            component = (name, self._last_amps[1], self._last_amps[2])

        nr, yy, xx = self._project(nr, xx, yy, zmc, Av, xhi=xhi, f_apply_igm=f_apply_igm,
                                   f_apply_dust=f_apply_dust, lib_all=lib_all, full=full, component=component)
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

