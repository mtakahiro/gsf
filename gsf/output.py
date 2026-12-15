'''
The output file of gsf, ``gsf_<ID>.asdf``, and readers for it.

All results of one object are in this file, in sections:

- ``params``: fit parameters (16th, 50th, 84th percentiles) and fit statistics (``meta`` and ``main``);
  formerly ``gsf_params_<ID>.fits`` and ``gsf_params_<ID>.asdf``.
- ``chain``: posterior samples (one array per parameter) and sampler settings; formerly
  ``gsf_chain_<ID>.cpkl``.
- ``zprob``: redshift probability of the preliminary redshift fit (with spectra); formerly ``zprob_<ID>.txt``.
- ``sed``, ``sfh``, ``primary_params``: posterior SED and star formation history, written at the plotting step.

Readers fall back to the separate files of earlier versions, so old results can still be read and plotted.
'''
import os
import logging

import numpy as np

_logger = logging.getLogger('gsf.output')

# Sections derived from the chain; dropped when a new chain is written (they would be stale).
DERIVED_SECTIONS = ('sed', 'sfh', 'primary_params')


def output_file(dir_out, ID):
    '''Path of the output file of object `ID`.'''
    return os.path.join(dir_out, 'gsf_%s.asdf'%ID)


def _plain_tree(tree):
    '''Top-level sections of an asdf tree, without asdf's own metadata.'''
    return {k: v for k, v in tree.items() if not str(k).startswith('asdf_') and k != 'history'}


def read_output(dir_out, ID):
    '''All sections of the output file of `ID`, loaded into memory ({} if there is no file).'''
    import asdf
    path = output_file(dir_out, ID)
    if not os.path.exists(path):
        return {}
    with asdf.open(path, lazy_load=False, memmap=False) as af:
        return _plain_tree(af.tree)


def _materialize(obj):
    '''A copy of an asdf (sub)tree with every array loaded into memory, usable after the file is closed.'''
    if isinstance(obj, dict):
        return {k: _materialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_materialize(v) for v in obj)
    if hasattr(obj, 'unit') and hasattr(obj, 'value'): # astropy Quantity
        return obj.copy()
    if hasattr(obj, '__array__') and not np.isscalar(obj):
        return np.array(obj)
    return obj


def read_section(dir_out, ID, name):
    '''One section of the output file of `ID` (None if absent); only that section is read from disk.'''
    import asdf
    path = output_file(dir_out, ID)
    if not os.path.exists(path):
        return None
    with asdf.open(path, lazy_load=True, memmap=False) as af:
        if name not in af.tree:
            return None
        return _materialize(af.tree[name])


def update_output(dir_out, ID, sections, drop=()):
    '''Write `sections` (dict of name: content) into the output file of `ID`, keeping the other sections.

    drop : sequence of str
        Sections to remove (e.g. results derived from an earlier chain).
    '''
    import asdf
    tree = read_output(dir_out, ID)
    for name in drop:
        tree.pop(name, None)
    tree.update(sections)
    path = output_file(dir_out, ID)
    tmp = path + '.tmp'
    asdf.AsdfFile(tree).write_to(tmp, all_array_compression='zlib')
    os.replace(tmp, path) # never leave a half-written file
    _logger.debug('Updated %s: %s'%(path, ', '.join(sections)))


class _Header(dict):
    '''Case-insensitive mapping, like a FITS header.'''
    def __init__(self, d=None):
        super().__init__()
        for k, v in (d or {}).items():
            self[k] = v

    def __setitem__(self, k, v):
        super().__setitem__(str(k).upper(), v)

    def __getitem__(self, k):
        return super().__getitem__(str(k).upper())

    def __contains__(self, k):
        return super().__contains__(str(k).upper())

    def get(self, k, default=None):
        return super().get(str(k).upper(), default)


class _HDU:
    def __init__(self, header=None, data=None):
        self.header = header if header is not None else _Header()
        self.data = data


class ParamsResult(list):
    '''Fit parameters with the layout of the former ``gsf_params_<ID>.fits``:
    ``res[0].header[key]`` (fit statistics, case-insensitive) and ``res[1].data[column]`` (an array of the
    16th, 50th, 84th percentiles).'''
    def __init__(self, meta, main):
        super().__init__([_HDU(header=_Header(meta)), _HDU(data={k: np.asarray(v) for k, v in main.items()})])

    @property
    def meta(self):
        return self[0].header

    @property
    def main(self):
        return self[1].data


def _meta_value(v):
    '''Plain value of a header entry (astropy quantity or (value, comment) tuple).'''
    if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[1], str):
        v = v[0]
    return getattr(v, 'value', v)


def read_params(dir_out, ID):
    '''Fit parameters of `ID` (see `ParamsResult`), from the output file or the former gsf_params files.'''
    sec = read_section(dir_out, ID, 'params')
    if sec is not None:
        return ParamsResult({k: _meta_value(v) for k, v in sec['meta'].items()}, sec['main'])
    fits_file = os.path.join(dir_out, 'gsf_params_%s.fits'%ID)
    if os.path.exists(fits_file):
        from astropy.io import fits
        with fits.open(fits_file, memmap=False) as hdul:
            meta = {k: hdul[0].header[k] for k in hdul[0].header if k not in ('', 'COMMENT', 'HISTORY')}
            data = hdul[1].data
            main = {name: np.array(data[name]) for name in data.columns.names}
        return ParamsResult(meta, main)
    asdf_file = os.path.join(dir_out, 'gsf_params_%s.asdf'%ID)
    if os.path.exists(asdf_file):
        import asdf
        with asdf.open(asdf_file, lazy_load=False, memmap=False) as af:
            return ParamsResult({k: _meta_value(v) for k, v in af.tree['meta'].items()}, dict(af.tree['main']))
    raise FileNotFoundError('No fit parameters for %s in %s (gsf_%s.asdf).'%(ID, dir_out, ID))


def chain_section(flatchain, **settings):
    '''The ``chain`` section: one array per parameter (in sampling order) and the sampler settings.'''
    names = [str(c) for c in flatchain.columns] if hasattr(flatchain, 'columns') else list(flatchain.keys())
    sec = {'names': names, 'samples': {n: np.asarray(flatchain[n], dtype=float) for n in names}}
    sec.update(settings)
    return sec


def read_chain(dir_out, ID):
    '''Posterior samples of `ID`, as a dict with 'chain' (a pandas DataFrame, one column per parameter) and
    the sampler settings ('burnin', 'nwalkers', 'niter', 'ndim', ...), from the output file or the former
    gsf_chain files.'''
    import pandas as pd
    sec = read_section(dir_out, ID, 'chain')
    if sec is not None:
        out = {k: v for k, v in sec.items() if k not in ('names', 'samples')}
        out['chain'] = pd.DataFrame({n: np.asarray(sec['samples'][n]) for n in sec['names']}, columns=list(sec['names']))
        return out
    cpkl = os.path.join(dir_out, 'gsf_chain_%s.cpkl'%ID)
    if os.path.exists(cpkl):
        from .function import loadcpkl
        return loadcpkl(cpkl)
    asdf_file = os.path.join(dir_out, 'gsf_chain_%s.asdf'%ID)
    if os.path.exists(asdf_file):
        import asdf
        with asdf.open(asdf_file, lazy_load=False, memmap=False) as af:
            out = _plain_tree(af.tree)
        out['chain'] = pd.DataFrame(out['chain'])
        return out
    raise FileNotFoundError('No posterior samples for %s in %s (gsf_%s.asdf).'%(ID, dir_out, ID))


def read_zprob(dir_out, ID):
    '''Redshift probability of the preliminary redshift fit: dict with 'z', 'chi2', 'pz', or None.'''
    sec = read_section(dir_out, ID, 'zprob')
    if sec is not None:
        return {k: np.asarray(v) for k, v in sec.items()}
    txt = os.path.join(dir_out, 'zprob_%s.txt'%ID)
    if os.path.exists(txt):
        from astropy.io import ascii
        fd = ascii.read(txt)
        return {'z': np.asarray(fd['z']), 'chi2': np.asarray(fd['chi2']) if 'chi2' in fd.colnames else None,
                'pz': np.asarray(fd['p(z)'])}
    return None
