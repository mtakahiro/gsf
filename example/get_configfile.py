import sys

TEMPLATE = '''#
# Input file for gsf ver.{ver}
# See docs/parameters.rst in the gsf repository for the full list of keywords.
#

#
# Params for MCMC
#
MC_SAMP     EMCEE # EMCEE (default), ZEUS, or NEST.
NMC         1000 # No. of iterations.
NWALK       50 # No. of walkers; at least twice the number of free parameters.
NMCZ        30 # No. of iterations in the preliminary redshift fit.
NWALKZ      20 # No. of walkers in the preliminary redshift fit.
FNELD       1 # Initial minimizer; 0=powell, 1=nelder, 2=leastsq.
NCPU        0 # No. of processes for sampling; >1 helps for expensive likelihoods (e.g. long spectra).
F_ERR       0 # 1 adds an error-inflation parameter, logf.
ZVIS        0 # 1 for visual inspection of the redshift fit.

#
# Params for data
#
DIR_TEMP    ./templates/ # Directory of the template library.
DIR_OUT     ./output/ # Directory for the output files.
CAT_BB      catalog.cat # Broadband photometric catalog.
FILTER      205,206,207 # Filter IDs; response curves <ID>.fil installed with gsf, or in DIR_FILT.
#SKIPFILT   18 # Filters excluded from the fit.
SNLIM       1. # Data points below this S/N are treated as upper limits.
#MAGZP      25.0 # Magnitude zero point of the catalog.
#DIR_EXTR   ./ # Directory of the spectra.
#SPEC_FILE  spec.txt # Spectral file(s), comma-separated.
#MORP       moffat # moffat, gauss, or jwst-prism (for spectra).
#MORP_FILE  morp.txt
#VDISP      200 # Velocity dispersion in km/s, used if MORP is not moffat or gauss.

#
# Params for SED
#
TAU0        -1 # Width of each age bin, in Gyr; 99 for CSP, -1 for SSP.
AGE         0.01,0.03,0.1,0.3,1.0,3.0 # Age bins (lookback time), in Gyr.
#AGEFIX     1.0 # Subset of AGE used in the fit.
ZMIN        -0.8 # Min metallicity, in logZ/Zsun.
ZMAX        0.4 # Max metallicity, in logZ/Zsun.
DELZ        0.2 # Metallicity step.
#ZFIX       0.0 # Metallicity fixed to this value.
ZEVOL       0 # 1: metallicity is free for each age bin.
AVMIN       0. # Min Av, in mag.
AVMAX       4. # Max Av, in mag.
#AVFIX      1.0 # Av fixed to this value.
DUST_MODEL  0 # 0=Calzetti, 1=MW, 2=LMC, 3=SMC, 4=Kriek&Conroy.
IGM_MODEL   INOUE # INOUE (Inoue+14) or DIJKSTRA (Dijkstra 2014; uses XHIFIX or F_XHI).
#XHIFIX     -1.0 # log neutral fraction, DIJKSTRA only.
NIMF        1 # 0=Salpeter, 1=Chabrier, 2=Kroupa, 3=van Dokkum, 4=Dave, 5=tabulated.
ADD_NEBULAE 0 # 1 adds nebular emission (fsps).
#logUMIN    -2.5
#logUMAX    -2.0
#DELlogU    0.5
BPASS       0 # 1 uses BPASS instead of fsps.

#
# Params for target
#
ID          {id}
ZMC         {z} # Input redshift.
F_ZMC       0 # 1: redshift is a free parameter.
#ZMCMIN     1.0
#ZMCMAX     3.0
CZ0         1.0 # Initial normalization for the first spectrum.
CZ1         1.0 # Initial normalization for the second spectrum.

#
# Far-IR dust (optional)
#
#FIR_FILTER  1001,1002,1003,1004,1005
#CAT_BB_DUST fir_flux.cat
#TDUSTMIN    20
#TDUSTMAX    50
#DELTDUST    5
'''


def get_configfile(name=None, id='', z=''):
    '''
    Purpose
    -------
    Generate a configuration file with the commonly used keywords.
    '''
    import gsf
    ver = gsf.__version__

    if name == None:
        name = 'default.input'

    with open(name, 'w') as fw:
        fw.write(TEMPLATE.format(ver=ver, id=id, z=z))
    return name


if __name__ == "__main__":
    try:
        name = sys.argv[1]
    except IndexError:
        name = None
    print('Wrote %s' % get_configfile(name=name))
