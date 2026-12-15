.. _parameters:

Parameters
==========

All settings are given in the configuration file (see :doc:`input`). A configuration file with the commonly
used keywords can be generated with:

.. code-block:: bash

   python example/get_configfile.py [name-of-config-file]

Keywords marked "Required" must be given; the others are optional.

Fitting
-------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``NMC``
     - int
     - Number of MCMC iterations (for nested sampling, the number of live points). Required.
   * - ``NWALK``
     - int
     - Number of walkers. Must be at least twice the number of free parameters (raised automatically otherwise). Required.
   * - ``NMCZ``
     - int
     - Number of iterations of the preliminary redshift fit (run if ``F_ZMC`` is 1). Required.
   * - ``NWALKZ``
     - int
     - Number of walkers of the preliminary redshift fit (run if ``F_ZMC`` is 1). Required.
   * - ``MC_SAMP``
     - str
     - Sampler: ``EMCEE`` (default; emcee with differential-evolution moves), ``ZEUS`` (or ``SLICE``, ``2``; zeus ensemble slice sampler), or ``NEST`` (or ``1``; dynesty nested sampling, needs ``pip install -e ".[nested]"``).
   * - ``DLOGZ``
     - float
     - Nested sampling (``MC_SAMP NEST``) stops when the estimated remaining log-evidence is below this. Default 0.1.
   * - ``NEST_SAMPLE``
     - str
     - Nested sampling: how new live points are drawn; any dynesty ``sample`` method (``rwalk``, ``unif``, ``slice``, ``rslice``, ``auto``). Default ``rwalk``.
   * - ``NEST_MAXCALL``
     - int
     - Nested sampling: limit on the number of likelihood calls (a warning is issued if it is reached). Default 5000 x ``NMC``.
   * - ``NEST_SEED``
     - int
     - Nested sampling: random seed, for reproducible runs. Default: none.
   * - ``FNELD``
     - int/str
     - Minimizer for the initial parameters: 0=Powell, 1=Nelder-Mead, 2=leastsq, or any `lmfit method <https://lmfit.github.io/lmfit-py/fitting.html#choosing-different-fitting-methods>`__ name. Required.
   * - ``NCPU``
     - int
     - Number of processes for sampling (default 0, i.e. one). Values >1 use a process pool (needs the ``fork`` start method); this helps when the likelihood is expensive, e.g. long spectra.
   * - ``F_ERR``
     - int
     - If 1, adds a free parameter ``logf`` that inflates the errors as :math:`\sigma^2 = \sigma_\mathrm{obs}^2 + f^2 f_\mathrm{model}^2`, with :math:`f=e^{logf}`. Default 0.
   * - ``USE_UPLIM``
     - int
     - If 1 (default), data points below ``SNLIM`` are included in the likelihood as upper limits.
   * - ``ZVIS``
     - int
     - If 1, gsf shows the preliminary redshift fit and asks whether to continue (interactive). Required.
   * - ``NORDER_SFH_PRIOR``
     - int
     - If given, adds a prior that favours smooth SFHs: a polynomial of this order is fitted to the log amplitudes vs. log age, and the residuals are penalized.
   * - ``DISP``
     - int
     - If 1, shows the progress of nested sampling. Default 0.
   * - ``NTEMP``
     - int
     - Not used in this version.

Data
----

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``ID``
     - str
     - Target ID. Can be overridden with ``--id``. Required.
   * - ``CAT_BB``
     - str
     - Broadband photometric catalog (see :doc:`input`).
   * - ``FILTER``
     - str
     - Comma-separated filter IDs, matching ``<ID>.fil`` in ``$GSF/config/filter/``. If not given, all ``F<ID>`` columns of ``CAT_BB`` are used.
   * - ``SKIPFILT``
     - str
     - Comma-separated filter IDs that are fitted only as upper limits at their measured flux (e.g. bands with strong line emission).
   * - ``SNLIM``
     - float
     - Data points with S/N below this are treated as upper limits. Default 1.
   * - ``MAGZP``
     - float
     - Magnitude zero point of the catalog fluxes. Default 25.0 (23.9 for microJy, 8.9 for Jy).
   * - ``DIR_EXTR``
     - str
     - Directory of the spectra.
   * - ``SPEC_FILE``
     - str
     - Comma-separated spectral files (up to three), relative to ``DIR_EXTR``.
   * - ``MAGZP_SPEC``
     - float
     - Magnitude zero point of fits spectra, if different from ``MAGZP``.
   * - ``MORP``
     - str
     - Line-spread model for spectra: ``moffat``, ``gauss``, ``jwst-prism``, or ``nirspec_<grating>`` (see :doc:`input`).
   * - ``MORP_FILE``
     - str
     - File with the source profile parameters, for ``moffat`` or ``gauss``.
   * - ``DIFF_CONV``
     - int
     - If 1, the JWST convolution accounts for the template resolution (slower). Default 0.
   * - ``VDISP``
     - float
     - Velocity dispersion (km/s) to which templates are convolved, if ``MORP`` is not ``moffat`` or ``gauss``.
   * - ``SIG_TEMP``
     - float
     - Intrinsic resolution of the templates, in km/s. Default 50.
   * - ``CZ0``, ``CZ1``, ``CZ2``
     - float
     - Initial normalization of the first, second, and third spectrum relative to the photometry. Default 1.
   * - ``LINE``
     - str
     - Comma-separated emission-line wavelengths (AA), marked in the preliminary redshift fit.
   * - ``CAT_BB_DUST``
     - str
     - Far-IR photometric catalog, in the same format as ``CAT_BB``.
   * - ``FIR_FILTER``
     - str
     - Comma-separated filter IDs of the far-IR catalog.
   * - ``CAT_BB_IND``
     - str
     - Alternative photometry file for one object (fits, with ``wavelength``, ``flux``, ``inverse_variance``), in ``DIR_EXTR``.
   * - ``UNIT_SPEC``
     - str
     - Flux unit of ``CAT_BB_IND``: ``nu`` (default) or ``lambda``.
   * - ``EAZY_PZ``
     - str
     - File with columns ``z`` and ``chi2`` (e.g. from EAZY), used as the redshift prior in the preliminary redshift fit.
   * - ``PA``
     - str
     - Not used in this version.

Output and configuration
------------------------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``DIR_TEMP``
     - str
     - Directory for the templates; created if it does not exist. Required.
   * - ``DIR_OUT``
     - str
     - Directory for the output files; created if it does not exist. Default ``./``.
   * - ``CONFIG``
     - str
     - Configuration directory with ``filter/`` and other data files. Default ``$GSF/config/``.
   * - ``DIR_FILT``
     - str
     - Ignored; filters are read from ``CONFIG``.

Redshift
--------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``ZMC``
     - float
     - Input redshift. Can be overridden with ``--z``, or taken from the ``redshift`` column of ``CAT_BB``. (``ZGAL`` from older versions is still accepted.)
   * - ``F_ZMC``
     - int
     - If 1, redshift is a free parameter. Default 0. See :doc:`redshift_fitting`.
   * - ``ZMCMIN``, ``ZMCMAX``
     - float
     - Range of redshift. Default: from the ``ez_l``/``ez_u`` columns of ``CAT_BB``, or ``ZMC`` +/- 1.

Stellar templates (non-parametric SFH)
--------------------------------------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``AGE``
     - str
     - Comma-separated age bins (lookback time, Gyr). Bins older than the Universe at ``ZMC`` are not used unless ``FORCE_AGE`` is 1.
   * - ``AGEFIX``
     - str
     - Comma-separated subset of ``AGE``; only these bins are fitted.
   * - ``FORCE_AGE``
     - int
     - If 1, also fits age bins older than the Universe. Default 0.
   * - ``TAU0``
     - str
     - Width of the star formation in each age bin, in Gyr. Negative (default -1): SSP; 99: CSP, with bins continuously connected; otherwise a fixed width. Comma-separated values make several template sets.
   * - ``NIMF``
     - int
     - IMF: 0=Salpeter (default), 1=Chabrier, 2=Kroupa, 3=van Dokkum, 4=Dave, 5=tabulated (``imf.dat`` in fsps).
   * - ``ZMIN``, ``ZMAX``, ``DELZ``
     - float
     - Metallicity grid, in log(Z/Zsun): ``ZMIN`` to ``ZMAX`` (exclusive) in steps of ``DELZ``.
   * - ``ZFIX``
     - float
     - Metallicity fixed to this value, in log(Z/Zsun).
   * - ``ZEVOL``
     - int
     - If 1, metallicity is free for each age bin; otherwise one metallicity for all. Required.
   * - ``AMIN``, ``AMAX``
     - float
     - Range of the (log) amplitude of each age bin. Default -10 to 10.
   * - ``AVMIN``, ``AVMAX``
     - float
     - Range of Av (mag). Default 0 to 4.
   * - ``AVFIX``
     - float
     - Av fixed to this value.
   * - ``AVPRIOR_SIGMA``
     - float
     - If given, a Gaussian prior centred at Av=0 is used instead of a flat one (see :doc:`prior`).
   * - ``DUST_MODEL``
     - int
     - Attenuation law: 0=Calzetti et al. (2000; default), 1=Milky Way, 2=LMC, 3=SMC (Gordon et al. 2003), 4=Kriek & Conroy (2013).
   * - ``BPASS``
     - int
     - If 1, uses BPASS templates instead of fsps (see :doc:`templates`). Default 0.
   * - ``BINARY``
     - int
     - With BPASS, 1 (default) for binary, 0 for single-star populations.
   * - ``DIR_BPASS``
     - str
     - Directory of the BPASS models.
   * - ``LIST_TEMP``
     - str
     - Table of user-provided templates (see :doc:`templates`).
   * - ``AVEVOL``
     - int
     - Not used in this version.

Functional-form SFH
-------------------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``SFH_FORM``
     - int
     - fsps SFH type: 1=tau model, 4=delayed tau model, 5=delayed tau with a transition, 6=log-normal. If given, replaces ``AGE``.
   * - ``NPEAK``
     - int
     - Number of SFH components combined.
   * - ``AGEMIN``, ``AGEMAX``, ``DELAGE``
     - float
     - Age grid of the templates, in log(Gyr). The maximum is limited to the age of the Universe.
   * - ``TAUMIN``, ``TAUMAX``, ``DELTAU``
     - float
     - Tau grid of the templates, in log(Gyr).
   * - ``AGEFIX``
     - float
     - Age fixed to this value, in log(Gyr).

Nebular emission
----------------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``ADD_NEBULAE``
     - int
     - If 1, adds a nebular emission component, with free amplitude ``Aneb`` and ionization parameter ``logU``. Default 0.
   * - ``logUMIN``, ``logUMAX``, ``DELlogU``
     - float
     - Grid of logU (``logUMAX`` exclusive). Default -2.5, -2.0, 0.5, i.e. only logU=-2.5. ``DELlogU`` must be >= 0.1.
   * - ``logUFIX``
     - float
     - logU fixed to this value.
   * - ``NEBULAE_TIED``
     - int
     - If 1, ``Aneb`` is tied to the amplitude of the youngest age bin (experimental).
   * - ``NEBULAE_PRIOR``
     - int
     - If 1, adds a prior that correlates ``Aneb`` with the light-weighted age (experimental).
   * - ``DIR_CLOUDY``, ``AGE_CLOUDY``, ``LOGHDEN_CLOUDY``, ``LOGZ_CLOUDY``
     - str/float
     - Cloudy nebular models, for BPASS or ``LIST_TEMP`` templates.

AGN
---

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``ADD_AGN``
     - int
     - If 1, adds an AGN component with free amplitude ``Aagn`` and parameter ``AGNTAU``. Default 0.
   * - ``AGNTAUMIN``, ``AGNTAUMAX``, ``DELAGNTAU``
     - float
     - Grid of ``AGNTAU``. Default 5, 15, 1. With the default (power-law) AGN model, ``AGNTAU`` is the slope of :math:`f_\nu \propto \lambda^{AGNTAU}`, so set these to slopes (e.g. -3 to 3).
   * - ``AGNTAUFIX``
     - float
     - ``AGNTAU`` fixed to this value.
   * - ``AAGNMIN``, ``AAGNMAX``
     - float
     - Range of the (log) amplitude ``Aagn``. Default -10 to 10.

Far-IR dust emission
--------------------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``TDUSTMIN``, ``TDUSTMAX``, ``DELTDUST``
     - float
     - Grid of dust temperature (K) of the modified blackbody. Giving these turns on the far-IR fit.
   * - ``TDUSTFIX``
     - float
     - Dust temperature fixed to this value (K).
   * - ``DIR_DUST``, ``DUST_NUMAX``, ``DUST_NMODEL``
     - str/int
     - For Draine & Li (2007) templates, which are not used in this version.

IGM
---

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``XHIFIX``
     - float
     - Neutral fraction of the IGM, in log. Used only by the Dijkstra (2014) model, which is not the default (see :doc:`templates`).
   * - ``F_XHI``
     - int
     - If 1, the neutral fraction is a free parameter (Dijkstra model only).

Not supported
-------------

.. list-table::
   :widths: 12 5 30
   :header-rows: 1

   * - Keyword
     - Type
     - Description
   * - ``F_MDYN``
     - int
     - Dynamical-mass prior; not supported in this version (ignored with a warning).
