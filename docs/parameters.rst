.. _parameters:

Parameters
==========

All settings are given in the configuration file (see :doc:`input`). A configuration file with the commonly
used keywords can be generated with:

.. code-block:: bash

   python example/get_configfile.py [name-of-config-file]

Each line of the file has a keyword and its value, separated by spaces; ``#`` starts a comment. Keywords marked
"Required" must be given; the others are optional. Keywords that gsf does not know are reported (with the list of
known keywords) when the file is read. All keywords are listed alphabetically in `Keyword index`_ at the end
of this page.

Some settings are given on the command line (``--id``, ``--z``, ``--delwave``) or as arguments of
:func:`gsf.gsf.run_gsf_all`; see :doc:`example`.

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
     - Nested sampling: how new live points are drawn; any dynesty ``sample`` method (``rwalk``, ``unif``, ``slice``, ``rslice``, ``auto``). Default ``rslice``.
   * - ``NEST_STEPS``
     - int
     - Nested sampling: steps for each new live point (``walks`` of dynesty for ``rwalk``, ``slices`` for ``slice`` and ``rslice``). Default: 30 for ``rslice`` and 200 for ``rwalk`` (more above 10 free parameters). With fewer, repeated runs can give different results.
   * - ``NEST_MAXCALL``
     - int
     - Nested sampling: limit on the number of likelihood calls (a warning is issued if it is reached). Default 20000 x ``NMC``.
   * - ``NEST_SEED``
     - int
     - Nested sampling: random seed, for reproducible runs. Default: none.
   * - ``FNELD``
     - int/str
     - Minimizer for the initial parameters: 0=Powell, 1=Nelder-Mead, 2=leastsq, or any `lmfit method <https://lmfit.github.io/lmfit-py/fitting.html#choosing-different-fitting-methods>`__ name. Required. Local minimizers (Powell, Nelder-Mead, leastsq) start once from each metallicity of the grid; global ones (``differential_evolution``, ``basinhopping``, ``ampgo``, ``shgo``, ``dual_annealing``, ``brute``) run once, with metallicity free (see ``INIT_ZLOOP``).
   * - ``INIT_NSTART``
     - int
     - ``EMCEE`` and ``ZEUS``: number of fits from random starting points, among which the walkers are shared (see :doc:`fitting`). 1: all walkers around the initial fit, as in earlier versions. Default 32.
   * - ``INIT_ZLOOP``
     - int
     - 1: run a global minimizer (``FNELD``) once for each metallicity of the grid, as for local minimizers, and keep the best fit. Default 0 (one run, metallicity free).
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
     - Comma-separated filter IDs, matching the response curves ``<ID>.fil`` (see :ref:`Filter`). If not given, all ``F<ID>`` columns of ``CAT_BB`` are used.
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
   * - ``DIR_FILT``
     - str
     - Folder with your own filter response curves (``<ID>.fil``). Looked up first; any filter not in it is taken from the curves installed with gsf. See :ref:`Filter`.
   * - ``CONFIG``
     - str
     - Rarely needed: a full replacement for gsf's data folder (``filter/``, IGM coefficients, ...). Default: the files installed with gsf (or ``$GSF/config/`` if the environment variable ``GSF`` is set, as in earlier versions). For extra filters, use ``DIR_FILT``.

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
   * - ``TAU_SSP``
     - float
     - Width (Gyr) of the age bin in the SFH plot when ``AGE`` has a single value. Default 0.001.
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
   * - ``IGM_MODEL``
     - str
     - ``INOUE`` (default): Lyman-series and Lyman-continuum absorption of Inoue et al. (2014).
       ``DIJKSTRA``: damping wing of a partially neutral IGM (Dijkstra 2014). See :doc:`templates`.
   * - ``XHIFIX``
     - float
     - Neutral fraction of the IGM, :math:`\log x_\mathrm{HI}`. ``IGM_MODEL DIJKSTRA`` only; ignored, with a
       warning, with the Inoue model, which has no neutral fraction. If neither this nor ``F_XHI`` is given,
       the Dijkstra model uses a neutral fraction that rises linearly from 0 at z=5 to 1 at z=8.
   * - ``F_XHI``
     - int
     - If 1, :math:`\log x_\mathrm{HI}` is a free parameter, with a flat prior in [-6, 0]. ``IGM_MODEL DIJKSTRA`` only.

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

Keyword index
-------------

.. list-table::
   :widths: 12 20
   :header-rows: 1

   * - Keyword
     - Section
   * - ``AAGNMAX``
     - `AGN`_
   * - ``AAGNMIN``
     - `AGN`_
   * - ``ADD_AGN``
     - `AGN`_
   * - ``ADD_NEBULAE``
     - `Nebular emission`_
   * - ``AGE``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AGEFIX``
     - `Functional-form SFH`_
   * - ``AGEFIX``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AGEMAX``
     - `Functional-form SFH`_
   * - ``AGEMIN``
     - `Functional-form SFH`_
   * - ``AGE_CLOUDY``
     - `Nebular emission`_
   * - ``AGNTAUFIX``
     - `AGN`_
   * - ``AGNTAUMAX``
     - `AGN`_
   * - ``AGNTAUMIN``
     - `AGN`_
   * - ``AMAX``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AMIN``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AVEVOL``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AVFIX``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AVMAX``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AVMIN``
     - `Stellar templates (non-parametric SFH)`_
   * - ``AVPRIOR_SIGMA``
     - `Stellar templates (non-parametric SFH)`_
   * - ``BINARY``
     - `Stellar templates (non-parametric SFH)`_
   * - ``BPASS``
     - `Stellar templates (non-parametric SFH)`_
   * - ``CAT_BB``
     - `Data`_
   * - ``CAT_BB_DUST``
     - `Data`_
   * - ``CAT_BB_IND``
     - `Data`_
   * - ``CONFIG``
     - `Output and configuration`_
   * - ``CZ0``
     - `Data`_
   * - ``CZ1``
     - `Data`_
   * - ``CZ2``
     - `Data`_
   * - ``DELAGE``
     - `Functional-form SFH`_
   * - ``DELAGNTAU``
     - `AGN`_
   * - ``DELlogU``
     - `Nebular emission`_
   * - ``DELTAU``
     - `Functional-form SFH`_
   * - ``DELTDUST``
     - `Far-IR dust emission`_
   * - ``DELZ``
     - `Stellar templates (non-parametric SFH)`_
   * - ``DIFF_CONV``
     - `Data`_
   * - ``DIR_BPASS``
     - `Stellar templates (non-parametric SFH)`_
   * - ``DIR_CLOUDY``
     - `Nebular emission`_
   * - ``DIR_DUST``
     - `Far-IR dust emission`_
   * - ``DIR_EXTR``
     - `Data`_
   * - ``DIR_FILT``
     - `Output and configuration`_
   * - ``DIR_OUT``
     - `Output and configuration`_
   * - ``DIR_TEMP``
     - `Output and configuration`_
   * - ``DISP``
     - `Fitting`_
   * - ``DLOGZ``
     - `Fitting`_
   * - ``DUST_MODEL``
     - `Stellar templates (non-parametric SFH)`_
   * - ``DUST_NMODEL``
     - `Far-IR dust emission`_
   * - ``DUST_NUMAX``
     - `Far-IR dust emission`_
   * - ``EAZY_PZ``
     - `Data`_
   * - ``FILTER``
     - `Data`_
   * - ``FIR_FILTER``
     - `Data`_
   * - ``FNELD``
     - `Fitting`_
   * - ``FORCE_AGE``
     - `Stellar templates (non-parametric SFH)`_
   * - ``F_ERR``
     - `Fitting`_
   * - ``F_MDYN``
     - `Not supported`_
   * - ``F_XHI``
     - `IGM`_
   * - ``F_ZMC``
     - `Redshift`_
   * - ``ID``
     - `Data`_
   * - ``IGM_MODEL``
     - `IGM`_
   * - ``INIT_NSTART``
     - `Fitting`_
   * - ``INIT_ZLOOP``
     - `Fitting`_
   * - ``LINE``
     - `Data`_
   * - ``LIST_TEMP``
     - `Stellar templates (non-parametric SFH)`_
   * - ``LOGHDEN_CLOUDY``
     - `Nebular emission`_
   * - ``logUFIX``
     - `Nebular emission`_
   * - ``logUMAX``
     - `Nebular emission`_
   * - ``logUMIN``
     - `Nebular emission`_
   * - ``LOGZ_CLOUDY``
     - `Nebular emission`_
   * - ``MAGZP``
     - `Data`_
   * - ``MAGZP_SPEC``
     - `Data`_
   * - ``MC_SAMP``
     - `Fitting`_
   * - ``MORP``
     - `Data`_
   * - ``MORP_FILE``
     - `Data`_
   * - ``NCPU``
     - `Fitting`_
   * - ``NEBULAE_PRIOR``
     - `Nebular emission`_
   * - ``NEBULAE_TIED``
     - `Nebular emission`_
   * - ``NEST_MAXCALL``
     - `Fitting`_
   * - ``NEST_SAMPLE``
     - `Fitting`_
   * - ``NEST_SEED``
     - `Fitting`_
   * - ``NEST_STEPS``
     - `Fitting`_
   * - ``NIMF``
     - `Stellar templates (non-parametric SFH)`_
   * - ``NMC``
     - `Fitting`_
   * - ``NMCZ``
     - `Fitting`_
   * - ``NORDER_SFH_PRIOR``
     - `Fitting`_
   * - ``NPEAK``
     - `Functional-form SFH`_
   * - ``NTEMP``
     - `Fitting`_
   * - ``NWALK``
     - `Fitting`_
   * - ``NWALKZ``
     - `Fitting`_
   * - ``PA``
     - `Data`_
   * - ``SFH_FORM``
     - `Functional-form SFH`_
   * - ``SIG_TEMP``
     - `Data`_
   * - ``SKIPFILT``
     - `Data`_
   * - ``SNLIM``
     - `Data`_
   * - ``SPEC_FILE``
     - `Data`_
   * - ``TAU0``
     - `Stellar templates (non-parametric SFH)`_
   * - ``TAUMAX``
     - `Functional-form SFH`_
   * - ``TAUMIN``
     - `Functional-form SFH`_
   * - ``TAU_SSP``
     - `Stellar templates (non-parametric SFH)`_
   * - ``TDUSTFIX``
     - `Far-IR dust emission`_
   * - ``TDUSTMAX``
     - `Far-IR dust emission`_
   * - ``TDUSTMIN``
     - `Far-IR dust emission`_
   * - ``UNIT_SPEC``
     - `Data`_
   * - ``USE_UPLIM``
     - `Fitting`_
   * - ``VDISP``
     - `Data`_
   * - ``XHIFIX``
     - `IGM`_
   * - ``ZEVOL``
     - `Stellar templates (non-parametric SFH)`_
   * - ``ZFIX``
     - `Stellar templates (non-parametric SFH)`_
   * - ``ZMAX``
     - `Stellar templates (non-parametric SFH)`_
   * - ``ZMC``
     - `Redshift`_
   * - ``ZMCMAX``
     - `Redshift`_
   * - ``ZMCMIN``
     - `Redshift`_
   * - ``ZMIN``
     - `Stellar templates (non-parametric SFH)`_
   * - ``ZVIS``
     - `Fitting`_
