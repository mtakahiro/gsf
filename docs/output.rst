.. _output:

Output files
============

gsf writes one data file and four figures per object to ``DIR_OUT`` (``<ID>`` is the object ID).

.. list-table::
   :widths: 12 30
   :header-rows: 1

   * - File
     - Content
   * - ``gsf_<ID>.asdf``
     - All results, in sections (below).
   * - ``gsf_spec_<ID>.png``
     - SED with the posterior model and the residuals.
   * - ``gsf_sfh_<ID>.png``
     - Star formation history (and metallicity history, when it varies).
   * - ``gsf_corner_<ID>.png``, ``gsf_chain_<ID>.png``
     - Corner plot and walker traces.

Sections of ``gsf_<ID>.asdf``:

.. list-table::
   :widths: 12 30
   :header-rows: 1

   * - Section
     - Content
   * - ``params``
     - Fitting step. ``main``: 16th/50th/84th percentiles of the fitting parameters (amplitudes, metallicity, Av,
       redshift, nebular, AGN and dust parameters) and the stellar mass; ``meta``: the goodness of fit and the
       calculation time (see `Goodness of fit`_), with descriptions in ``comments``.
   * - ``chain``
     - Fitting step. Posterior samples, already burnt in and thinned: ``samples`` (one array per free parameter,
       in the order of ``names``) and the sampler settings (``burnin``, ``nwalkers``, ``niter``, ``ndim``; for
       nested sampling also ``logz``, ``logzerr``, ``nlive``, ``ncall``).
   * - ``zprob``
     - Fitting step, with spectra. Redshift probability of the preliminary redshift fit (``z``, ``chi2``, ``pz``).
   * - ``primary_params``
     - Plotting step. E.g. stellar mass, UV magnitude, UV slope, SFRs and Av, as 16/50/84th percentiles.
   * - ``sfh``
     - Plotting step. Star formation and metallicity histories, and mass-weighted ages and metallicities.
   * - ``sed``
     - Plotting step. Observed data, model spectra and model fluxes, line fluxes, and fit statistics.

A new fit replaces ``params``, ``chain`` and ``zprob``, and removes ``primary_params``, ``sfh`` and ``sed``
(made from the earlier chain) until the plotting step writes them again.

(Before v2.2, these were separate files: ``gsf_params_<ID>.fits`` and ``.asdf``, ``gsf_chain_<ID>.cpkl`` and
``zprob_<ID>.txt``. gsf still reads them, e.g. to make figures from an earlier fit with step 3.)

Goodness of fit
---------------

``params/meta`` gives the goodness of fit of the posterior-median model, with the data and the likelihood used in
the fit (see :doc:`fitting`):

.. list-table::
   :widths: 12 30
   :header-rows: 1

   * - Key
     - Content
   * - ``CHI2``
     - Sum of the squared residuals of the detections.
   * - ``CHI2_ND``
     - -2 x the upper-limit term of Sawicki (2012) for the non-detections (``USE_UPLIM 1``).
   * - ``NDET``, ``NND``
     - Numbers of detections and non-detections in the likelihood.
   * - ``DOF``
     - ``NDET`` + ``NND`` - ``NDIM`` (the number of free parameters).
   * - ``CHI2NU``
     - (``CHI2`` + ``CHI2_ND``) / ``DOF``.
   * - ``LNLIKE``
     - Log-likelihood of the posterior-median model.
   * - ``BIC``
     - -2 ``LNLIKE`` + ``NDIM`` ln(``NDET`` + ``NND``).
   * - ``CHI2_INI``, ``CHI2NU_INI``
     - Chi-square and reduced chi-square of the initial least-squares fit.

(Before v2.1.1, ``CHI2`` and ``CHI2NU`` were those of the initial fit, and ``BIC`` was not computed.) The SED plot
and ``gsf_<ID>.asdf`` give a chi-square computed in the plotting step, for the model of the median SED.

Reading the results in Python:

.. code-block:: python

    import asdf
    af = asdf.open('output/gsf_43114.asdf')
    print(af['params']['main']['zmc'])        # redshift: 16th, 50th, 84th percentiles
    print(af['params']['meta']['chi2nu'])     # reduced chi-square of the posterior-median model
    samples = af['chain']['samples']          # posterior samples, e.g. samples['AV0']
    print(af['primary_params']['MSTEL_50'])   # median stellar mass
    sfh = af['sfh']['SFH']                    # star formation history
    model = af['sed']['MODEL']                # model spectra (e.g. 'wave', 'fnu_50')

or with the readers of gsf, which also read the files of earlier versions:

.. code-block:: python

    from gsf.output import read_params, read_chain
    params = read_params('output', '43114')   # params[1].data['zmc'], params[0].header['CHI2NU']
    chain = read_chain('output', '43114')     # chain['chain'] is a pandas DataFrame

Notes on derived quantities:

- The absolute UV magnitude, Muv, is calculated for each posterior sample over 1250-1650 AA (rest frame).
- The UV slope, beta, is calculated for each sample by fitting a power law over 1350-3000 AA (rest frame).
- SFRs are averaged over the last 1, 10, 100, and 300 Myr of the posterior SFH.

:func:`gsf.function.get_property_table` collects the main properties of many objects into one table, and
:func:`gsf.function.get_sed_plot` plots an SED from ``gsf_<ID>.asdf``.
