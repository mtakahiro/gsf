.. _output:

Output files
============

gsf writes the following files to ``DIR_OUT`` (``<ID>`` is the object ID).

.. list-table::
   :widths: 12 30
   :header-rows: 1

   * - File
     - Content
   * - ``gsf_params_<ID>.fits``, ``.asdf``
     - 16th/50th/84th percentiles of the fitting parameters (amplitudes, metallicity, Av, redshift, nebular, AGN,
       and dust parameters) and the stellar mass. The header (``meta`` in the asdf file) also includes the
       goodness of fit and the calculation time; see `Goodness of fit`_.
   * - ``gsf_chain_<ID>.cpkl``
     - The MCMC chain (a pickled dictionary; ``chain`` is a pandas DataFrame with one column per free parameter),
       already burnt in and thinned.
   * - ``gsf_<ID>.asdf``
     - Results of step 3, in three parts: ``primary_params`` (e.g. stellar mass, UV magnitude, UV slope, SFRs,
       Av, as 16/50/84th percentiles), ``sfh`` (star formation and metallicity histories, and mass-weighted ages
       and metallicities), and ``sed`` (observed data, model spectra and model fluxes, line fluxes, and fit statistics).
   * - ``gsf_spec_<ID>.png``
     - SED with the posterior model.
   * - ``gsf_sfh_<ID>.png``
     - Star formation and metallicity histories.
   * - ``gsf_corner_<ID>.png``, ``gsf_chain_<ID>.png``
     - Corner plot and traces of the chain.
   * - ``zprob_<ID>.txt``
     - Redshift probability from the preliminary redshift fit.

Goodness of fit
---------------

The header of ``gsf_params_<ID>.fits`` (and ``meta`` of ``gsf_params_<ID>.asdf``) gives the goodness of fit of
the posterior-median model, with the data and the likelihood used in the fit (see :doc:`fitting`):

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
    print(af['primary_params']['MSTEL_50'])   # median log stellar mass
    sfh = af['sfh']['SFH']                    # star formation history
    model = af['sed']['MODEL']                # model spectra (e.g. 'wave', 'fnu_50')

Notes on derived quantities:

- The absolute UV magnitude, Muv, is calculated for each posterior sample over 1250-1650 AA (rest frame).
- The UV slope, beta, is calculated for each sample by fitting a power law over 1350-3000 AA (rest frame).
- SFRs are averaged over the last 1, 10, 100, and 300 Myr of the posterior SFH.

:func:`gsf.function.get_property_table` collects the main properties of many objects into one table, and
:func:`gsf.function.get_sed_plot` plots an SED from ``gsf_<ID>.asdf``.
