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
       and dust parameters) and the stellar mass. The fits header also includes the chi-square and the
       calculation time.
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
