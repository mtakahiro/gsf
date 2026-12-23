.. _tips:

Tips and troubleshooting
========================

Speed
-----
- **Run step 0 once.** z=0 templates can be shared among objects with the same template parameters;
  run the others from step 1 (``python run_gsf.py <config> 1 --id <ID>``).
- **Coarser templates.** ``--delwave`` (Angstrom) resamples the templates; larger values are faster, in particular
  with redshift as a free parameter.
- **Fewer parameters.** Fixing metallicity (``ZFIX``), dust (``AVFIX``), or redshift (``F_ZMC 0``) reduces the
  number of parameters and the chain length needed. The initial fit runs one minimization per metallicity in the
  grid, so ``ZFIX`` also shortens it (with BPASS, whose metallicity grid is coarse, ``ZFIX`` is recommended).
- **Fixed vs. free redshift.** At a fixed redshift, the broadband model comes from small precomputed matrices
  (exact), and a likelihood call costs well under a millisecond. When the redshift is sampled, the broadband
  fluxes are interpolated between redshift nodes 0.001 apart (relative accuracy ~1e-5), built where the walkers
  go; the first steps of a chain are slower while the nodes are made.
- **Parallel sampling.** ``NCPU`` > 1 evaluates the likelihood on several processes. The overhead is a few
  milliseconds per step, so this pays off when one likelihood call is expensive (e.g. long spectra or many
  templates). For photometry-only fits, one process is usually faster.
- **Chain length.** Check ``gsf_chain_<ID>.png``: the traces should look stationary over the second half
  of the chain, which is the part that is kept. Increase ``NMC`` otherwise.
- **Several solutions.** Young and old star-formation histories can fit the same photometry about equally well.
  If gsf warns that the walkers disagree, use ``MC_SAMP NEST``, in particular for final masses, ages, and
  star-formation rates. To check one object with several samplers, use ``gsf-compare`` (see :doc:`compare`).
  ``tools/check_fits.py`` in the repository repeats a fit from several starting points
  (``python tools/check_fits.py <config> --jobs 4``), and can compare two versions of gsf.


Common problems
---------------
- **"NWALK must be at least twice the number of free parameters"**: emcee needs at least 2 x (number of
  free parameters) walkers. gsf raises ``NWALK`` automatically, but setting it explicitly keeps runs reproducible.
- **"There is inconsistency in z0 library and input file"**: template parameters changed since the templates were
  generated. Re-run from step 0, or use a different ``DIR_TEMP``.
- **Keywords "not recognized"**: the keyword is misspelled or not used by this version; see :doc:`parameters`.
- **ImportError about FSPS / SPS_HOME**: set ``SPS_HOME`` to the FSPS directory (see :doc:`install`).
- **AGN component dominates or the fit fails with ADD_AGN**: with the default power-law AGN model,
  ``AGNTAUMIN``/``AGNTAUMAX`` are slopes; the defaults (5 to 15) are not sensible slopes. Set, e.g., -3 to 3.
- **Nested sampling stops "at the call limit"**: very high-S/N data make the posterior narrow, which is slow
  for nested sampling (it needs about ``NMC`` x the information, in nats, iterations). Raise ``NEST_MAXCALL``,
  or use ``MC_SAMP EMCEE``.
- **Very large chi-square with good-looking fits**: catalog errors may be unrealistically small (e.g. S/N of
  several hundred). Consider adding a systematic error floor to the catalog, or ``F_ERR 1``.


Reproducibility
---------------
Sampling is random. To reproduce a run exactly, set the NumPy random seed before running:

.. code-block:: python

    import numpy as np
    np.random.seed(1)
    from gsf import gsf
    gsf.run_gsf_all('my.input', 0)
