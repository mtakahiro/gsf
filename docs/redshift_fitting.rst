.. _redshift_fitting:

Redshift fitting
================
gsf can make redshift a free parameter (``F_ZMC 1``), within ``ZMCMIN``-``ZMCMAX``. It was not designed as a
photometric-redshift code, though: use it to refine a redshift that is approximately known, and to propagate its
uncertainty into the other parameters.

To save time and disk space, gsf generates templates only at the input redshift, ``ZMC``. During the fit:

- When the redshift of a sample is within 0.1 of ``ZMC`` (``deltaz_lim`` in :class:`gsf.function_class.Func`),
  gsf shifts the model fluxes in wavelength (nearest-neighbour). For broadband photometry this is a coarse
  approximation, so the redshift posterior is mostly constrained by the spectra and by the Lyman break.
- When it is further away, gsf recalculates the broadband fluxes from the full-resolution model with the filter
  curves (:func:`gsf.function.filconv`). This is more accurate but slower.
- The IGM absorption (Lyman break) is always calculated at the redshift of each sample.

The extra steps slow down the fit, by up to a factor of ~10, mostly because of the number of wavelength points
in the templates and filter curves. Coarser templates (``--delwave``, see :doc:`example`) reduce the cost.

gsf first runs a preliminary redshift fit (see :doc:`fitting`), whose redshift probability is written to
``zprob_<ID>.txt``.
