.. _redshift_fitting:

Redshift fitting
================
gsf can make redshift a free parameter (``F_ZMC 1``), within ``ZMCMIN``-``ZMCMAX``. It was not designed as a
photometric-redshift code, though: use it to refine a redshift that is approximately known, and to propagate its
uncertainty into the other parameters.

To save time and disk space, gsf generates templates only at the input redshift, ``ZMC``. During the fit:

- The broadband fluxes are recalculated from the full-resolution model at the redshift of each sample: the
  model spectrum, with IGM absorption and dust attenuation, is averaged over each filter curve (see
  :doc:`templates`).
- Spectral pixels are taken from the templates at the rest-frame wavelength of each pixel (linear
  interpolation). Pixels whose rest-frame wavelength falls outside the template spectrum take its edge value,
  so keep the redshift range small compared with the wavelength range of the spectrum.
- The flux is scaled by :math:`(1+z)/D_L(z)^2` relative to ``ZMC``, as if the templates had been made at the
  redshift of the sample. The amplitudes are therefore masses whatever the template redshift; e.g., after the
  fit the templates are remade at the best-fit redshift for the plots, and the posterior model stays the same.

The model is therefore a continuous function of redshift. (Before v2.1.1, gsf switched between three
approximations at 0.1 from ``ZMC``, which made the likelihood jump there.) Free redshift costs about three times
as much per likelihood call as fixed redshift; coarser templates (``--delwave``, see :doc:`example`) reduce
the cost.

gsf first runs a preliminary redshift fit (see :doc:`fitting`), whose redshift probability is written to the
``zprob`` section of ``gsf_<ID>.asdf``.
