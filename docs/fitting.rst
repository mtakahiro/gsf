.. _fitting:

Fitting process
===============

Fitting (execution flag 2)
--------------------------
1. **Initial parameters.** gsf first fits the data with a minimizer (``FNELD``), starting from each
   metallicity on the grid, and keeps the best fit. If redshift, nebular, AGN, or dust parameters are free,
   they are added and the fit is refined.

2. **Preliminary redshift fit.** With ``F_ZMC 1``, gsf fits the redshift (and, with spectra, the spectral
   normalizations ``CZ0``, ``CZ1``, ``CZ2``) with a short MCMC (``NMCZ``, ``NWALKZ``), using the best-fit model.
   With ``ZVIS 1``, it shows the result and asks whether to continue.

3. **Starting points** (``EMCEE`` and ``ZEUS``). Different star-formation histories can fit the same photometry about
   equally well, and walkers rarely move between them. gsf therefore repeats the fit from ``INIT_NSTART`` (default 32)
   points, each the best of 200 random ones, and shares the walkers among all fits within 5 in ln P of the best.
   This takes ~10 s for photometry at a fixed redshift. The walkers of the different solutions are not weighted by
   their probabilities unless the chain mixes well; see the note on masses and ages below.

4. **Sampling** of the posterior (``MC_SAMP``):

   - ``EMCEE`` (default): `emcee <https://emcee.readthedocs.io>`__ with differential-evolution moves, ``NWALK``
     walkers for ``NMC`` steps. The first half of the chain is discarded as burn-in and the rest is thinned
     by 10. If the chain converges earlier (checked with the autocorrelation time every
     max(``NMC``/10, 1000) steps), sampling stops there.
   - ``ZEUS``: the ensemble slice sampler `zeus <https://zeus-mcmc.readthedocs.io>`__.
   - ``NEST``: nested sampling with `dynesty <https://dynesty.readthedocs.io>`__, with ``NMC`` live points (1000 is a good
     value). It needs no starting point and weights separate solutions by their probabilities, so it is recommended
     for final masses, ages and star-formation rates. It takes several times longer than ``ZEUS``.
     It uses the same model and likelihood as ``EMCEE``. The uniform bounds of the parameters, the redshift
     prior and ``AVPRIOR_SIGMA`` enter through the prior transform; the SFH prior (``NORDER_SFH_PRIOR``) and
     ``NEBULAE_PRIOR`` stay in the likelihood. The run stops when the remaining log-evidence is below ``DLOGZ``
     (or at ``NEST_MAXCALL`` likelihood calls, with a warning). The log-evidence and its error are written to
     ``params/meta`` of ``gsf_<ID>.asdf`` (``LOGZ``, ``LOGZERR``), e.g. to compare models with and without AGN. With the
     SFH or nebular prior on, ``LOGZ`` is offset by a constant, so compare it only between runs with the same
     priors.

   With ``NCPU`` > 1, the likelihood is evaluated in parallel.

   After ``EMCEE`` or ``ZEUS``, gsf compares the walkers with each other and warns if they stay in different parts of
   the parameter space. The errors, and the balance between the solutions, are then not reliable.


Likelihood
----------
For each data point :math:`i`, the residual is

.. math::
    \mathrm{resid}_i = (f_{\mathrm{model},i} - f_{\mathrm{obs},i}) / \sigma_i

where :math:`\sigma_i` is the 1-sigma error (inflated as :math:`\sigma_i^2 = \sigma_{\mathrm{obs},i}^2 + f^2 f_{\mathrm{model},i}^2`
if ``F_ERR`` is 1). The log likelihood is

.. math::
    \ln \mathcal{L} = -0.5 \left[ \sum_{i} \left( \mathrm{resid}_i^2 + \ln (2 \pi \sigma_i^2) \right) - 2 \chi_\mathrm{nd} \right]

where the sum runs over detections (data points with positive flux and error), and :math:`\chi_\mathrm{nd}`
adds the contribution from photometric non-detections (:math:`f/\sigma \le \mathrm{SNLIM}`), if ``USE_UPLIM`` is 1.
Non-detections enter only this term. If ``USE_UPLIM`` is 0, they are treated as detections.

.. math::
    \chi_\mathrm{nd} = \sum_{j} \ln \left( \frac{1}{2}
    \left[1 + \mathrm{erf} \left(\frac{f_{\mathrm{lim},j} - f_{\mathrm{model},j}}{\sqrt{2}\sigma_j}\right) \right] \right)

with :math:`f_{\mathrm{lim},j} = \mathrm{SNLIM} \times \sigma_j`: the log-probability to measure a flux below the limit.
It does not depend on the flux units. For the filters in ``SKIPFILT``, both :math:`f_{\mathrm{lim},j}` and
:math:`\sigma_j` are the measured flux. Up to v2.3.0, :math:`\sigma_j` and the limit were both
:math:`\sigma_{\mathrm{obs},j}/\mathrm{SNLIM}`, which made the limits too strict for SNLIM > 1.
See the appendix of `Sawicki (2012) <https://ui.adsabs.harvard.edu/abs/2012PASP..124.1208S/abstract>`__ for the
derivation.

The log posterior is

.. math::
    \ln P = \ln \mathcal{L} + \ln \pi(\theta)

where :math:`\pi(\theta)` is the prior (see :doc:`prior`).


Plots and summary (execution flag 3)
------------------------------------
gsf draws random samples from the chain to calculate the posterior of derived quantities (stellar mass, SFH,
UV magnitude and slope, line fluxes, etc.), and writes the files and figures described in :doc:`output`.
