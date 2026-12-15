.. _prior:

Priors
======
gsf samples the posterior probability of the parameters, :math:`P(\theta|D) \propto \mathcal{L}(D|\theta)\,\pi(\theta)`.
Unless noted below, the prior of each parameter is flat within its range:

.. math::
    \pi(\theta) &= 1\ \mathrm{if}\ \theta_\mathrm{min} < \theta < \theta_\mathrm{max} \\
                &= 0\ \mathrm{otherwise}.

**Parameters and their ranges:**

.. list-table::
   :widths: 10 10 30
   :header-rows: 1

   * - Parameter
     - Range
     - Description
   * - A<n>
     - [``AMIN``:``AMAX``]
     - Amplitude of age bin n, in log. Default -10 to 10. Bins older than the Universe are fixed to ``AMIN``.
   * - Z<n>
     - [``ZMIN``:``ZMAX``]
     - Metallicity, in log(Z/Zsun). One parameter (Z0), or one per age bin if ``ZEVOL`` is 1.
   * - AV0
     - [``AVMIN``:``AVMAX``]
     - Dust attenuation in the V band, in mag. Default 0 to 4.
   * - zmc
     - [``ZMCMIN``:``ZMCMAX``]
     - Redshift, if ``F_ZMC`` is 1. Default ``ZMC`` +/- 1, or the ``ez_l``/``ez_u`` columns of the catalog.
   * - AGE<n>, TAU<n>
     - [``AGEMIN``:``AGEMAX``], [``TAUMIN``:``TAUMAX``]
     - Age and tau of functional-form SFHs, in log(Gyr). The maximum age is limited to the age of the Universe.
   * - Aneb, logU
     - [-10:10], [``logUMIN``:``logUMAX``]
     - Amplitude (log) and ionization parameter of the nebular component.
   * - Aagn, AGNTAU
     - [``AAGNMIN``:``AAGNMAX``], [``AGNTAUMIN``:``AGNTAUMAX``]
     - Amplitude (log) and parameter of the AGN component.
   * - MDUST, TDUST
     - [0:15], temperature grid
     - Dust mass (log Msun) and temperature of the far-IR component.
   * - logf
     - [-10:3]
     - Error-inflation parameter, if ``F_ERR`` is 1.

**Other priors:**

- ``AVPRIOR_SIGMA``: the prior on Av is a Gaussian centred at Av=0, of width ``AVPRIOR_SIGMA``/sqrt(2), within
  [``AVMIN``:``AVMAX``].
- ``NORDER_SFH_PRIOR``: favours smooth SFHs. A polynomial of this order is fitted to the log amplitudes as a
  function of log age, and the sum of squared residuals is penalized.
- Redshift: in the preliminary redshift fit, ``EAZY_PZ`` can give a redshift probability distribution
  (columns ``z`` and ``chi2``) to be used as a prior.
- ``NEBULAE_PRIOR`` (experimental): correlates ``Aneb`` with the light-weighted age.
