.. _overview:

Overview
========
gsf is a flexible, Python-based SED-fitting code designed for extragalactic science.
It fits photometric data points, simultaneously with spectra if provided,
to obtain the posterior probability of galaxy physical properties, such as stellar mass, dust attenuation,
metallicity, and star formation and metallicity enrichment histories.

Because it samples the posterior with Markov-Chain Monte-Carlo (MCMC), it usually takes more time
(a few minutes to hours, depending on the number of parameters and the length of the chains) than
SED-fitting codes based on chi-square minimization.

Main features:

- Non-parametric SFH with any set of age bins (``AGE``), or functional-form SFHs (``SFH_FORM``; tau and delayed-tau models).
- Metallicity common to all ages, or evolving with each age bin (``ZEVOL``).
- Several dust attenuation laws (``DUST_MODEL``).
- Optional nebular emission (``ADD_NEBULAE``), AGN (``ADD_AGN``), and far-IR dust emission (modified blackbody).
- Redshift as a free parameter (``F_ZMC``).
- Upper limits (non-detections) are included in the likelihood.
- FSPS (via python-fsps) or BPASS stellar population templates.
- emcee, zeus, or dynesty (nested sampling) samplers.


Basic workflow
--------------
1. gsf generates templates at z=0 with FSPS or BPASS (:ref:`template_z0`).
   Here the critical template parameters are fixed (IMF, metallicity grid, age bins).

2. gsf shifts the templates to the input redshift, in wavelength and flux, and convolves them with the
   filter response curves (and with the line-spread function, if spectra are given) (:ref:`template_z`).

3. gsf finds initial parameters with a minimizer, then samples the posterior with MCMC (:ref:`fitting`).

4. gsf writes the results and makes figures of the SED and the star formation history (:ref:`output`).

.. image:: ./plot/flowchart.png


Limitations
-----------
- The flexibility comes with many parameters. Results can be poorly constrained unless the data cover a wide
  wavelength range (rest-frame UV to near-IR) or include a high-S/N spectrum with visible continuum features.
  Fixing or narrowing some parameters (``ZFIX``, ``AVFIX``, ``AGEFIX``) helps in that case.
- gsf was not designed primarily as a photometric-redshift code; see :doc:`redshift_fitting`.
- Templates are generated once at z=0 and at the input redshift; changing template parameters requires
  re-running from step 0 (see :ref:`template_z0`).
