.. _templates:

Generating templates
====================

.. _template_z0:

Rest-frame templates (execution flag 0)
---------------------------------------
gsf first generates rest-frame templates with `python-fsps <https://github.com/dfm/python-fsps>`__
(`Conroy et al. 2009 <http://adsabs.harvard.edu/abs/2009ApJ...699..486C>`__), for each metallicity
(``ZMIN``-``ZMAX``, or ``ZFIX``) and age bin (``AGE``), with the IMF given by ``NIMF``. The isochrones and
spectral library are those set in your fsps installation. Mass-to-light ratios, surviving stellar masses, and
Lick indices are stored for each template.

The templates are saved in ``spec_all.asdf`` in ``DIR_TEMP``. This file does not depend on the object or its
redshift, so it can be shared among objects with the same template parameters. If you change any of those
parameters (IMF, metallicity grid, age bins, ``TAU0``, nebular or AGN grids), re-run from flag 0, or keep the
templates in a separate ``DIR_TEMP``; gsf checks that the library matches the configuration and stops otherwise.

The star formation in each age bin is set by ``TAU0``:

- negative (default): a simple stellar population (SSP) at each age;
- 99: a composite stellar population (CSP), with constant star formation over each bin, so that bins are
  continuously connected;
- otherwise: constant star formation over ``TAU0`` Gyr in each bin.

.. image:: ./plot/pixel.png

Nebular templates (continuum and lines, from fsps with the gas metallicity equal to the stellar metallicity)
are generated for each ionization parameter in ``logUMIN``-``logUMAX``, and AGN templates for each ``AGNTAU``
if ``ADD_AGN`` is 1.

Other template sets:

- **Functional-form SFHs** (``SFH_FORM``): templates on a grid of age (``AGEMIN``-``AGEMAX``) and tau
  (``TAUMIN``-``TAUMAX``), both in log(Gyr).
- **BPASS** (``BPASS 1``): templates from the BPASS models in ``DIR_BPASS``. Only the BPASS metallicities are
  available, so ``ZFIX`` is recommended. Nebular emission can be added from Cloudy models (``DIR_CLOUDY``).
- **User templates** (``LIST_TEMP``): a table with columns ``file``, ``logZ`` (log Z/Zsun), ``logT`` (log age
  in Gyr), ``logU`` (-99 for stellar templates), and ``Ms_form`` (stellar mass formed per template). Each file is an
  ascii table with ``wavelength`` (AA) and ``flux`` columns.


.. _template_z:

Shifting templates to the input redshift (execution flag 1)
-----------------------------------------------------------
gsf then shifts the rest-frame templates to the input redshift and calculates the model fluxes in the input
filters and on the wavelength grid of the spectra, for a one-to-one comparison with the data:

- Redshift:

  .. math::

      \lambda_\mathrm{obs} = \lambda_\mathrm{rf} (1 + z)

- Flux scaling:

  .. math::

      f_{\nu,\mathrm{obs}} = {(1+z) L_\nu \over 4 \pi d_L^2}

  where :math:`d_L` is the luminosity distance (WMAP9 cosmology).

- Convolution with the line-spread function of the spectra (see :doc:`input`) and with the filter response curves.

These templates are kept in memory for the fit. The wavelength sampling can be coarsened with ``--delwave``
(see :doc:`example`), which speeds up the fit.


Dust attenuation and IGM absorption
-----------------------------------
Dust attenuation (``DUST_MODEL``) and IGM absorption are applied during the fit, at the current Av and redshift
of each sample, rather than stored in the templates. For the IGM, gsf uses the analytic model of
`Inoue et al. (2014) <https://ui.adsabs.harvard.edu/abs/2014MNRAS.442.1805I/>`__ (Lyman-series and Lyman-continuum
absorption by the Lyman-alpha forest and damped Lyman-alpha systems). A model of IGM damping-wing absorption
by a partially neutral IGM (`Dijkstra 2014 <https://ui.adsabs.harvard.edu/abs/2014PASA...31...40D/>`__),
with the neutral fraction set by ``XHIFIX`` or ``F_XHI``, is also implemented but is not used by default.


Far-IR dust emission
--------------------
If ``TDUSTMIN``, ``TDUSTMAX``, and ``DELTDUST`` are given, gsf adds an optically thin modified blackbody
for each dust temperature :math:`T_d` on that grid:

.. math::

    f_\nu = {(1+z) \over d_L^2} \kappa_\nu M_\mathrm{dust} \left[B_\nu(T_d) - B_\nu(T_\mathrm{CMB}(z))\right],
    \quad \kappa_\nu = 0.0484 \left({\nu \over 345\,\mathrm{GHz}}\right)^{1.8} \mathrm{m^2\,kg^{-1}}

where :math:`T_\mathrm{CMB}(z) = 2.726(1+z)` K, so the flux is measured against the CMB background. The dust mass
(``MDUST``, log Msun) and temperature (``TDUST``) are free parameters.
