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
The templates are averaged over each step, so that the flux of emission lines is conserved.
The position of a line is known only to within a step. If a strong line falls on the edge of a filter, in particular
of a medium or narrow band, use a smaller step: with 20 Angstrom, the flux in such a band can be off by tens of percent.

.. warning::
    Before v2.3.2, the nearest template pixel was taken instead. With steps wider than the lines, lines of the
    nebular templates were lost or became several times too strong: with the default of ``run_gsf.py``
    (``--delwave 20``), H-alpha of BPASS templates was missing, and H-beta was 20 times too strong. Refit
    objects that were fitted with ``ADD_NEBULAE 1`` and an earlier version, unless ``--delwave`` was about 1.


Dust attenuation and IGM absorption
-----------------------------------
Dust attenuation (``DUST_MODEL``) and IGM absorption are applied during the fit, at the current Av and redshift
of each sample, rather than stored in the templates. ``IGM_MODEL`` selects the IGM model:

- ``INOUE`` (default): the analytic model of
  `Inoue et al. (2014) <https://ui.adsabs.harvard.edu/abs/2014MNRAS.442.1805I/>`__, i.e. Lyman-series and
  Lyman-continuum absorption by the Lyman-alpha forest and damped Lyman-alpha systems, averaged over sightlines.
  It does not depend on the neutral fraction of the IGM, so ``XHIFIX`` and ``F_XHI`` are ignored.
- ``DIJKSTRA``: the damping wing of a partially neutral IGM, with optical depth proportional to the neutral
  fraction :math:`x_\mathrm{HI}` (`Dijkstra 2014 <https://ui.adsabs.harvard.edu/abs/2014PASA...31...40D/>`__,
  Eq. 30), and complete absorption blueward of Lyman alpha. :math:`x_\mathrm{HI}` is fixed by ``XHIFIX``, or is
  a free parameter with ``F_XHI 1``.

Both curves, and the dust attenuation, are applied to the full-resolution model spectrum in the rest frame. The
broadband model fluxes are then the averages of that spectrum over each filter, at the redshift of the sample:

.. math::

    f_\nu^\mathrm{band} = {\int R(\lambda)\, f_\nu(\lambda / (1+z))\, d\lambda / \lambda
    \over \int R(\lambda)\, d\lambda / \lambda},

computed as in :func:`gsf.function.filconv`, which also makes the broadband templates: the integral is
evaluated on a fixed grid for each filter (its own sampling, or half the template pixel where that is finer),
with the model spectrum interpolated linearly. Where the spectrum covers only part of a filter, the average is
over the covered part. At ``ZMC``, the model therefore equals the broadband templates, and it is continuous in
redshift. A filter that covers the Lyman break, or a steep part of the
attenuation curve, therefore sees the transmission averaged over its band, not the value at its central
wavelength. Spectra are evaluated pixel by pixel, at the rest-frame wavelength of each pixel.

Before v2.1.1, :func:`gsf.function.filconv` summed over the template pixels inside each filter, with the filter
curve taken at the nearest point. On coarse templates (large ``--delwave``) this was inaccurate where the
spectrum is steep: by up to 10% in the rest-frame far-UV in the example, against 0.14% now.


Far-IR dust emission
--------------------
If ``TDUSTMIN``, ``TDUSTMAX``, and ``DELTDUST`` are given, gsf adds an optically thin modified blackbody
for each dust temperature :math:`T_d` on that grid:

.. math::

    f_\nu = {(1+z) \over d_L^2} \kappa_\nu M_\mathrm{dust} \left[B_\nu(T_d) - B_\nu(T_\mathrm{CMB}(z))\right],
    \quad \kappa_\nu = 0.0484 \left({\nu \over 345\,\mathrm{GHz}}\right)^{1.8} \mathrm{m^2\,kg^{-1}}

where :math:`T_\mathrm{CMB}(z) = 2.726(1+z)` K, so the flux is measured against the CMB background. The dust mass
(``MDUST``, log Msun) and temperature (``TDUST``) are free parameters.
