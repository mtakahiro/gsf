.. _input:

Input files
===========

Configuration file
------------------
All settings are given in a plain-text configuration file, one keyword per line, followed by its value.
Anything after ``#`` is a comment:

.. code-block:: text

    ZMC         1.90 # Input redshift.
    FILTER      203,204,205

See :doc:`parameters` for all keywords. Keywords that gsf does not recognize are listed in a warning
at the start of a run.


Broadband catalog
-----------------
gsf reads the ascii catalog given by ``CAT_BB``. The format is similar to EAZY
(`Brammer et al. 2008 <http://adsabs.harvard.edu/abs/2008ApJ...686.1503B>`__) and
FAST (`Kriek et al. 2009 <http://adsabs.harvard.edu/abs/2009ApJ...700..221K>`__):

.. code-block:: text

    # id redshift F202 E202 F205 E205 ...

- ``id`` (or ``ID``): object ID, matched to ``ID`` in the configuration file (or ``--id``).
- ``F<filter>``, ``E<filter>``: flux and 1-sigma error for each filter in ``FILTER``, where ``<filter>`` is the
  filter ID (see :ref:`Filter`). For example, with ``FILTER 202,205``, the columns are ``F202 E202 F205 E205``.
- ``redshift`` (optional): used if ``ZMC`` is not given in the configuration file.
- ``ez_l``, ``ez_u`` (optional): lower and upper redshift uncertainties, used for the redshift range if
  ``ZMCMIN``/``ZMCMAX`` are not given.

Fluxes are in f_nu with a magnitude zero point of :math:`m_0=25` by default, i.e.

.. math::

    m = -2.5 \log_{10}(f_\nu)+m_0

A different zero point can be given by ``MAGZP`` (e.g. 23.9 for microJy, 8.9 for Jy).

Data points with :math:`f/\sigma` below ``SNLIM`` are treated as upper limits in the likelihood
(see :doc:`fitting`). Points with a zero or negative error are not used. Filters listed in ``SKIPFILT``
are fitted only as upper limits at their measured flux (the model may not exceed them), and the measured
excess over the model is reported, e.g. for bands boosted by strong emission lines.

.. _Filter:

Filter response curves
----------------------
Filter IDs in ``FILTER`` correspond to response curve files, ``<ID>.fil``: filter ``205`` is read from
``205.fil``. The standard set of curves (from EAZY) is installed with gsf. To use a filter that is not in it,
or your own version of one, put its curve in a folder and give that folder as ``DIR_FILT`` in the input file
(e.g. ``DIR_FILT ./my_filters/``). gsf looks there first and takes any other filter from its own set, so the
folder needs only the curves you add. The format is:

.. code-block:: text

    # [line number] [wavelength in AA] [response]


Spectra
-------
Spectra are read from ``DIR_EXTR``. ``SPEC_FILE`` gives up to three comma-separated files (e.g. two grism
orientations, or G102 and G141), whose normalizations relative to the photometry are set by ``CZ0``,
``CZ1``, and ``CZ2``. Three formats are accepted:

- **ascii** (any extension other than ``.fits`` or ``.asdf``): three columns,

  .. code-block:: text

      # [wavelength in AA] [flux_nu] [error of flux_nu]

  with flux and error in f_nu at the same zero point as the photometry (``MAGZP``).

- **fits**: a binary table in extension 1 with columns ``wave``, ``flux``, and ``full_err``. Wavelengths in
  micron are converted to Angstrom automatically. If the zero point differs from the photometry, give it by
  ``MAGZP_SPEC``. Pixels with ``full_err <= 0`` are not used.

- **asdf**: a tree with ``wavelength`` (with units), ``flux``, and ``fluxvar`` (variance), under the object ID.


Line-spread function
~~~~~~~~~~~~~~~~~~~~
Model templates are convolved to the resolution of the data, as selected by ``MORP``:

- ``moffat`` or ``gauss`` (grism spectra): the templates are convolved with the 1-dimensional source
  profile, a Moffat function,

  .. math::

      f(r;\alpha,\gamma) =  A \Big[1+\Big({r^2\over{\gamma^2}}\Big)\Big]^{-\alpha}

  or a Gaussian,

  .. math::

      f(r;\gamma) =  A \exp{\Big({-r^2\over{2\gamma^2}}\Big)}

  with parameters read from ``MORP_FILE`` (in ``DIR_EXTR``; ``$ID`` in the name is replaced by the object ID),
  an ascii file with columns ``A gamma alp`` (put any value for ``alp`` for a Gaussian), in pixels.

- ``jwst-prism``, or ``nirspec_g140m``, ``nirspec_g140h``, ``nirspec_g235m``, ``nirspec_g235h``,
  ``nirspec_g395m``, ``nirspec_g395h``: the templates are smoothed to the resolution curve of the JWST/NIRSpec
  disperser (``config/jwst_nirspec_*_disp.fits``). With ``DIFF_CONV 1``, the convolution accounts for the
  wavelength-dependent resolution of the templates themselves (slower).

- Otherwise (e.g. slit spectra): the templates are convolved to the velocity dispersion ``VDISP`` (km/s), if given.

The intrinsic resolution of the templates is set by ``SIG_TEMP`` (km/s; default 50).


Far-IR photometry
-----------------
Far-IR fluxes are given in a separate catalog, ``CAT_BB_DUST``, in the same format as ``CAT_BB``, with
filters listed in ``FIR_FILTER``. They are fitted with a modified blackbody when ``TDUSTMIN``,
``TDUSTMAX``, and ``DELTDUST`` are given (see :doc:`templates`).
