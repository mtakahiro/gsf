.. _example:

Quick start
===========

Running the bundled example
---------------------------
The repository includes a small example: one galaxy at z=1.9 with HST and Spitzer photometry.

.. code-block:: bash

    cd example
    python run_gsf.py gds_43114.input 0

This generates the z=0 templates (in ``./templates/``), fits the photometry, and writes the results and
figures to ``./output/`` (see :doc:`output`). With the default settings (1000 MCMC steps, 50 walkers), the
run takes about a minute on a laptop, most of it in generating the templates.

More example data and notebooks are available at
`gsf_examples <https://github.com/mtakahiro/gsf_examples>`__.


Execution flag
--------------
The second argument of ``run_gsf.py`` selects where the pipeline starts:

- 0: Generate templates at z=0 (takes a while if MILES is specified in the fsps config file). Start from here
  if any template parameter (e.g. metallicity range, age bins, IMF, nebular/AGN options) is changed.
  Then continues to 1.
- 1: Redshift the z=0 templates (from step 0) to the input redshift, and calculate model fluxes for the
  input filters and spectra. Then continues to 2.
- 2: Fitting. If ``ZVIS`` is 1, gsf asks whether the initial redshift fit is reasonable. Then continues to 3.
- 3: Make the SFH and SED figures and output files from existing results.

z=0 templates do not depend on the object or its redshift, so they can be shared among objects that
use the same template parameters: run step 0 once, then run each object from step 1.


Command-line options
--------------------
.. code-block:: bash

    python run_gsf.py <config-file> <execution-flag> [--id ID] [--z REDSHIFT] [--delwave DELTA_WAVE]

- ``--id``: target ID, which overrides ``ID`` in the configuration file. gsf finds the object with the same id
  in the broadband catalog (``CAT_BB``), so one configuration file can be used for many targets.
  The redshift is then taken from ``ZMC``, or from the ``redshift`` column of the catalog.
- ``--z``: redshift, which overrides ``ZMC``.
- ``--delwave``: wavelength step (Angstrom) to which the templates are resampled (default 20).
  Coarser templates are faster to fit, in particular with redshift as a free parameter.


Using gsf from Python
---------------------
The same pipeline can be called from Python or a notebook:

.. code-block:: python

    from gsf import gsf

    MB = gsf.run_gsf_all('gds_43114.input', 0, idman=None, zman=None, delwave=20)

``run_gsf_all`` returns the main class (:class:`gsf.fitting.Mainbody`), which holds the data, templates, and
fitting results.


Making a configuration file
---------------------------
.. code-block:: bash

    python example/get_configfile.py

This writes a configuration file that lists the available keywords; see :doc:`parameters` for their meaning.
