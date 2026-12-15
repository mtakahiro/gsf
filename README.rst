====
gsf
====

.. image:: https://github.com/mtakahiro/gsf/actions/workflows/tests.yml/badge.svg
   :target: https://github.com/mtakahiro/gsf/actions/workflows/tests.yml
   :alt: Tests

.. image:: https://img.shields.io/badge/license-MIT-blue.svg
   :target: https://github.com/mtakahiro/gsf/blob/master/LICENSE
   :alt: MIT license

**gsf** is a Python code that fits the spectral energy distributions (SEDs) of galaxies with flexible,
non-parametric star formation and metallicity histories, and samples the posterior of their physical
properties with MCMC.

It was built for HST grism spectra (`Morishita et al. 2018 <http://adsabs.harvard.edu/abs/2018ApJ...856L...4M>`__,
`2019 <https://ui.adsabs.harvard.edu/abs/2019ApJ...877..141M/abstract>`__) and now fits broadband photometry,
grism and slit spectra, and JWST/NIRSpec prism spectra.

.. image:: https://raw.githubusercontent.com/mtakahiro/gsf/master/sample.png
   :alt: Example gsf output for the bundled example (GOODS-S 43114): SED fit with residuals, star formation history, and posterior distributions

A movie of the fitting process is `here <https://youtu.be/pdkA9Judd-M>`__.


Features
========

- **Star formation history**: any set of age bins (non-parametric), or tau and delayed-tau models.
- **Metallicity**: one value, or a separate value for each age bin.
- **Dust**: Calzetti, Milky Way, LMC, SMC, or Kriek & Conroy attenuation; far-IR emission from a modified blackbody.
- **Extra components**: nebular emission, AGN, and IGM absorption.
- **Redshift** as a free parameter, and upper limits for non-detections.
- **Templates** from FSPS (via python-fsps), BPASS, or your own.
- **Samplers**: emcee (default), zeus, or dynesty (nested sampling).


Installation
============

gsf needs Python 3.13 or newer. Install it from this repository:

.. code-block:: bash

    git clone https://github.com/mtakahiro/gsf.git
    cd gsf
    pip install -e .

(gsf is not on PyPI: the package named ``gsf`` there is an unrelated project, so do not ``pip install gsf``.)

python-fsps also needs the `FSPS <https://github.com/cconroy20/fsps>`__ data files. Download them and point
``SPS_HOME`` to them:

.. code-block:: bash

    git clone https://github.com/cconroy20/fsps.git /path/to/fsps
    export SPS_HOME=/path/to/fsps/

gsf's data files (filter curves, IGM coefficients) live in the ``config/`` directory of the clone and are
installed with the package, so ``GSF`` does not need to be set. To use your own copy of them (e.g. with
filters you added), set ``GSF`` to the directory that contains that ``config/`` (``export GSF=/path/to/gsf/``),
or give ``CONFIG`` in the input file.

Optional extras: ``pip install -e ".[nested]"`` for nested sampling, and ``pip install -e ".[test]"`` to run the
tests with ``python -m pytest gsf/tests``.


Quick start
===========

Fit the example galaxy included in the repository:

.. code-block:: bash

    cd example
    python run_gsf.py gds_43114.input 0

This makes the templates, runs the fit, and writes the results and figures to ``example/output/``.
It takes about a minute.

To fit your own data, write a configuration file (a starting point is made by
``python example/get_configfile.py``) and a photometric catalog, then run:

.. code-block:: bash

    python run_gsf.py my_galaxy.input 0

The last argument says where to start:

======  ==================================================================================
 Flag    Step
======  ==================================================================================
 0       Make templates at z=0. Needed again only when template settings change.
 1       Shift the templates to the input redshift.
 2       Fit the data.
 3       Make figures and output files from existing results.
======  ==================================================================================

Each step continues to the next, so ``0`` runs everything. Templates from step 0 can be reused for other
objects: run them from ``1``, with ``--id <ID>`` to pick each object from the catalog.

More examples and notebooks are in `gsf_examples <https://github.com/mtakahiro/gsf_examples>`__.


Documentation
=============

The `documentation <https://github.com/mtakahiro/gsf/tree/master/docs>`__ describes the input files,
every configuration keyword, the templates, the fitting and priors, and the output files.
See `CHANGELOG.md <https://github.com/mtakahiro/gsf/blob/master/CHANGELOG.md>`__ for what changed in each version.


When to use gsf
===============

gsf's strength is its flexible star formation and metallicity histories, which let you explore a wide range of
galaxy properties and give realistic (rather than underestimated) uncertainties.

The flexibility means more parameters, so results can be poorly constrained without enough data. gsf works best
with photometry covering the rest-frame UV to near-IR, or with a high-S/N spectrum that shows continuum features.
With fewer data points, you can fix or narrow some parameters (e.g. metallicity, dust, or age bins).

If you only need quick stellar masses for many galaxies, a faster code such as FAST/FAST++
(Kriek et al. 2009) may suit you better.


Citation
========

If you use gsf, please cite `Morishita et al. (2019) <https://ui.adsabs.harvard.edu/abs/2019ApJ...877..141M>`__:

.. code-block:: bibtex

    @ARTICLE{2019ApJ...877..141M,
        author = {{Morishita}, T. and {Abramson}, L.~E. and {Treu}, T. and {Brammer}, G.~B. and {Jones}, T. and {Kelly}, P. and {Stiavelli}, M. and {Trenti}, M. and {Vulcani}, B. and {Wang}, X.},
            title = "{Massive Dead Galaxies at z {\ensuremath{\sim}} 2 with HST Grism Spectroscopy. I. Star Formation Histories and Metallicity Enrichment}",
        journal = {\apj},
        keywords = {galaxies: abundances, galaxies: evolution, galaxies: formation, galaxies: high-redshift, galaxies: star formation, Astrophysics - Astrophysics of Galaxies},
            year = 2019,
            month = jun,
        volume = {877},
        number = {2},
            eid = {141},
            pages = {141},
            doi = {10.3847/1538-4357/ab1d53},
    archivePrefix = {arXiv},
        eprint = {1812.06980},
    primaryClass = {astro-ph.GA},
        adsurl = {https://ui.adsabs.harvard.edu/abs/2019ApJ...877..141M},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
    }


License
=======

MIT. See `LICENSE <https://github.com/mtakahiro/gsf/blob/master/LICENSE>`__.
