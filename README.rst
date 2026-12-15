gsf
~~~

.. image:: https://github.com/mtakahiro/gsf/actions/workflows/tests.yml/badge.svg
   :target: https://github.com/mtakahiro/gsf/actions/workflows/tests.yml
   :alt: Tests

.. image:: https://img.shields.io/pypi/v/gsf.svg
   :target: https://pypi.org/project/gsf/
   :alt: PyPI

**gsf** is a flexible SED-fitting code for galaxies, with non-parametric star formation and
metallicity histories.

- Used in `Morishita et al. (2018) <http://adsabs.harvard.edu/abs/2018ApJ...856L...4M>`__ and `Morishita et al. (2019) <https://ui.adsabs.harvard.edu/abs/2019ApJ...877..141M/abstract>`__.
- Uses FSPS templates (generated within the code with python-fsps) or BPASS templates.
- Originally designed for HST grism data; it now fits broadband photometry, grism and slit spectra, and JWST/NIRSpec
  prism spectra, optionally with nebular emission, AGN, and far-IR dust emission.


*Why do I need gsf?*
~~~~~~~~~~~~~~~~~~~~

The strength of gsf lies in its flexibility to model the galaxy spectrum by adopting a flexible approach to the galaxy's star formation history 
and metallicity enrichment history. This flexibility is a huge advantage and allows the user to explore a wide range of galaxy properties, 
including nebular emission and redshift (although the latter is not recommended due to the significant CPU cost).

However, this flexibility comes at the expense of increased parameters, which could lead to a situation where the final results are 
significantly unconstrained. Therefore, it is advised that users have a sufficient number of data points spread across wide wavelength range, 
rest-UV-to-NIR, or high-S/N spectrum where continuum features are visible.

For users without a sufficient number of data points, gsf can still offer SED fit at a reduced number of parameters, for example, 
fixed ranges of age, dust attenuation, metallicity, etc. Therefore, users are recommended to understand the advantage of gsf 
over other SED fitting tools. For example, if the user is interested in quickly getting reasonable inference on stellar masses of many galaxies 
from a survey, FAST/FAST++ (Kriek+09) offers excellent affordability. On the other hand, gsf can allow the user to explore a wider parameter range, 
and to *maximize* their uncertainty estimates, of galaxy properties that could have been potentially underestimated with the simplified 
configuration assumed in general SED fitting tools.


========================================================================================


Demonstration
~~~~~~~~~~~~~
.. image:: ./sample.png

- Fitting movie can be found `here <https://youtu.be/pdkA9Judd-M>`__.


Installation
~~~~~~~~~~~~

gsf requires Python 3.13 or newer. Creating a new environment is recommended:

.. code-block:: bash

    conda create -n gsf python=3.13
    conda activate gsf

Install the latest release from PyPI, or the development version from this repository:

.. code-block:: bash

    pip install gsf

    # or
    git clone https://github.com/mtakahiro/gsf.git
    cd gsf
    pip install -e ".[test]"

The dependencies (astropy, numpy, scipy, lmfit, emcee, zeus-mcmc, asdf, corner, matplotlib, python-fsps, ...)
are installed automatically. For nested sampling (``MC_SAMP NEST``), also run ``pip install "gsf[nested]"``.

python-fsps needs the `FSPS <https://github.com/cconroy20/fsps>`__ data files. Follow
`its instructions <https://github.com/dfm/python-fsps>`__ and set ``SPS_HOME``:

.. code-block:: bash

    git clone https://github.com/cconroy20/fsps.git /path/to/fsps
    export SPS_HOME=/path/to/fsps/

Set ``GSF`` to the gsf repository (the directory that contains ``config/``, with the filter curves).
If it is not set, gsf uses the directory that contains the package.

.. code-block:: bash

    export GSF=/path/to/gsf/

Check your installation (the unit tests do not need the FSPS data):

.. code-block:: bash

    python -m pytest gsf/tests


Examples
~~~~~~~~
A small example (one galaxy with HST and Spitzer photometry) is in `example/ <./example/>`__:

.. code-block:: bash

    cd example
    python run_gsf.py gds_43114.input 0

More example data and `notebooks <https://github.com/mtakahiro/gsf_examples/tree/master/example/>`__ are in
`gsf_examples <https://github.com/mtakahiro/gsf_examples>`__. To make a new configuration file:

.. code-block:: bash

    python example/get_configfile.py


Execution flag
~~~~~~~~~~~~~~
- 0: Generate z=0 templates (takes a while if MILES is specified in the fsps config file). Start from here if any critical parameter (e.g., Z-range, age bins) in the config file is changed. This then proceeds to the next step.
- 1: Redshift the templates to z=z_input, using the existing z=0 templates (from step 0). This then proceeds to the next step.
- 2: Main fitting, using the existing redshifted templates (from step 1). This then proceeds to the next step.
- 3: Create plots from the fitting results.


Tips
~~~~
- The input redshift is given by ``ZMC`` (``ZGAL`` from older versions is still accepted). With ``F_ZMC 1``,
  redshift is a free parameter within ``ZMCMIN``-``ZMCMAX`` (default: ``ZMC`` +/- 1).
- ``NWALK`` must be at least twice the number of free parameters (it is raised automatically otherwise).
- ``NCPU`` > 1 runs the sampler on several processes. It helps when the likelihood is expensive (e.g. long spectra);
  for photometry-only fits, a single process is usually faster.
- With ``ADD_AGN 1``, the default AGN model is a power law, f ~ lambda^AGNTAU; set ``AGNTAUMIN``/``AGNTAUMAX`` to slopes (e.g. -3 to 3).


Release notes
~~~~~~~~~~~~~
- V2.1: Python 3.13 / NumPy 2 support. Many bug fixes that affect results (MCMC burn-in, redshift range, IGM attenuation
  during redshift fitting, far-IR dust templates, tau models, nested sampling) and a faster likelihood. See `CHANGELOG.md <./CHANGELOG.md>`__.
- V2.0: Functional SFH model (exponential, delayed tau, etc.) is back. Cleaned up some plotting scripts.
- V1.9: Some output files (mostly fits) are deprecated; use the asdf files instead.
- V1.8: JWST prism spectra can be fit. Usability in notebooks has been improved. Logger has been implemented (thanks to Antonio Addis).
- V1.7.4: pytest has been implemented.
- V1.6: Emission lines can be added to the stellar templates, controlled by two parameters, Aneb (amplitude) and logU.
- Far-IR data can be fit simultaneously with a simple gray body spectrum.
- V1.3: log-space samplings for amplitude parameters are implemented.
- V1.2: BPASS templates can also be used. Those who wish to try the functionality, please contact the author.
- Data sets without grism data, despite the code's name, can be also provided.


Citation
~~~~~~~~~

.. code-block:: bash
    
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
