.. _install:

Installation
============

Requirements
------------
gsf requires **Python 3.13 or newer**. All Python dependencies (astropy, numpy, scipy, lmfit, emcee,
zeus-mcmc, asdf, corner, matplotlib, pandas, specutils, dust_extinction, python-fsps, ...) are installed
automatically by pip. A new environment is recommended:

.. code-block:: bash

    conda create -n gsf python=3.13
    conda activate gsf


Installing gsf
--------------
gsf is on PyPI as ``gsf-sed``; it is imported as ``gsf``:

.. code-block:: bash

    pip install gsf-sed

The package named ``gsf`` on PyPI is an unrelated project; do not ``pip install gsf``.

To work on the code (or run the tests), install it from the repository:

.. code-block:: bash

    git clone https://github.com/mtakahiro/gsf.git
    cd gsf
    pip install -e ".[test]"

Optional extras: ``nested`` for nested sampling (dynesty; ``pip install "gsf-sed[nested]"``), and ``docs`` to
build this documentation (``pip install -e ".[docs]"``).


FSPS data files
---------------
python-fsps needs the `FSPS <https://github.com/cconroy20/fsps>`__ data files, located by the environment
variable ``SPS_HOME``. See the `python-fsps <https://github.com/dfm/python-fsps>`__ installation instructions.

.. code-block:: bash

    git clone https://github.com/cconroy20/fsps.git /path/to/fsps
    export SPS_HOME=/path/to/fsps/


Data files
----------
The filter response curves and other data files of gsf are installed with it; nothing needs to be set. To use
filters that gsf does not have, see :ref:`Filter`.


Checking the installation
-------------------------
The unit tests do not need the FSPS data files:

.. code-block:: bash

    python -m pytest gsf/tests

To check the full pipeline, run the bundled example (see :doc:`example`).
