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
The latest release from PyPI:

.. code-block:: bash

    pip install gsf

Or the development version, from the repository:

.. code-block:: bash

    git clone https://github.com/mtakahiro/gsf.git
    cd gsf
    pip install -e ".[test]"

Optional extras: ``pip install "gsf[nested]"`` for nested sampling (dynesty), and ``pip install "gsf[docs]"``
to build this documentation.


FSPS data files
---------------
python-fsps needs the `FSPS <https://github.com/cconroy20/fsps>`__ data files, located by the environment
variable ``SPS_HOME``. See the `python-fsps <https://github.com/dfm/python-fsps>`__ installation instructions.

.. code-block:: bash

    git clone https://github.com/cconroy20/fsps.git /path/to/fsps
    export SPS_HOME=/path/to/fsps/


The ``GSF`` environment variable
--------------------------------
gsf reads the filter response curves and other configuration files from the ``config/`` directory of the
repository. Set ``GSF`` to the directory that contains ``config/``:

.. code-block:: bash

    export GSF=/path/to/gsf/

If ``GSF`` is not set, gsf uses the directory that contains the installed package (which works for an
editable install from the repository). A different location can also be given with ``CONFIG`` in the
configuration file.


Checking the installation
-------------------------
The unit tests do not need the FSPS data files:

.. code-block:: bash

    python -m pytest gsf/tests

To check the full pipeline, run the bundled example (see :doc:`example`).
