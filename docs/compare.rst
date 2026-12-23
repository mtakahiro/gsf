.. _compare:

Comparing samplers
==================

``gsf-compare`` fits one object with several samplers and reports whether they agree. Use it for final values, for
objects with unusual results, or for a few objects of a sample:

.. code-block:: bash

    pip install "gsf-sed[nested]"      # nested sampling needs dynesty
    gsf-compare my_galaxy.input --id 6115 --jobs 4

The z=0 templates must exist (run step 0 once; see :doc:`example`). By default there are four fits: nested sampling
twice with different seeds, ZEUS, and EMCEE. ``MC_SAMP`` of the input file is ignored; ZEUS and EMCEE use its ``NMC``
and ``NWALK``, and nested sampling uses ``--nlive`` live points. At a fixed redshift, nested sampling takes about
10-15 minutes per run, and the others a minute or two. ``gsf-compare --help`` lists the options.

The templates are sampled at 1 Angstrom here, not at the 20 Angstrom of ``run_gsf.py``; ``--delwave`` changes this.


Output
------
In ``compare_<ID>/`` (or ``--out``):

- ``compare_<ID>.txt``: the medians and errors of the stellar mass, SFR, mass-weighted age, dust attenuation, and
  redshift, and the verdict.
- ``compare_<ID>.png``: the same as a figure.
- ``nest_1/``, ``nest_2/``, ``zeus_1/``, ``emcee_1/``: the complete output of each fit in ``out/`` (see :doc:`output`),
  its input file, and its log.


Reading the verdict
-------------------
Nested sampling is the reference, because it does not begin from an initial fit. ZEUS and EMCEE start from the same
initial fits, so that the two can agree with each other and still miss a solution. The report says "NOT CONSISTENT" if

- the two nested sampling runs differ by more than half of the quoted error: nested sampling itself has not converged.
  Use more live points (``--nlive``) or steps (``NEST_STEPS``);
- a median of ZEUS or EMCEE differs from nested sampling by more than half of the quoted error, plus half of the
  difference of the nested runs. Use the nested sampling result;
- an error of ZEUS or EMCEE is less than half of that of nested sampling.

Very small differences (e.g. 0.05 dex in mass) are not reported, even if the quoted errors are smaller.

**Agreement does not show that the model is right.** All samplers use the same likelihood, templates, and priors, so
they share any error in those. The report therefore also lists the bands that are more than 3 sigma from the model in
the nested sampling runs. These may point to missing emission lines, wrong photometry or redshift, or templates that do
not suit the object.


From Python
-----------
.. code-block:: python

    from gsf.compare import run_comparison

    result = run_comparison('my_galaxy.input', idman='6115', jobs=4)
    print(result['report'])
    result['problems']   # empty if the samplers agree
