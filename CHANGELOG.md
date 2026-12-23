# Changelog

All notable changes to this project will be documented in this file.

## v2.4.0 - 2026-12-24

- New command `gsf-compare`: fits one object with nested sampling (twice), ZEUS, and EMCEE, and reports whether they
  agree, with a table, a figure, and the bands that the model does not fit. Also `gsf.compare.run_comparison`. Fits
  give the same results as in v2.3.2.

## v2.3.2 - 2026-12-24

Fixes emission lines in resampled templates. **Changed results:** mostly fits with `ADD_NEBULAE 1` and `--delwave` of a
few Angstrom or more (the default of `run_gsf.py` is 20).

- Fixed: emission lines in templates resampled with `delwave` (20 Angstrom by default in `run_gsf.py`)
  had wrong fluxes: the nearest template pixel was taken, which skipped narrow lines or stretched them to the full
  step. The templates are now averaged over each step (`gsf.function.resample_mean`). Refit objects that were fitted
  with `ADD_NEBULAE 1`, unless `--delwave` was about 1.
- With coarse steps, a strong line on the edge of a filter is still uncertain: use a smaller `--delwave` for medium and
  narrow bands.
- README figure: refreshed with the bundled example.

## v2.3.1 - 2026-12-24

Fixes the upper limits of non-detections. **Changed results:** fits with non-detections and `SNLIM` other than 1.
With `SNLIM 1` (the default), the posterior is the same as in v2.3.0.

### Upper limits
- Fixed: with `SNLIM` above 1, the limits of non-detections were too strict. The likelihood used sigma/`SNLIM` both as
  the limit and as the error; it now uses the limit `SNLIM` x sigma with the measured error. Filters in `SKIPFILT` are
  limited at their measured flux for any `SNLIM`, as documented.
- Fixed: chi2/nu, `CHI2_ND`, `LNLIKE`, and `BIC` contained a constant that depended on the flux units when there were
  non-detections. The upper-limit term is now a probability, close to 0 for a model well below the limits. Values of
  chi2/nu, BIC, and the evidence (lnZ) should not be compared with those of earlier versions.

### Figures
- The residual panel of the SED figure shows the upper limits, at the same level as the SED panel.

## v2.3.0 - 2026-12-23

Faster fits, and more reliable masses, ages, and star-formation rates. **Changed results:** the walkers of `EMCEE` and
`ZEUS` start from many fits instead of one, and nested sampling takes more steps. Where the photometry allows young and
old solutions, medians can change (by ~0.3 dex in stellar mass for some z>5 galaxies) and errors are often larger.

### Sampling
- `EMCEE` and `ZEUS`: the walkers are shared among the good fits (within 5 in ln P of the best) out of 32 that begin
  at random parameters. Before, all walkers started around one initial fit and often stayed near it, also when a
  better solution existed, with errors that were too small. `INIT_NSTART` sets the number of fits; 1 starts all
  walkers from the initial fit. Adds ~10 s per object for photometry at a fixed redshift.
- Fixed: with nebular, dust, or redshift parameters free, the initial fit was refined with them, but the ages, dust, and
  metallicity were then set back to their earlier values, so that the walkers could start from a very poor model.
- A warning when the walkers of `EMCEE` or `ZEUS` stay in different parts of the parameter space (R-hat).
- Nested sampling: new live points are drawn with 30 random slices (`NEST_SAMPLE rslice`; `NEST_STEPS`) instead of
  dynesty's default random walks, which gave different posteriors and lnZ in repeated runs. It needs ~6x more
  likelihood calls. The default of `NEST_MAXCALL` is 20000 x `NMC` (was 5000).
- `tools/check_fits.py` (in the repository) repeats a fit from several starting points, or with two versions of gsf.

### Speed
- Optional C++ module (`gsf._native`, source in `src/native.cpp`) for the broadband fluxes at a new redshift and the
  IGM transmission of Inoue et al. (2014). With a free redshift, a likelihood call takes 5-6x less time than with the
  Python code (0.33-0.37 ms instead of 1.7-2.3 ms on a 16-band object with nebular emission), and the model is
  integrated exactly at each redshift instead of being interpolated between redshift nodes. Fits at a fixed redshift
  take the same time as before. Without a C++ compiler, gsf installs and runs with its Python code;
  `GSF_NATIVE=0` selects that code too.
- Broadband fluxes with steep dust curves (e.g. SMC, or any filter in the rest-frame UV) use the fast series in Av
  too: a filter over which the dust curve changes too much for one series is split into sub-bands, instead of being
  integrated pixel by pixel at every likelihood call. The matrices of a new redshift are also made faster.
  Results are unchanged (same chains for the same random seed). On a 16-band object with nebular emission, a
  likelihood call takes 1.8x less time at fixed redshift, and 1.4-1.5x less while sampling the redshift.

### Packaging
- Wheels are now made per platform (Linux and macOS, Python 3.13 and 3.14), with the C++ module.
- On PyPI as `gsf-sed` (`pip install gsf-sed`); the import name stays `gsf`. The name `gsf` on PyPI belongs to an
  unrelated project. Publishing to PyPI runs again when a GitHub release is published.

### Filters and data files
- Nothing needs to be set to find gsf's data files: they are installed with it (the `GSF` environment variable
  and `CONFIG` still work, but are no longer needed or documented as a setup step).
- `DIR_FILT` (previously ignored) is a folder with your own filter curves (`<ID>.fil`): gsf looks there first and
  takes every other filter from its own set, so the folder needs only the curves you add or replace. Before,
  adding a filter meant copying the whole `config/` folder and pointing `GSF` or `CONFIG` at it.
- A missing filter curve gives an error that names the file and says to put it in `DIR_FILT`.

## v2.2.0 - 2026-12-15

Fits are fast again (the photometry model of v2.1.1, without its cost), figures are made 2x faster with half
the memory, each object has one output file, the figures are redrawn, and the command line is quiet.
**Changed outputs:** results are now in `gsf_<ID>.asdf` only (see "One output file per object"); scripts that
read `gsf_params_<ID>.fits` or `gsf_chain_<ID>.cpkl` can use `gsf.output.read_params` / `read_chain`, which
also read the files of earlier versions.

### One output file per object
- All results are written to `gsf_<ID>.asdf`, in sections: `params` (formerly `gsf_params_<ID>.fits` and
  `.asdf`), `chain` (formerly `gsf_chain_<ID>.cpkl`; now plain arrays, one per parameter, instead of a pickle),
  `zprob` (formerly `zprob_<ID>.txt`), and `primary_params`, `sfh`, `sed` as before. With the four figures,
  that is five files per object instead of nine.
- A new fit replaces `params`, `chain` and `zprob`, and removes the sections made from the earlier chain
  (`primary_params`, `sfh`, `sed`) until the plotting step writes them again.
- `gsf.output.read_params` and `read_chain` read the results (also the separate files of earlier versions);
  `read_params` gives the layout of the former FITS file (`[0].header[key]`, `[1].data[column]`).
  Step 3 (figures only) works with outputs of earlier versions.

### Initial fit
- A global minimizer (`FNELD differential_evolution`, `basinhopping`, `ampgo`, `shgo`, `dual_annealing`,
  `brute`) runs once, with metallicity free, instead of once per metallicity of the grid: it ignores the
  starting values and already searches all metallicities. `INIT_ZLOOP 1` restores one run per metallicity
  (best of them kept). Local minimizers (Powell, Nelder-Mead, leastsq) still start from each metallicity.
- The progress bar of lmfit's emcee in the preliminary redshift fit is no longer printed.

### Speed
The model of v2.1.1 (IGM and dust averaged over each filter) integrated the full-resolution spectrum over
every filter at each likelihood call, which made fits 10-40x slower than in v2.1.0. The same model is now
computed much faster:
- With a fixed redshift (the initial fit at each metallicity, `F_ZMC 0`, and between redshift steps of a
  minimizer), the broadband fluxes come from small precomputed matrices: the dust curve is expanded in a
  series in Av around each filter, cut at a relative accuracy of 1e-14, so the result equals the direct
  integration. A likelihood call takes about the same time as in v2.1.0.
- While emcee/zeus sample the redshift, the broadband fluxes are interpolated between redshift nodes
  0.001 apart, made where the walkers go; relative difference from the direct integration ~1e-5 or less
  (posteriors unchanged within sampling noise). `_ModelProjection.ZTAB_DZ = None` turns this off.
- Template sums use one matrix product over contiguous columns; dust curves are computed once per wavelength
  grid; the IGM is evaluated only blueward of Lyman alpha.
- On the bundled example (1000 steps, redshift free), a fit takes 29 s, compared with 199 s with v2.1.1 and
  36 s with v2.1.0. Per likelihood call at fixed redshift: 0.08 ms (v2.1.1: 4.4 ms; v2.1.0: 0.05 ms).
- The initial fit prints one line per metallicity (chi2/nu and time), so a long grid no longer looks stalled.
- Figures (step 3) are made 2-2.5x faster with less than half the memory, with the same results: the
  IGM x dust factor is computed once per posterior sample instead of once per template; dust curves no longer
  underflow (they are taken from A_lambda), which had made them be recomputed at every call; the per-age model
  spectra of every sample (samples x wavelengths x ages; 1.5 GB for the example) are kept only for
  `f_fancyplot`; percentiles are computed in one pass; the rest-frame quantities per sample (UV luminosity and
  slope, UVJ) use only the wavelength range they need; the classic figures are no longer drawn to file when the
  summary figures replace them; and the output file is read one section at a time.
  Bundled example: 22 s and 2.8 GB to 10 s and 1.3 GB (30 s to 12 s with nebular emission).

### Command-line output
- A run prints about twenty short lines: the gsf version, input file and target, one line per stage
  (templates, initial fit, redshift, sampling, timing) and where the results went. Details that used to
  fill the screen (banners, per-template parameters, lmfit reports, the full keyword dictionary,
  per-filter line-flux warnings, emcee's autocorrelation notice in the preliminary redshift fit) now go to
  the log file and to the console only with `verbose=True`.
- INFO messages print without a prefix; warnings and errors print as `WARNING: ...` / `ERROR: ...`,
  colored only on a terminal. The log file keeps timestamps, levels, module names and source lines.
- All modules log through one `gsf` logger, so their messages share the console and log-file handlers.
- Progress bars redraw in place and only on a terminal; in a redirected log they print one line when done.
  emcee shows its progress bar only on a terminal. `tqdm` is now a dependency.
- No "Welcome to gsf" message on import. Fatal errors are logged and exit with status 1.

### Plots
- New default figures, drawn by the new module `gsf.plot_summary` from `gsf_<ID>.asdf` (same file names as before):
  - SED (`gsf_spec_<ID>.png`): flux density in µJy on log axes with AB magnitudes on the right and rest-frame
    wavelength on top; the posterior model (median and 16–84%), the model without dust, the model in each band,
    upper limits as arrows, grey filter curves, a residual panel in units of sigma, and the key parameters
    with uncertainties in the header.
  - SFH (`gsf_sfh_<ID>.png`): SFR per age bin and stellar mass against lookback time, with a redshift axis
    and the time before the Big Bang greyed out; a metallicity panel when metallicity varies between bins.
  - Corner (`gsf_corner_<ID>.png`): readable parameter names (e.g. log A at 0.3 Gyr), 1 and 2σ filled
    contours, the median and 16–84% range above each histogram.
  - Chain (`gsf_chain_<ID>.png`): walker traces with the median across walkers and the burn-in shaded.
  - The figures can be redrawn without refitting, e.g. `plot_sed_summary('output/gsf_43114.asdf')`.
    `run_gsf_all(..., plot_style='classic')` keeps the figures of gsf 2.1.
- Figures look the same on Linux, macOS and Windows: text and math labels both use STIX, which ships with
  matplotlib. Before, the font family was spelled `StixGeneral` and math used DejaVu Sans, so labels
  mixed two typefaces and `Å` was drawn as `A` on systems without the font installed under that name.
- SED and SFH figures are saved with a tight bounding box, so axis labels are no longer cut off.
- No empty legend boxes when nothing in the panel is labelled.

## v2.1.1 - 2026-12-15

A more accurate model for broadband photometry (IGM and dust averaged over each filter, accurate filter
integrals, continuous in redshift), nested sampling with the same likelihood as emcee, the goodness of fit of
the posterior in the output header, many bug fixes, and installation without `GSF`. Fit results change: see
"Changed" and "Fixed".

### Nested sampling
- `MC_SAMP NEST` now uses the same model and likelihood as emcee. Before, it left out the nebular and AGN
  templates, `xhi`, every prior, `USE_UPLIM` and `SNLIM`, and treated spectral pixels as upper limits.
- Priors with an inverse CDF (parameter bounds, redshift prior, `AVPRIOR_SIGMA`) go into dynesty's prior
  transform; the SFH and nebular priors stay in the likelihood.
- No iteration limit; the run stops at `DLOGZ` (default 0.1) or `NEST_MAXCALL` likelihood calls.
  Random-walk sampling by default (`NEST_SAMPLE`). Parallel with `NCPU` > 1. `NEST_SEED` for reproducibility.
- The log-evidence is written to the `gsf_params` header and the chain file (`LOGZ`, `LOGZERR`, `NLIVE`, `NCALL`).

### Changed
- Broadband models are now the average over each filter of the full-resolution model spectrum, with IGM
  absorption and dust attenuation applied in the rest frame, at the redshift of each sample (the weighting of
  `filconv`, see below, so that at `ZMC` the model equals the broadband templates and it is continuous in
  redshift). Before, IGM and dust were evaluated at the filter centre,
  which is wrong for a filter that covers the Lyman break, and redshift was handled by three approximations
  (none at `ZMC`, a nearest-neighbour shift within 0.1, `filconv` beyond), so the likelihood jumped at
  `ZMC` +- 0.1 and the shift within 0.1 went in the wrong direction for spectra.
- `filconv` (broadband templates, plots) and `filconv_fast` (rest-frame colours) integrate on a fine grid for
  each filter with the spectrum interpolated linearly (new helpers `filter_grid` and `band_average`, also used
  by the fit). They summed over the spectral pixels inside the filter with the filter curve taken at the
  nearest point, which on coarse templates was off by up to 10% in the rest-frame far-UV (example, `--delwave
  20`; now 0.14% against a fine-grid integral). A filter narrower than a spectral pixel now gets the
  interpolated flux instead of 0. `filconv` no longer resamples the cached filter curves.
- Spectral pixels are taken from the templates at their rest-frame wavelength (linear interpolation).
- With free redshift, the model flux is scaled by (1+z)/D_L^2 from `ZMC` to the redshift of each sample, so
  that the amplitudes are masses at that redshift, as in the templates. Before, the amplitudes absorbed the
  change in distance (a few percent for dz ~ 0.03 at z ~ 2), and the plots, made with templates remade at the
  best-fit redshift, showed a model brighter than the fit by that factor.
- `get_template` returns the data wavelengths (spectral pixels and filter centres) rather than shifted ones.
  `deltaz_lim` and `nprec` are kept as arguments but are no longer used.
- The same code is shared by `Func` and `Func_tau`, including `get_template_single` (used for the plots), which
  now also takes the broadband fluxes from the full-resolution spectrum at the given redshift.

### Fixed
- chi2, reduced chi2, BIC and AIC printed by the plotting step (`show_chi2`) divided by sigma instead of
  sigma^2, so they depended on flux units.
- Upper limits: when the model exceeded a limit by about 6 sigma or more, the term was dropped (`erf` reached
  -1), so a model far above a limit scored better than one slightly above. Now computed with `log_ndtr`. The
  first broadband filter was left out of the upper-limit mask.
- emcee early stop accepted a 1000% change in the autocorrelation time (`nconverge`); now 1%.
- `get_shuffle` started most walkers exactly at the best fit.
- `get_ews` did not subtract the continuum; `get_logU` was 2 dex off (c in m/s with cm).
- `save_files_sfh` and `plot_sfh_tau`: wrong time bins, ineffective age mask, partial normalisation, and the
  mass panel plotting the SFR.
- Crashes: `Zini` as an array, `zman` without its range, more than three spectra, `delwave=0` with FIR dust or
  the AGN power law, plots with FIR dust or without photometry, `get_sed_plot` defaults, `sim_spec` on
  NumPy >= 2.5, `quick_fit` followed by `main`, `TDUSTMIN == TDUSTMAX`, `example/run_fit_mp.py`.
- Batch runs: one figure per SFH plot, figures and FITS/ASDF files closed, no duplicate log handlers.
  Broadband rows are numbered from `NRbb_lim`.
- Logs go to `<rootPath>/logs` (`./logs` in the run directory) instead of always `/tmp/logs`.
- With free redshift and plotting in the same run (`fplt` 1), the plots used the templates of the fit (at the
  input `ZMC`) as if they were at the best-fit redshift, because templates were not remade once made in the
  session. They are now remade whenever the redshift differs (`MB.ztemplate_z`).

### Added
- The header of `gsf_params_<ID>` gives the goodness of fit of the posterior-median model, with the likelihood
  of the fit: `CHI2` (detections), `CHI2_ND` (non-detections), `NDET`, `NND`, `DOF`, `CHI2NU`, `LNLIKE` and
  `BIC`. `CHI2` and `CHI2NU` used to be those of the initial least-squares fit (now `CHI2_INI`, `CHI2NU_INI`),
  and `BIC` was -99. The likelihood terms are computed by one function (`Post._like_terms`), shared by
  `lnprob_emcee` and `Post.goodness_of_fit`.
- `IGM_MODEL`: `INOUE` (Inoue et al. 2014; default) or `DIJKSTRA` (Dijkstra 2014). The neutral fraction
  (`XHIFIX`, `F_XHI`) enters only the Dijkstra model, as in the references; with the Inoue model those keys
  are now ignored with a warning (before, `F_XHI 1` added a parameter that the model did not use).

- `TAU_SSP` is now an accepted keyword (it was read by the SFH plot but reported as unknown).

### Documentation
- `parameters.rst`: an alphabetical index of all configuration keywords, `IGM_MODEL`, `TAU_SSP`, the file
  format, and a pointer to the command-line options. A test checks that every accepted keyword is documented; `docs/make_keyword_index.py` rebuilds the index.
- `templates.rst`, `redshift_fitting.rst`: how the model is projected onto filters and spectra.
- API reference lists all test modules. `example/get_configfile.py` writes `IGM_MODEL`.

### Removed
- Unused lines in the Dijkstra, Mason & Gronke and Madau IGM functions.

### Packaging
- The data files in `config/` (filters, IGM coefficients, NIRSpec dispersion files, `config.yaml`) are
  installed with the package, so a regular `pip install .` works without setting `GSF`. `GSF` still takes
  precedence when it points to a directory with `config/`. The lookup is in `gsf.paths.get_config_dir()`.
- `requirements.txt` lists the same runtime dependencies as `pyproject.toml` (a test checks this). It no
  longer installs gsf from GitHub, and no longer includes pytest, sphinx_automodapi or numdifftools.
- Removed `cibuildwheel` and `gitpython` from the build requirements.
- Removed `gsf/minimizer.py`, an unused copy of lmfit's minimizer (broken on NumPy 2).
- Docs: `sphinx_rtd_theme` is no longer loaded as an extension, so the alabaster fallback works.
- CI builds the wheel and runs a smoke test of the installed package without `GSF`.
- Example input: removed `DIR_FILT`, which is ignored.

## v2.1.0 - 2026-12-14

Python 3.13 / NumPy 2.x support, bug fixes, and speed-ups.

### Compatibility
- Requires Python >= 3.13. Fixed failures under NumPy >= 2.5, where a 1-element array can no longer be
  cast to a scalar (catalog lookup in `load_data`, redshift lookup, SFR(UV) in `write_files_sed`).
- Fixed invalid escape sequences in plot labels (SyntaxWarning on Python >= 3.12).
- Replaced `scipy.integrate.cumtrapz` (removed in SciPy 1.14); specutils < 2.0 is still supported.
- Restored the runtime dependency list in `pyproject.toml` (it was commented out, so `pip install gsf`
  installed no dependencies); test/docs/nested-sampling extras are now optional.
- `gsf.__version__` no longer shadows the `gsf.version` module, and `__version_commit__` holds the git hash.
- `ZGAL` in input files is accepted as a deprecated alias of `ZMC` (the bundled example now uses `ZMC`).
- If `$GSF` is not set, the repository directory is used instead of raising a `NameError`.

### Bug fixes
- MCMC: burn-in was discarded up to three times (in `get_chain`, again in `main`, and in `write_param`),
  which wasted most samples and could leave an empty chain (e.g. NWALK=20, NMC=1000).
- MCMC: when the convergence check stopped early, only 2% (not 50%) was burnt in.
- `zmc` bounds now respect `ZMCMIN`/`ZMCMAX` (they were always reset to [0, 15]).
- IGM (Inoue+14): the optical depth was reused while `zmc` changed by up to 3%(1+z), so the Lyman break
  did not follow redshift during sampling. It is now exact for every redshift.
- FIR dust: the modified-blackbody templates applied the Mpc->cm conversion twice (~1e49x too faint);
  the CMB term is now subtracted rather than added.
- FIR dust: fixed crashes in `open_spec_dust_fits(orig=...)`, `write_files_sed`, and `plot_bbmodel_sed`.
- Spectra without `MORP`/`VDISP` crashed (missing key; zero-width Gaussian LSF).
- Nested sampling (`MC_SAMP NEST`) called a non-existent `Post.lnprob`, used the importance-weighted
  samples as if they were equally weighted, stopped after only NMC iterations, read the error parameter
  as `f` instead of `logf`, and modified dynesty's unit cube in place.
- Tau models (`SFH_FORM`): the log `AGE` parameter was matched against the linear age grid; library
  columns were indexed with `NPEAK` instead of the age-grid length; AGN columns had the wrong name;
  `get_template(f_agn=True)` returned the stellar model (so it was added twice); `tmp04_dust` lacked
  `return_full`; `plot_sed_tau` referenced undefined variables and corrupted line fluxes.
- `get_leastsq` always reported Zbest = 0.
- `realtau_*` in the z=0 templates stored stellar masses instead of age-bin widths.
- `check_redshift` parsed chi2 from `fit_report` text; it now uses `out.chisqr`/`out.redchi`.
- `get_template` no longer modifies the template library's wavelength column in place.
- `write_param` wrote the nebular posterior (`Aneb`, `logU`) into the AGN columns (`Aagn`, `AGNTAU`).
- A user-supplied `DELAGNTAU` was ignored (replaced by 1.0).
- `NORDER_SFH_PRIOR` in the input file had no effect (the SFH prior was enabled only through `run_gsf_all`).
- Likelihood: photometric non-detections with positive flux were counted twice, as detections and as
  upper limits; they now enter only the upper-limit term (when `USE_UPLIM` is 1). This changes results for
  faint sources.
- `FNELD 0`/`2` (Powell/leastsq) were read as strings and silently ran Nelder-Mead.
- `F_MDYN 1` (not implemented) crashed during sampling; it is now ignored with a warning.
- `CAT_BB_IND` and `EAZY_PZ` are now recognized input keywords (no spurious warning).
- `f_plot_resid=True`, `self.dict_model += {...}`, `fplt=6`, NWALK < 2*ndim (now raised automatically),
  a corner plot of a chain without spread, and several debugging leftovers (`hoge`, `error`) that raised
  `NameError` now behave sensibly.

### Known limitations (unchanged behaviour, now warned about)
- With `ADD_AGN`, the default AGN model is a power law, f ~ lambda^AGNTAU, while the default AGNTAU range
  (5 to 15) corresponds to FSPS optical depths. A warning is issued; set `AGNTAUMIN`/`AGNTAUMAX` to slopes.
- Nested sampling stops at 20 x NMC iterations or 2000 x NMC likelihood calls; a warning is issued if
  this happens before `dlogz` is reached (likely for very high S/N photometry).

### Performance
- Likelihood: data kept as plain ndarrays (astropy `Column` overhead), no `interp1d` construction per
  call, cached Calzetti curve on a fixed grid, IGM evaluated only blueward of Lyman alpha and vectorized,
  cached parameter bounds and data masks.
- Plotting/post-processing: faster `filconv` and percentile computation; the 10-step dummy emcee run used
  only to build a result structure was removed.
- Measured on the bundled example (NMC=1000, NWALK=50): MCMC 12.9 s -> 11.0 s with z free (while the IGM
  is now exact), 6.8 s -> 5.0 s with z fixed; end-to-end 10-18% faster.
- `NCPU` (> 1) now runs the emcee/zeus samplers on a process pool (`fork` start method). This helps when
  the likelihood is expensive (e.g. long spectra); for broadband-only fits serial is usually faster.

## v2.0.0 - 2025-12-31

Changelog (auto-generated):

- Update Sphinx configuration (`docs/conf.py`): add project path, enable Napoleon, support RTD theme if available, and mock heavy imports for clean autodoc builds.
- Add module-level docstring to `gsf/__init__.py` to improve autodoc output.
- Fix and simplify class and function docstrings in `gsf/fitting.py` and `gsf/minimizer.py` for Sphinx/Napoleon compatibility (removed unsupported scipydoc roles).
- Install and use Sphinx extensions in the venv during doc builds, and rebuild HTML into `docs/_build/html`.
- Remove `__pycache__` compiled files and commit cleanup.

Notes:
- Documentation HTML was built locally into `docs/_build/html` and is available in the repository `release_assets/gsf-docs-v2.0.0.zip`.
- Remaining doc build warnings are informational (some import-time side effects); heavy imports are mocked to avoid full runtime dependency installation during docs builds.
