# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys

# Ensure the project root is on sys.path so autodoc can import the package
sys.path.insert(0, os.path.abspath('..'))
try:
    import sphinx_rtd_theme
except Exception:
    sphinx_rtd_theme = None


# -- Project information -----------------------------------------------------

project = 'gsf'
copyright = '2017-2026, Takahiro Morishita'
author = 'Takahiro Morishita'

# The full version, from the git tags (as for the package itself).
try:
    from setuptools_scm import get_version
    release = get_version(root='..', relative_to=__file__)
except Exception:
    release = 'dev'
version = release.split('+')[0]

master_doc = 'index'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    "sphinx_rtd_theme",
    "sphinx_automodapi.automodapi",
    'sphinx.ext.coverage',
    'sphinx.ext.autosectionlabel',
    'myst_parser',
]
# Prefer the RTD theme if available
html_theme = "sphinx_rtd_theme" if sphinx_rtd_theme is not None else "alabaster"

# The runtime dependencies are installed for the docs build (docs/requirements.txt).
# Only python-fsps (needs the FSPS data files) and optional samplers are mocked.
autodoc_mock_imports = [
    'fsps',
    'dynesty',
]
autosectionlabel_prefix_document = True
# Docstrings use 'Purpose'/'Parameters' headings repeatedly; do not warn about duplicate labels.
suppress_warnings = ['autosectionlabel.*', 'myst.header']

numpydoc_show_class_members = False

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
#
# source_suffix = ['.rst', '.md']
source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}


# The master toctree document.
master_doc = 'index'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
#html_theme = 'alabaster'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_css_files = ['custom.css']



'''
html_theme_options = {
    'analytics_id': 'UA-XXXXXXX-1',  #  Provided by Google in your dashboard
    'analytics_anonymize_ip': False,
    'logo_only': False,
    'display_version': True,
    'prev_next_buttons_location': 'bottom',
    'style_external_links': False,
    'vcs_pageview_mode': '',
    'style_nav_header_background': 'white',
    # Toc options
    'collapse_navigation': True,
    'sticky_navigation': True,
    'navigation_depth': 4,
    'includehidden': True,
    'titles_only': False
}
'''


# -- Options for HTMLHelp output ---------------------------------------------

# Output file base name for HTML help builder.
htmlhelp_basename = 'gsfdoc'


# -- Options for LaTeX output ------------------------------------------------

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    #
    # 'papersize': 'letterpaper',

    # The font size ('10pt', '11pt' or '12pt').
    #
    # 'pointsize': '10pt',

    # Additional stuff for the LaTeX preamble.
    #
    # 'preamble': '',

    # Latex figure (float) alignment
    #
    # 'figure_align': 'htbp',
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
#latex_documents = [
#    (master_doc, 'gsftex', 'gsf Documentation',
#     '', 'manual'),
#]


# -- Options for manual page output ------------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [
    (master_doc, 'gsf', 'gsf Documentation',
     [author], 1)
]


# -- Options for Texinfo output ----------------------------------------------

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    (master_doc, 'gsf', 'gsf Documentation',
     author, 'gsf', 'Flexible SED fitting for galaxies.',
     'Miscellaneous'),
]


# -- Extension configuration -------------------------------------------------

