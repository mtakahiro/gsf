'''Builds the optional C++ module (gsf._native); everything else is in pyproject.toml.

Without a C++ compiler the installation still succeeds, and gsf uses its Python code.
'''
import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(ext_modules=[
    Pybind11Extension('gsf._native', ['src/native.cpp'], cxx_std=17, optional=True,
                      extra_compile_args=[] if sys.platform == 'win32' else ['-O3']),
])
