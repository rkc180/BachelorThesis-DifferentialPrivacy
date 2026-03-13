from setuptools import setup
from Cython.Build import cythonize
import numpy as np

setup(
    ext_modules = cythonize("*.pyx", build_dir="build"),
    include_dirs=[np.get_include()]
)

# python setup.py build_ext --inplace