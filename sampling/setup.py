from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

extensions = [
    Extension(
        "*",                    # compile all .pyx modules
        ["*.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        extra_compile_args=["-O3", "-march=native", "-ffast-math"],
    )
]

setup(
    ext_modules=cythonize(extensions, 
                          build_dir="build",
                          compiler_directives={
                            "boundscheck": False,
                            "wraparound": False,
                            "cdivision": True,
                        }, 
                        annotate=True),
    
)

# python setup.py build_ext --inplace
