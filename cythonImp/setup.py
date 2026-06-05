from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np
import sys
from pathlib import Path

if sys.platform == "win32":
    compile_args = ["/O2", "/std:c++17", "/openmp"]
    link_args = []
else:  # Linux
    compile_args = ["-O3", "-march=native", "-std=c++17", "-fopenmp"]
    link_args = ["-fopenmp"]
force_cython = "--force" in sys.argv or "-f" in sys.argv
pxd_files = [str(path) for path in Path(".").glob("*.pxd")]

extensions = [
    Extension(
        "*",                    # compile all .pyx modules
        ["*.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        depends=pxd_files,
        # The snapped sampler uses +/-inf as explicit tail sentinels,
        # so fast-math is unsafe here because it may optimize away
        # finite/infinite distinctions.
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )
]

setup(
    name="cythonImp",
    packages=["cythonImp"],
    package_dir={"cythonImp": "."},
    ext_modules=cythonize(extensions, 
                          build_dir="build",
                          force=force_cython,
                          compiler_directives={
                            "boundscheck": False,
                            "wraparound": False,
                            "cdivision": True,
                        }, 
                        annotate=True),
    
)

# python setup.py build_ext --inplace
