from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

extensions = [
    Extension(
        "*",                    # compile all .pyx modules
        ["*.pyx"],
        include_dirs=[np.get_include()],
        language="c++",
        # The snapped sampler uses +/-inf as explicit tail sentinels,
        # so fast-math is unsafe here because it may optimize away
        # finite/infinite distinctions.
        extra_compile_args=["-O3", "-march=native"],
    )
]

setup(
    name="sampling",
    packages=["sampling"],
    package_dir={"sampling": "."},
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
