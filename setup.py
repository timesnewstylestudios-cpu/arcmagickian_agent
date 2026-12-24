"""Optional Cython build.

``pip install`` does not compile anything. Set ARCMAGICKIAN_BUILD_CYTHON=1
to build the extension. Do not pass -mavx or /arch:AVX: the N4020 does not
have those instructions, and a wheel built with them will crash on import.
"""

import os

from setuptools import setup


def _extensions():
    if os.environ.get("ARCMAGICKIAN_BUILD_CYTHON") != "1":
        return []
    from Cython.Build import cythonize
    from setuptools import Extension

    compile_args = []
    if os.name != "nt":
        # -O2 only. No -march=native and no -mavx.
        compile_args = ["-O2"]
    return cythonize(
        [
            Extension(
                "arcmagickian._native_speed",
                ["src/arcmagickian/_native_speed.pyx"],
                extra_compile_args=compile_args,
            ),
            Extension(
                "arcmagickian._native_sigil",
                ["src/arcmagickian/_native_sigil.pyx"],
                extra_compile_args=compile_args,
            ),
        ],
        compiler_directives={"language_level": "3"},
    )


setup(ext_modules=_extensions())
