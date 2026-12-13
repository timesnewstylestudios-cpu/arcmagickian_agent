"""CPU-only niche specialist agents.

The default numeric backend is chosen at startup. Official PyTorch wheels
are not a dependency: they require AVX and crash on CPUs such as the
Intel Celeron N4020.
"""

__version__ = "0.20.0"

__all__ = ["__version__"]
