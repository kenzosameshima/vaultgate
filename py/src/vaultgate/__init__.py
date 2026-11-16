"""VaultGate: real-time face identification and authentication with tiered access control.

The Python package is the reference implementation of the image-processing
pipeline and of the access policy. Production components (the C++ vision
service and the Rust decision core) are validated against it.
"""

from importlib.metadata import version

__all__ = ["__version__"]

__version__: str = version("vaultgate")
