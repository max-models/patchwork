"""The signature of the ``csr_cg_step`` kernel, which has no Pyccel version.

The C++ and NumPy versions are in this folder; the CUDA version is a template over the
indices' type and takes the vectors in double precision.
"""

from typing import TypeVar

I = TypeVar("I", "int32", "int64")  # noqa: E741, F821 -- Pyccel types


def csr_cg_step(
    ptr: "I[:]",
    idx: "I[:]",
    val: "float[:]",
    num_threads: int,
    z: "float[:]",
    direction: "float[:]",
    image: "float[:]",
    x: "float[:]",
    residual: "float[:]",
    sums: "float[:]",
) -> None:
    """One step of conjugate gradients from the preconditioned residual ``z``."""
    raise NotImplementedError("csr_cg_step has C++, CUDA and NumPy versions only")
