"""The spline_map_eval kernel: point and Jacobian of a cubic tensor-product B-spline map.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise
the C++ version, or the NumPy version if the compiler is unavailable. The first axis is
a nonperiodic cubic B-spline whose span polynomials are in ``x_spans`` (18 doubles per
span), with ``lookup`` the first span of each uniform bin over the domain; the second is
a uniform periodic cubic B-spline. ``coefficients`` holds ``nx * ny * 2`` doubles in C
order (per coefficient: physical axis 0 then axis 1). ``need_jacobian`` selects whether
the Jacobian is written; ``positions`` are ``(2, N)``, ``values`` ``(2, N)`` and
``jacobian`` ``(4, N)`` in row-major order ``J_00, J_01, J_10, J_11``.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[3].shape[1]),
)
