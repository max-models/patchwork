"""The torus_points kernel: the torus over the poloidal plane and back, in C++, CUDA and NumPy.

``kernel(points, values, to_plane)`` takes ``(R, Z, phi)`` in the rows of ``points`` to
``(x, y, z)`` in those of ``values``, or with ``to_plane`` the other way, ``phi`` in
``[0, 2 pi)``.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[0].shape[1]),
)
