"""The fast cloud-in-cell deposit kernel (3D C++ and NumPy)."""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel, points_of_charges

kernel = KERNEL_PACKAGE.from_folder(
    __name__, compile_host=no_pyccel, n_threads_from=points_of_charges
)
