"""The fast cloud-in-cell deposit kernel (3D C++)."""

from patchwork.kernels import KERNEL_PACKAGE, points_of_charges

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=points_of_charges)
