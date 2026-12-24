"""Fast estimates of the flat halo/restriction row capacities and base strides."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
