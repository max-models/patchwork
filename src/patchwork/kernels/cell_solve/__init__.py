"""The cell_solve kernel: compiled BiCGStab with the structured V-cycle preconditioner."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
