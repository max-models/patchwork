"""The mesh_schedules kernel: C++ and Pyccel versions with the same arguments.

``kernel(...)`` runs the C++ version, or the Pyccel version where it does not build
(see ``cunumpy.kernels.set_host_kernel_implementation`` to choose). Host only: the
schedules are built on the CPU and executed on any device.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
