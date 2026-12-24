"""The quadtree_boxes_2d kernel: C++ blocks of a full rectangular 2D non-periodic quadtree."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
