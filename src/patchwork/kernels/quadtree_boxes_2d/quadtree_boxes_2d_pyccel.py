"""Reference signature of the ``quadtree_boxes_2d`` C++ kernel (the C++ version is used)."""


def quadtree_boxes_2d(
    tags: "bool[:]",
    tag_offsets: "int[:]",
    shapes: "int[:,:]",
    nlevels: int,
    block_size: int,
    buffer: int,
    nesting: int,
    boxes_out: "int[:,:,:]",
    counts_out: "int[:]",
    capacity: int,
) -> None:
    """See ``quadtree_boxes_2d_cpp.cpp``; the Python fallback is `_quadtree_boxes_2d_full`."""
    raise NotImplementedError
