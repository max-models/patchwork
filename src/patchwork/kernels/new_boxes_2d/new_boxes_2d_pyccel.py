"""Reference Python version of ``new_boxes_2d`` for the kernel signature."""


def new_boxes_2d(
    tags: "bool[:]",
    tag_offsets: "int[:]",
    shapes: "int[:,:]",
    nlevels: int,
    ratio: int,
    efficiency: float,
    buffer: int,
    nesting: int,
    max_size: int,
    boxes_out: "int[:,:,:]",
    counts_out: "int[:]",
    capacity: int,
) -> None:
    """Compute the boxes of the refined levels; see ``new_boxes_2d_cpp.cpp``."""
    import numpy as np

    from patchwork.mesh import regrid as rg

    counts_out[:] = 0
    arrays = {}
    for level in range(nlevels):
        x, y = int(shapes[level, 0]), int(shapes[level, 1])
        base = int(tag_offsets[level])
        arrays[level] = tags[base : base + x * y].reshape(x, y)
    active = [level for level, values in arrays.items() if values.any()]
    top = max(active) + 1 if active else 0
    if top == 0:
        return
    periodic = (False, False)
    grown = {}
    for level in range(top - 1, -1, -1):
        shape = tuple(int(n) for n in shapes[level])
        domain = np.ones(shape, dtype=bool)
        level_tags = arrays.get(level, np.zeros(shape, dtype=bool)).copy()
        if level + 1 in grown:
            finer = rg._grow(grown[level + 1], nesting, periodic, outside=False)
            level_tags |= rg._coarsen(finer, ratio)
        grown[level] = rg._grow(level_tags, buffer, periodic, outside=False) & domain
    covered = np.ones(tuple(int(n) for n in shapes[0]), dtype=bool)
    for level in range(top):
        domain = np.ones(tuple(int(n) for n in shapes[level]), dtype=bool)
        allowed = rg._shrink(covered | ~domain, nesting, periodic) & covered
        coarse = rg.cluster(
            grown[level], efficiency, None if max_size < 0 else max_size, allowed, 1
        )
        out_level = level + 1
        counts_out[out_level] = len(coarse)
        for k, box in enumerate(coarse):
            if k >= capacity:
                break
            boxes_out[out_level, k, 0] = box[0][0] * ratio
            boxes_out[out_level, k, 1] = box[0][1] * ratio
            boxes_out[out_level, k, 2] = box[1][0] * ratio
            boxes_out[out_level, k, 3] = box[1][1] * ratio
        if not coarse:
            break
        if level + 1 < top:
            covered = np.zeros(tuple(int(n) * ratio for n in shapes[level]), dtype=bool)
            for box in coarse:
                covered[
                    box[0][0] * ratio : box[0][1] * ratio,
                    box[1][0] * ratio : box[1][1] * ratio,
                ] = True
