"""Reference Python version of ``new_boxes_2d`` for the kernel signature."""


def new_boxes_2d(
    tag_words: "int[:]",
    patch_word_offsets: "int[:]",
    boxes: "int[:,:]",
    levels: "int[:]",
    shapes: "int[:,:]",
    nlevels: int,
    ratios: "int[:,:]",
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
    words = np.asarray(tag_words, dtype=np.uint64)
    arrays = {}
    for level in range(nlevels):
        x, y = int(shapes[level, 0]), int(shapes[level, 1])
        arrays[level] = np.zeros((x, y), dtype=bool)
    for p in range(levels.shape[0]):
        level = int(levels[p])
        if level >= nlevels:
            continue
        x0, x1 = int(boxes[p, 0]), int(boxes[p, 1])
        y0, y1 = int(boxes[p, 2]), int(boxes[p, 3])
        nx, ny = x1 - x0, y1 - y0
        if nx <= 0 or ny <= 0:
            continue
        cw = (ny + 63) // 64
        base = int(patch_word_offsets[p])
        for i in range(nx):
            for j in range(ny):
                word = int(words[base + i * cw + (j // 64)])
                if (word >> (j % 64)) & 1:
                    arrays[level][x0 + i, y0 + j] = True
    active = [level for level, values in arrays.items() if values.any()]
    top = max(active) + 1 if active else 0
    counts_out[0] = top
    if top == 0:
        return
    periodic = (False, False)
    grown = {}
    for level in range(top - 1, -1, -1):
        shape = tuple(int(n) for n in shapes[level])
        domain = np.ones(shape, dtype=bool)
        level_tags = arrays.get(level, np.zeros(shape, dtype=bool)).copy()
        if level + 1 in grown:
            rx, ry = int(ratios[level + 1, 0]), int(ratios[level + 1, 1])
            finer = rg._grow(grown[level + 1], nesting, periodic, outside=False)
            level_tags |= rg._coarsen(finer, (rx, ry))
        grown[level] = rg._grow(level_tags, buffer, periodic, outside=False) & domain
    covered = np.ones(tuple(int(n) for n in shapes[0]), dtype=bool)
    for level in range(top):
        shape = tuple(int(n) for n in shapes[level])
        domain = np.ones(shape, dtype=bool)
        allowed = rg._shrink(covered | ~domain, nesting, periodic) & covered
        rx, ry = int(ratios[level + 1, 0]), int(ratios[level + 1, 1])
        max_here = (
            None if max_size <= 0 else (max(1, max_size // rx), max(1, max_size // ry))
        )
        coarse = rg.cluster(grown[level], efficiency, max_here, allowed, 1)
        out_level = level + 1
        counts_out[out_level] = len(coarse)
        for k, box in enumerate(coarse):
            if k >= capacity:
                break
            boxes_out[out_level, k, 0] = box[0][0] * rx
            boxes_out[out_level, k, 1] = box[0][1] * rx
            boxes_out[out_level, k, 2] = box[1][0] * ry
            boxes_out[out_level, k, 3] = box[1][1] * ry
        if not coarse:
            break
        if level + 1 < top:
            covered = np.zeros(
                (int(shapes[level, 0]) * rx, int(shapes[level, 1]) * ry), dtype=bool
            )
            for box in coarse:
                covered[
                    box[0][0] * rx : box[0][1] * rx,
                    box[1][0] * ry : box[1][1] * ry,
                ] = True
