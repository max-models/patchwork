"""Tag 2D cell-centered patches where the field changes by more than a threshold."""


def gradient_tags_2d(
    data: "float[:]",
    boxes: "int[:,:]",
    levels: "int[:]",
    offsets: "int[:]",
    halo_x: int,
    halo_y: int,
    threshold: float,
    tags: "bool[:]",
    tag_offsets: "int[:]",
    tag_shapes: "int[:,:]",
) -> None:
    """Write ``True`` in ``tags`` at the cells whose neighbour difference exceeds ``threshold``."""
    for p in range(levels.shape[0]):
        level = int(levels[p])
        x0, x1, y0, y1 = (
            int(boxes[p, 0]),
            int(boxes[p, 1]),
            int(boxes[p, 2]),
            int(boxes[p, 3]),
        )
        nx, ny = x1 - x0, y1 - y0
        stride = ny + 2 * halo_y
        start = int(offsets[p]) + halo_x * stride + halo_y
        _sx, sy = int(tag_shapes[level, 0]), int(tag_shapes[level, 1])
        base = int(tag_offsets[level])
        for i in range(nx):
            for j in range(ny):
                v = data[start + i * stride + j]
                change = 0.0
                nan = False
                if i > 0:
                    d = abs(v - data[start + (i - 1) * stride + j])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if i + 1 < nx:
                    d = abs(v - data[start + (i + 1) * stride + j])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if j > 0:
                    d = abs(v - data[start + i * stride + j - 1])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if j + 1 < ny:
                    d = abs(v - data[start + i * stride + j + 1])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if not nan and change > threshold:
                    tags[base + (x0 + i) * sy + (y0 + j)] = True
