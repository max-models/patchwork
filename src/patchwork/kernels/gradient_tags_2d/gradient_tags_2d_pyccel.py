"""Tag 2D cell-centered patches where the field changes by more than a threshold."""


def gradient_tags_2d(
    data: "float[:]",
    boxes: "int[:,:]",
    levels: "int[:]",
    offsets: "int[:]",
    halo_x: int,
    halo_y: int,
    threshold: float,
    words: "int[:]",
    word_offsets: "int[:]",
    present: "int[:]",
) -> None:
    """Write compact tag bits around cells whose neighbour difference exceeds ``threshold``."""
    top = 0
    for p in range(levels.shape[0]):
        if offsets[p] < 0:
            continue
        level = int(levels[p])
        x0, x1, y0, y1 = (
            int(boxes[p, 0]),
            int(boxes[p, 1]),
            int(boxes[p, 2]),
            int(boxes[p, 3]),
        )
        nx, ny = x1 - x0, y1 - y0
        if nx <= 0 or ny <= 0:
            continue
        stride = ny + 2 * halo_y
        start = int(offsets[p]) + halo_x * stride + halo_y
        words_per_row = (ny + 63) // 64
        word_base = int(word_offsets[p])
        any_tag = False
        for i in range(nx):
            row = start + i * stride
            up = row - stride if i > 0 else row
            down = row + stride if i + 1 < nx else row
            for j in range(ny):
                v = data[row + j]
                change = 0.0
                nan = False
                if i > 0:
                    d = abs(v - data[up + j])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if i + 1 < nx:
                    d = abs(v - data[down + j])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if j > 0:
                    d = abs(v - data[row + j - 1])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if j + 1 < ny:
                    d = abs(v - data[row + j + 1])
                    if d != d:
                        nan = True
                    elif d > change:
                        change = d
                if not nan and change > threshold:
                    words[word_base + i * words_per_row + (j // 64)] |= 1 << (j % 64)
                    any_tag = True
        if any_tag and level + 1 > top:
            top = level + 1
    present[0] = top
