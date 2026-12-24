"""Reference Python version of ``pack_tags_2d``."""


def pack_tags_2d(
    tags: "bool[:]",
    tag_offsets: "int[:]",
    tag_shapes: "int[:,:]",
    boxes: "int[:,:]",
    levels: "int[:]",
    patch_word_offsets: "int[:]",
    words: "int[:]",
    npatches: int,
) -> None:
    """Pack the boolean patch tags into compact words; see ``pack_tags_2d_cpp.cpp``."""
    for p in range(int(npatches)):
        level = int(levels[p])
        x0, x1 = int(boxes[p, 0]), int(boxes[p, 1])
        y0, y1 = int(boxes[p, 2]), int(boxes[p, 3])
        nx, ny = x1 - x0, y1 - y0
        if nx <= 0 or ny <= 0:
            continue
        cw = (ny + 63) // 64
        wbase = int(patch_word_offsets[p])
        for k in range(nx * cw):
            words[wbase + k] = 0
        sy = int(tag_shapes[level, 1])
        tbase = int(tag_offsets[level])
        for i in range(nx):
            row = tbase + (x0 + i) * sy + y0
            for j in range(ny):
                if tags[row + j]:
                    bit = 1 << (j % 64)
                    if j % 64 == 63:
                        bit = -9223372036854775808
                    words[wbase + i * cw + (j // 64)] = (
                        words[wbase + i * cw + (j // 64)] | bit
                    )
