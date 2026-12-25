"""Reference Python version of ``rebuild_meta_2d``."""


def rebuild_meta_2d(
    base_boxes: "int[:,:]",
    base_owners: "int[:]",
    boxes_out: "int[:,:,:]",
    counts: "int[:]",
    nlevels: int,
    size_comm: int,
    rank_me: int,
    halo_x: int,
    halo_y: int,
    boxes_patch: "int[:,:]",
    levels_patch: "int[:]",
    owners_patch: "int[:]",
    dist_boxes: "int[:,:]",
    dist_levels: "int[:]",
    dist_offsets: "int[:]",
    flat_offsets: "int[:]",
    chunks: "int[:]",
    starts: "int[:]",
    cell_counts: "int[:]",
    npatches: int,
) -> None:
    """Place patches and fill the storage metadata; see ``rebuild_meta_2d_cpp.cpp``."""
    loads = [0.0] * int(size_comm)
    cells_of = [0] * int(size_comm)
    boxes = []
    levels = []
    owners = []
    for p in range(int(base_boxes.shape[0])):
        row = [int(base_boxes[p, k]) for k in range(4)]
        owner = int(base_owners[p])
        cells = (row[1] - row[0]) * (row[3] - row[2])
        boxes.append(row)
        levels.append(0)
        owners.append(owner)
        loads[owner] += float(cells)
        cells_of[owner] += cells
    top = int(counts[0])
    for level in range(1, min(top, int(nlevels)) + 1):
        cnt = int(counts[level])
        if cnt <= 0:
            continue
        rows = [[int(boxes_out[level, j, k]) for k in range(4)] for j in range(cnt)]
        order = sorted(
            range(cnt),
            key=lambda j: -(rows[j][1] - rows[j][0]) * (rows[j][3] - rows[j][2]),
        )
        rank_of = [0] * cnt
        for j in order:
            cells = (rows[j][1] - rows[j][0]) * (rows[j][3] - rows[j][2])
            owner = min(range(int(size_comm)), key=lambda r: (loads[r], r))
            loads[owner] += float(cells)
            cells_of[owner] += cells
            rank_of[j] = owner
        for j in range(cnt):
            boxes.append(rows[j])
            levels.append(level)
            owners.append(rank_of[j])
    n = len(boxes)
    for p in range(n):
        for k in range(4):
            boxes_patch[p, k] = boxes[p][k]
        levels_patch[p] = levels[p]
        owners_patch[p] = owners[p]
    for p in range(int(npatches)):
        flat_offsets[p] = -1
    for r in range(int(size_comm)):
        chunks[r] = 0
        starts[r] = 0
        cell_counts[r] = cells_of[r]
    pos = 0
    cursor = 0
    for r in range(int(size_comm)):
        begin = cursor
        local_running = 0
        for p in range(n):
            if owners[p] != r:
                continue
            row = boxes[p]
            for k in range(4):
                dist_boxes[pos, k] = row[k]
            dist_levels[pos] = levels[p]
            nx = row[1] - row[0]
            ny = row[3] - row[2]
            size = (nx + 2 * int(halo_x)) * (ny + 2 * int(halo_y))
            dist_offsets[pos] = cursor
            cursor += size
            if r == int(rank_me):
                flat_offsets[p] = local_running
                local_running += size
            pos += 1
        chunks[r] = cursor - begin
    running = 0
    for r in range(int(size_comm)):
        starts[r] = running
        running += chunks[r]
