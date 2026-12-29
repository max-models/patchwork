"""The geometry of a field's halo exchange and restriction, as rows of point indices.

The Pyccel version (CPU) of the ``mesh_schedules`` kernel; ``mesh_schedules_cpp.cpp``
next to this file is the C++ version, with the same arguments and results, which a call
prefers. Loaded by `patchwork.kernels.mesh_schedules`; used by
`patchwork.mesh.halos.HaloExchange` and `patchwork.mesh.halos.Restriction`.

Three axes: a 1D or 2D hierarchy is passed as 3D with one cell along each missing
axis (``ndim`` says how many are real). ``levels`` and ``boxes`` ``(n, 3, 2)`` are
the patches (half-open cell boxes on their levels), ordered by level and then box as
`AMRHierarchy.patches`; ``ratios`` ``(levels, 3)`` are the cells of each level along one
of the level below, per axis (row 0 is not used); ``base_shape``, ``periodic`` and
``nodal`` (whether the field's points are nodes along an axis) are per axis. A point of a patch is numbered
by its index, in C order, in the patch's *storage box*: its own points (the cells,
with one more along the nodal axes) and ``width`` more on every side along the real
axes, as the field's storage when the patch is on one rank. The points of the field
interpolated from (``source_width``, its halo) are numbered in its own storage box.

``what & 1``: the halos of the patches (of level ``only_level``, or all if it is
negative), as patchwork's halo exchange fills them:

- ``same``: rows ``(patch, point, source patch, source point)``: the halo points that
  a patch of the same level holds (across periodic faces too; where several do, the
  last of them in order);
- ``interp_target`` ``(patch, point)``, ``interp_slots`` and ``interp_weights``: the
  other halo points in the domain of a fine patch, as a weighted sum of coarse points:
  the two coarse points per axis around each (bilinear, the weights renormalised
  over the coarse points some patch holds), or with ``quadratic`` the three per axis
  (Lagrange weights) where all of them are held. A coarse point is a *slot*;
  a column that is not used reads an available slot with weight 0;
- ``slots``: rows ``(patch, coarse patch, coarse point)``, one per coarse point a
  patch's interpolation reads (numbered per patch, in order of first use).

``what & 2``: the restriction: ``restrict_target`` rows ``(coarse patch, coarse
point, fine patch)`` for every own point of a coarse patch under a finer patch
(across periodic faces too), ``restrict_samples`` the fine points whose mean it
takes: the coinciding one along the nodal axes, the ratio of them along the others
(the first columns, as many as the product of those ratios, in C order).

``counts`` gets the number of rows of ``same``, the interpolation, ``slots`` and the
restriction. Rows beyond an output's capacity (its first extent) are counted but
not written: the caller sizes the outputs again and calls once more.
"""

import numpy as np


def _overlap(a: "int[:,:]", b: "int[:,:]", out: "int[:,:]") -> int:
    """``out`` = the boxes' common part (rows ``lo``, ``hi``); 1 if it has points."""
    found = 1
    for k in range(3):
        out[0, k] = max(a[0, k], b[0, k])
        out[1, k] = min(a[1, k], b[1, k])
        if out[0, k] >= out[1, k]:
            found = 0
    return found


def _index(box: "int[:,:]", x0: int, x1: int, x2: int) -> int:
    """The index of point ``(x0, x1, x2)`` in ``box`` (C order)."""
    return ((x0 - box[0, 0]) * (box[1, 1] - box[0, 1]) + (x1 - box[0, 1])) * (
        box[1, 2] - box[0, 2]
    ) + (x2 - box[0, 2])


def _own(boxes: "int[:,:,:]", nodal: "int[:]", p: int, out: "int[:,:]") -> None:
    """``out`` = the box of the points of patch ``p``."""
    for k in range(3):
        out[0, k] = boxes[p, k, 0]
        out[1, k] = boxes[p, k, 1] + nodal[k]


def _storage(
    boxes: "int[:,:,:]", nodal: "int[:]", ndim: int, p: int, w: int, out: "int[:,:]"
) -> None:
    """``out`` = the storage box of patch ``p`` for a halo of ``w``."""
    _own(boxes, nodal, p, out)
    for k in range(ndim):
        out[0, k] = out[0, k] - w
        out[1, k] = out[1, k] + w


def _near(
    level: int,
    box: "int[:,:]",
    level_first: "int[:]",
    bin_size: "int[:,:]",
    bin_count: "int[:,:]",
    bin_offset: "int[:]",
    bin_start: "int[:]",
    bin_members: "int[:]",
    shifts: "int[:,:,:]",
    shift_count: "int[:]",
    stamp: "int[:]",
    query: "int[:]",
    found: "int[:]",
) -> int:
    """The patches of ``level`` that may overlap ``box`` or an image of it, in order.

    Into ``found``; returns how many.
    """
    query[0] = query[0] + 1
    n = 0
    lo = np.zeros(3, dtype=np.int64)
    hi = np.zeros(3, dtype=np.int64)
    for s in range(shift_count[level]):
        empty = 0
        for k in range(3):
            lo[k] = max(0, (box[0, k] - shifts[level, s, k]) // bin_size[level, k])
            hi[k] = min(
                bin_count[level, k] - 1,
                (box[1, k] - shifts[level, s, k] - 1) // bin_size[level, k],
            )
            if lo[k] > hi[k]:
                empty = 1
        if empty == 1:
            continue
        for a in range(lo[0], hi[0] + 1):
            for c in range(lo[1], hi[1] + 1):
                for d in range(lo[2], hi[2] + 1):
                    b = (
                        bin_offset[level]
                        + (a * bin_count[level, 1] + c) * bin_count[level, 2]
                        + d
                    )
                    for j in range(bin_start[b], bin_start[b + 1]):
                        q = level_first[level] + bin_members[j]
                        if stamp[q] != query[0]:
                            stamp[q] = query[0]
                            found[n] = q
                            n = n + 1
    # insertion sort: few candidates
    for i in range(1, n):
        value = found[i]
        j = i - 1
        while j >= 0 and found[j] > value:
            found[j + 1] = found[j]
            j = j - 1
        found[j + 1] = value
    return n


def _in_domain(
    ndim: int,
    level_shape: "int[:,:]",
    base_shape: "int[:]",
    periodic: "int[:]",
    nodal: "int[:]",
    domain: "int[:]",
    whole: int,
    level: int,
    x0: int,
    x1: int,
    x2: int,
) -> int:
    """1 if point ``(x0, x1, x2)`` of ``level`` is in the domain (a node if a cell around it is)."""
    x = np.zeros(3, dtype=np.int64)
    x[0] = x0
    x[1] = x1
    x[2] = x2
    if whole == 1:
        for k in range(ndim):
            if periodic[k] == 0 and (
                x[k] < 0 or x[k] >= level_shape[level, k] + nodal[k]
            ):
                return 0
        return 1
    cell = np.zeros(3, dtype=np.int64)
    for corner in range(8):
        valid = 1
        for k in range(3):
            bit = (corner >> (2 - k)) & 1
            if bit == 1 and nodal[k] == 0:
                valid = 0
            v = x[k] - bit
            if periodic[k] == 1:
                v = v % level_shape[level, k]
            elif v < 0 or v >= level_shape[level, k]:
                valid = 0
            cell[k] = v // (level_shape[level, k] // base_shape[k]) if k < ndim else 0
        if valid == 1:
            if (
                domain[(cell[0] * base_shape[1] + cell[1]) * base_shape[2] + cell[2]]
                == 1
            ):
                return 1
    return 0


def _fill_bins(
    fill: int,
    nlevels: int,
    level_first: "int[:]",
    level_count: "int[:]",
    boxes: "int[:,:,:]",
    nodal: "int[:]",
    bin_size: "int[:,:]",
    bin_count: "int[:,:]",
    bin_offset: "int[:]",
    bin_start: "int[:]",
    bin_members: "int[:]",
    cursor: "int[:]",
) -> None:
    """Count the patches of each bin into ``bin_start[b + 1]`` (``fill`` 0), or place them (1)."""
    box = np.zeros((2, 3), dtype=np.int64)
    lo = np.zeros(3, dtype=np.int64)
    hi = np.zeros(3, dtype=np.int64)
    for level in range(nlevels):
        for m in range(level_count[level]):
            _own(boxes, nodal, level_first[level] + m, box)
            for k in range(3):
                lo[k] = max(0, box[0, k] // bin_size[level, k])
                hi[k] = min(
                    bin_count[level, k] - 1, (box[1, k] - 1) // bin_size[level, k]
                )
            for a in range(lo[0], hi[0] + 1):
                for c in range(lo[1], hi[1] + 1):
                    for d in range(lo[2], hi[2] + 1):
                        b = (
                            bin_offset[level]
                            + (a * bin_count[level, 1] + c) * bin_count[level, 2]
                            + d
                        )
                        if fill == 0:
                            bin_start[b + 1] = bin_start[b + 1] + 1
                        else:
                            bin_members[cursor[b]] = m
                            cursor[b] = cursor[b] + 1


def mesh_schedules(
    what: int,
    ndim: int,
    levels: "int[:]",
    boxes: "int[:,:,:]",
    ratios: "int[:,:]",
    base_shape: "int[:]",
    periodic: "int[:]",
    nodal: "int[:]",
    width: int,
    source_width: int,
    quadratic: int,
    only_level: int,
    counts: "int[:]",
    same: "int[:,:]",
    interp_target: "int[:,:]",
    interp_slots: "int[:,:]",
    interp_weights: "float[:,:]",
    slots: "int[:,:]",
    restrict_target: "int[:,:]",
    restrict_samples: "int[:,:]",
) -> None:
    """The rows of a field's halo exchange and restriction; see the module docstring."""
    for k in range(4):
        counts[k] = 0
    n = levels.shape[0]
    if n == 0:
        return
    top = 0
    for p in range(n):
        top = max(top, levels[p])
    nlevels = top + 1
    # the levels: their patches, shapes, bins and periodic images
    level_first = np.zeros(nlevels, dtype=np.int64)
    level_count = np.zeros(nlevels, dtype=np.int64)
    for p in range(n - 1, -1, -1):
        level_first[levels[p]] = p
        level_count[levels[p]] = level_count[levels[p]] + 1
    level_shape = np.ones((nlevels, 3), dtype=np.int64)
    bin_size = np.ones((nlevels, 3), dtype=np.int64)
    bin_count = np.ones((nlevels, 3), dtype=np.int64)
    bin_offset = np.zeros(nlevels + 1, dtype=np.int64)
    box = np.zeros((2, 3), dtype=np.int64)
    for level in range(nlevels):
        for k in range(ndim):
            level_shape[level, k] = base_shape[k]
            if level > 0:
                level_shape[level, k] = level_shape[level - 1, k] * ratios[level, k]
        for k in range(3):
            # the mean extent of the level's patches, rounded up
            extent = 0
            for m in range(level_count[level]):
                _own(boxes, nodal, level_first[level] + m, box)
                extent = extent + box[1, k] - box[0, k]
            if level_count[level] > 0:
                bin_size[level, k] = max(
                    1, (extent + level_count[level] - 1) // level_count[level]
                )
        bins = 0
        searching = 1
        while searching == 1:
            bins = 1
            for k in range(3):
                bin_count[level, k] = (
                    level_shape[level, k] + nodal[k] - 1
                ) // bin_size[level, k] + 1
                bins = bins * bin_count[level, k]
            if bins <= 4 * level_count[level] + 64:
                searching = 0
            else:
                for k in range(ndim):
                    bin_size[level, k] = 2 * bin_size[level, k]
        bin_offset[level + 1] = bin_offset[level] + bins
    bin_start = np.zeros(bin_offset[nlevels] + 1, dtype=np.int64)
    lo = np.zeros(3, dtype=np.int64)
    hi = np.zeros(3, dtype=np.int64)
    # the bins as CSR: count the patches of each bin, then place them
    members = np.zeros(1, dtype=np.int64)
    cursor = np.zeros(bin_offset[nlevels] + 1, dtype=np.int64)
    _fill_bins(
        0,
        nlevels,
        level_first,
        level_count,
        boxes,
        nodal,
        bin_size,
        bin_count,
        bin_offset,
        bin_start,
        members,
        cursor,
    )
    for b in range(bin_offset[nlevels]):
        bin_start[b + 1] = bin_start[b + 1] + bin_start[b]
        cursor[b] = bin_start[b]
    bin_members = np.zeros(max(1, bin_start[bin_offset[nlevels]]), dtype=np.int64)
    _fill_bins(
        1,
        nlevels,
        level_first,
        level_count,
        boxes,
        nodal,
        bin_size,
        bin_count,
        bin_offset,
        bin_start,
        bin_members,
        cursor,
    )
    # the periodic images of a level: shifts by up to ``periods`` periods along each axis,
    # more than one where the halo (or the coarse points the interpolation of the level
    # above looks for, ``reach`` beyond the domain) is wider than the axis
    periods = np.zeros((nlevels, 3), dtype=np.int64)
    most = 1
    for level in range(nlevels):
        images = 1
        for k in range(ndim):
            if periodic[k] == 1:
                size = level_shape[level, k]
                ratio = ratios[min(level + 1, nlevels - 1), k]
                reach = max(width, (width + ratio - 1) // ratio + 3)
                periods[level, k] = (size + nodal[k] + reach - 1) // size
                images = images * (2 * periods[level, k] + 1)
        most = max(most, images)
    shifts = np.zeros((nlevels, most, 3), dtype=np.int64)
    shift_count = np.zeros(nlevels, dtype=np.int64)
    for level in range(nlevels):
        s = 0
        for a in range(-periods[level, 0], periods[level, 0] + 1):
            for c in range(-periods[level, 1], periods[level, 1] + 1):
                for d in range(-periods[level, 2], periods[level, 2] + 1):
                    shifts[level, s, 0] = a * level_shape[level, 0]
                    shifts[level, s, 1] = c * level_shape[level, 1]
                    shifts[level, s, 2] = d * level_shape[level, 2]
                    s = s + 1
        shift_count[level] = s
    # the domain: the base cells of the level-0 patches
    domain = np.zeros(base_shape[0] * base_shape[1] * base_shape[2], dtype=np.int64)
    for m in range(level_count[0]):
        for a in range(boxes[m, 0, 0], boxes[m, 0, 1]):
            for c in range(boxes[m, 1, 0], boxes[m, 1, 1]):
                for d in range(boxes[m, 2, 0], boxes[m, 2, 1]):
                    domain[(a * base_shape[1] + c) * base_shape[2] + d] = 1
    whole = 1
    for b in range(domain.shape[0]):
        if domain[b] == 0:
            whole = 0
    stamp = np.full(n, -1, dtype=np.int64)
    query = np.zeros(1, dtype=np.int64)
    found = np.zeros(n, dtype=np.int64)
    own = np.zeros((2, 3), dtype=np.int64)
    store = np.zeros((2, 3), dtype=np.int64)
    theirs = np.zeros((2, 3), dtype=np.int64)
    their_store = np.zeros((2, 3), dtype=np.int64)
    image = np.zeros((2, 3), dtype=np.int64)
    part = np.zeros((2, 3), dtype=np.int64)
    buffer = np.zeros((2, 3), dtype=np.int64)
    y = np.zeros(3, dtype=np.int64)
    # the two bits of ``what`` (no ``&`` in a comparison: Pyccel's C drops its parentheses)
    halos = what % 2
    restriction = (what - halos) // 2
    if halos == 1:
        corners = 2**ndim
        points = 3**ndim
        columns = interp_slots.shape[1]
        largest = 1
        widest = 1
        for p in range(n):
            _storage(boxes, nodal, ndim, p, width, store)
            largest = max(
                largest,
                (store[1, 0] - store[0, 0])
                * (store[1, 1] - store[0, 1])
                * (store[1, 2] - store[0, 2]),
            )
            size = 1
            for k in range(ndim):
                ratio = ratios[levels[p], k]
                size = size * ((store[1, k] - 1) // ratio - store[0, k] // ratio + 5)
            widest = max(widest, size)
        from_patch = np.zeros(largest, dtype=np.int64)
        from_index = np.zeros(largest, dtype=np.int64)
        coarse_patch = np.zeros(widest, dtype=np.int64)
        coarse_index = np.zeros(widest, dtype=np.int64)
        slot_of = np.zeros(widest, dtype=np.int64)
        lower = np.zeros(3, dtype=np.int64)
        first = np.zeros(3, dtype=np.int64)
        fraction = np.zeros(3, dtype=float)
        lagrange = np.zeros((3, 3), dtype=float)
        digits = np.zeros(3, dtype=np.int64)
        cols = np.zeros(27, dtype=np.int64)
        weights = np.zeros(27, dtype=float)
        for p in range(n):
            level = levels[p]
            if only_level >= 0 and level != only_level:
                continue
            _own(boxes, nodal, p, own)
            _storage(boxes, nodal, ndim, p, width, store)
            for t in range(
                (store[1, 0] - store[0, 0])
                * (store[1, 1] - store[0, 1])
                * (store[1, 2] - store[0, 2])
            ):
                from_patch[t] = -1
                from_index[t] = 0
            # the patches of the level over each halo point: the last of them in order
            count = _near(
                level,
                store,
                level_first,
                bin_size,
                bin_count,
                bin_offset,
                bin_start,
                bin_members,
                shifts,
                shift_count,
                stamp,
                query,
                found,
            )
            for i in range(count):
                q = found[i]
                _own(boxes, nodal, q, theirs)
                _storage(boxes, nodal, ndim, q, width, their_store)
                for s in range(shift_count[level]):
                    if (
                        q == p
                        and shifts[level, s, 0] == 0
                        and shifts[level, s, 1] == 0
                        and shifts[level, s, 2] == 0
                    ):
                        continue
                    for k in range(3):
                        image[0, k] = theirs[0, k] + shifts[level, s, k]
                        image[1, k] = theirs[1, k] + shifts[level, s, k]
                    if _overlap(store, image, part) == 0:
                        continue
                    for a in range(part[0, 0], part[1, 0]):
                        for c in range(part[0, 1], part[1, 1]):
                            for d in range(part[0, 2], part[1, 2]):
                                t = _index(store, a, c, d)
                                from_patch[t] = q
                                from_index[t] = _index(
                                    their_store,
                                    a - shifts[level, s, 0],
                                    c - shifts[level, s, 1],
                                    d - shifts[level, s, 2],
                                )
            coarse_found = 0
            for a in range(store[0, 0], store[1, 0]):
                for c in range(store[0, 1], store[1, 1]):
                    for d in range(store[0, 2], store[1, 2]):
                        if (
                            (a >= own[0, 0] and a < own[1, 0])
                            and (c >= own[0, 1] and c < own[1, 1])
                            and (d >= own[0, 2] and d < own[1, 2])
                        ):
                            continue
                        t = _index(store, a, c, d)
                        if from_patch[t] >= 0:
                            row = counts[0]
                            counts[0] = row + 1
                            if row < same.shape[0]:
                                same[row, 0] = p
                                same[row, 1] = t
                                same[row, 2] = from_patch[t]
                                same[row, 3] = from_index[t]
                            continue
                        if level == 0:
                            continue
                        if (
                            _in_domain(
                                ndim,
                                level_shape,
                                base_shape,
                                periodic,
                                nodal,
                                domain,
                                whole,
                                level,
                                a,
                                c,
                                d,
                            )
                            == 0
                        ):
                            continue
                        if coarse_found == 0:
                            # the coarse points the interpolation may need
                            coarse_found = 1
                            for k in range(3):
                                buffer[0, k] = 0
                                buffer[1, k] = 1
                            for k in range(ndim):
                                ratio = ratios[level, k]
                                buffer[0, k] = (own[0, k] - width) // ratio - 2
                                buffer[1, k] = (own[1, k] + width - 1) // ratio + 3
                            volume = (
                                (buffer[1, 0] - buffer[0, 0])
                                * (buffer[1, 1] - buffer[0, 1])
                                * (buffer[1, 2] - buffer[0, 2])
                            )
                            for b in range(volume):
                                coarse_patch[b] = -1
                                coarse_index[b] = 0
                                slot_of[b] = -1
                            below = level - 1
                            count = _near(
                                below,
                                buffer,
                                level_first,
                                bin_size,
                                bin_count,
                                bin_offset,
                                bin_start,
                                bin_members,
                                shifts,
                                shift_count,
                                stamp,
                                query,
                                found,
                            )
                            for i in range(count):
                                q = found[i]
                                _own(boxes, nodal, q, theirs)
                                _storage(
                                    boxes, nodal, ndim, q, source_width, their_store
                                )
                                for s in range(shift_count[below]):
                                    for k in range(3):
                                        image[0, k] = theirs[0, k] + shifts[below, s, k]
                                        image[1, k] = theirs[1, k] + shifts[below, s, k]
                                    if _overlap(buffer, image, part) == 0:
                                        continue
                                    for e in range(part[0, 0], part[1, 0]):
                                        for f in range(part[0, 1], part[1, 1]):
                                            for g in range(part[0, 2], part[1, 2]):
                                                b = _index(buffer, e, f, g)
                                                coarse_patch[b] = q
                                                coarse_index[b] = _index(
                                                    their_store,
                                                    e - shifts[below, s, 0],
                                                    f - shifts[below, s, 1],
                                                    g - shifts[below, s, 2],
                                                )
                        # the two coarse points per axis around the point (clipped at walls), and the three
                        y[0] = a
                        y[1] = c
                        y[2] = d
                        for k in range(3):
                            lower[k] = 0
                            first[k] = 0
                            fraction[k] = 0.0
                        for k in range(ndim):
                            ratio = ratios[level, k]
                            if nodal[k] == 1:
                                at = float(y[k]) / float(ratio)
                            else:
                                at = (float(y[k]) + 0.5) / float(ratio) - 0.5
                            low = int(np.floor(at))
                            size = level_shape[level - 1, k] + nodal[k]
                            lower[k] = low
                            if periodic[k] == 0 and size >= 2:
                                lower[k] = min(max(low, 0), size - 2)
                            fraction[k] = at - float(lower[k])
                            first[k] = low
                            if at - float(low) <= 0.5:
                                first[k] = low - 1
                            if periodic[k] == 0 and size >= 3:
                                first[k] = min(max(first[k], 0), size - 3)
                            u = at - float(first[k])
                            lagrange[k, 0] = 0.5 * (u - 1.0) * (u - 2.0)
                            lagrange[k, 1] = -u * (u - 2.0)
                            lagrange[k, 2] = 0.5 * u * (u - 1.0)
                        for m in range(columns):
                            cols[m] = -1
                            weights[m] = 0.0
                        complete = 0
                        if quadratic == 1:
                            complete = 1
                            for m in range(points):
                                rest = m
                                for k in range(3):
                                    digits[k] = 0
                                for k in range(ndim - 1, -1, -1):
                                    digits[k] = rest % 3
                                    rest = rest // 3
                                b = _index(
                                    buffer,
                                    first[0] + digits[0],
                                    first[1] + digits[1],
                                    first[2] + digits[2],
                                )
                                if coarse_patch[b] < 0:
                                    complete = 0
                        if complete == 1:
                            for m in range(points):
                                rest = m
                                for k in range(3):
                                    digits[k] = 0
                                for k in range(ndim - 1, -1, -1):
                                    digits[k] = rest % 3
                                    rest = rest // 3
                                weight = 1.0
                                for k in range(ndim):
                                    weight = weight * lagrange[k, digits[k]]
                                b = _index(
                                    buffer,
                                    first[0] + digits[0],
                                    first[1] + digits[1],
                                    first[2] + digits[2],
                                )
                                if slot_of[b] < 0:
                                    slot_of[b] = counts[2]
                                    if counts[2] < slots.shape[0]:
                                        slots[counts[2], 0] = p
                                        slots[counts[2], 1] = coarse_patch[b]
                                        slots[counts[2], 2] = coarse_index[b]
                                    counts[2] = counts[2] + 1
                                cols[m] = slot_of[b]
                                weights[m] = weight
                        else:
                            total = 0.0
                            fallback = -1
                            for m in range(corners):
                                weight = 1.0
                                for k in range(3):
                                    digits[k] = 0
                                for k in range(ndim):
                                    digits[k] = (m >> (ndim - 1 - k)) & 1
                                    if digits[k] == 1:
                                        weight = weight * fraction[k]
                                    else:
                                        weight = weight * (1.0 - fraction[k])
                                b = _index(
                                    buffer,
                                    lower[0] + digits[0],
                                    lower[1] + digits[1],
                                    lower[2] + digits[2],
                                )
                                if coarse_patch[b] >= 0:
                                    weights[m] = weight
                                    total = total + weight
                                    cols[m] = b
                                    if fallback < 0:
                                        fallback = b
                            if not total > 0.0:
                                continue
                            for m in range(columns):
                                if m < corners and cols[m] >= 0:
                                    b = cols[m]
                                    weights[m] = weights[m] / total
                                else:
                                    # a point that is not there reads an available one, with weight 0
                                    b = fallback
                                if slot_of[b] < 0:
                                    slot_of[b] = counts[2]
                                    if counts[2] < slots.shape[0]:
                                        slots[counts[2], 0] = p
                                        slots[counts[2], 1] = coarse_patch[b]
                                        slots[counts[2], 2] = coarse_index[b]
                                    counts[2] = counts[2] + 1
                                cols[m] = slot_of[b]
                        row = counts[1]
                        counts[1] = row + 1
                        if row < interp_target.shape[0]:
                            interp_target[row, 0] = p
                            interp_target[row, 1] = t
                            for m in range(columns):
                                interp_slots[row, m] = cols[m]
                                interp_weights[row, m] = weights[m]
    if restriction == 1:
        samples = restrict_samples.shape[1]
        for f in range(n):
            level = levels[f]
            if level == 0:
                continue
            below = level - 1
            _storage(boxes, nodal, ndim, f, width, store)
            _own(boxes, nodal, f, image)
            for k in range(ndim):
                ratio = ratios[level, k]
                image[0, k] = boxes[f, k, 0] // ratio
                image[1, k] = boxes[f, k, 1] // ratio + nodal[k]
            for k in range(3):
                buffer[0, k] = image[0, k]
                buffer[1, k] = image[1, k]
            count = _near(
                below,
                buffer,
                level_first,
                bin_size,
                bin_count,
                bin_offset,
                bin_start,
                bin_members,
                shifts,
                shift_count,
                stamp,
                query,
                found,
            )
            for i in range(count):
                q = found[i]
                _own(boxes, nodal, q, theirs)
                _storage(boxes, nodal, ndim, q, width, their_store)
                for s in range(shift_count[below]):
                    for k in range(3):
                        image[0, k] = buffer[0, k] + shifts[below, s, k]
                        image[1, k] = buffer[1, k] + shifts[below, s, k]
                    if _overlap(image, theirs, part) == 0:
                        continue
                    for a in range(part[0, 0], part[1, 0]):
                        for c in range(part[0, 1], part[1, 1]):
                            for d in range(part[0, 2], part[1, 2]):
                                row = counts[3]
                                counts[3] = row + 1
                                if row >= restrict_target.shape[0]:
                                    continue
                                restrict_target[row, 0] = q
                                restrict_target[row, 1] = _index(their_store, a, c, d)
                                restrict_target[row, 2] = f
                                y[0] = a - shifts[below, s, 0]
                                y[1] = c - shifts[below, s, 1]
                                y[2] = d - shifts[below, s, 2]
                                # the fine points: the coinciding one along nodal axes, ratio along the others
                                for k in range(3):
                                    lo[k] = y[k]
                                    hi[k] = y[k] + 1
                                for k in range(ndim):
                                    ratio = ratios[level, k]
                                    lo[k] = y[k] * ratio
                                    hi[k] = lo[k] + 1
                                    if nodal[k] == 0:
                                        hi[k] = lo[k] + ratio
                                m = 0
                                for e in range(lo[0], hi[0]):
                                    for g in range(lo[1], hi[1]):
                                        for h in range(lo[2], hi[2]):
                                            if m < samples:
                                                restrict_samples[row, m] = _index(
                                                    store, e, g, h
                                                )
                                            m = m + 1
