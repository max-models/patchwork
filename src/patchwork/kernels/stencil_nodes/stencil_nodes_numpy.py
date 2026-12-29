"""The NumPy version of the ``stencil_nodes`` kernel, with its arguments explained."""

import itertools

import numpy as np

DOMAIN, LEVEL, REFINED, OWN = 1, 2, 4, 8


def _over(boxes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """The numbers of the ``boxes`` that share a cell with ``query``."""
    return np.flatnonzero(
        ((boxes[:, :3] < query[3:]) & (query[:3] < boxes[:, 3:])).all(axis=1)
    )


def _written(out: np.ndarray, parts: list[np.ndarray]) -> int:
    """Write the joined ``parts`` to ``out`` where they fit; their number."""
    joined = np.concatenate([np.zeros((0, *out.shape[1:]), dtype=out.dtype), *parts])
    if joined.shape[0] <= out.shape[0]:
        out[: joined.shape[0]] = joined
    return joined.shape[0]


def stencil_nodes(
    real,
    cells,
    periodic,
    dirichlet,
    boxes,
    offsets,
    domain,
    finer,
    coarse,
    coarse_offsets,
    ranges,
    segments,
    nodes,
    counts,
    link_nodes,
    link_starts,
    link_sources,
    zeros,
    transfers,
    sizes,
) -> None:
    """The lists of `patchwork.kernels._stencil_numpy` for the patches of one level.

    Boxes are rows of lower (3) and upper (3) cells: ``boxes`` of the level's patches, whose
    first nodes are numbered ``offsets``, ``domain`` of the domain and ``finer`` of the
    patches of the next level, all in cells of this level, and ``coarse`` of the patches of the
    level below in its own cells, numbered from ``coarse_offsets``. The level is refined by two
    along the axes that are ``real`` (an axis that is not has one cell and one node).
    ``cells`` are those of the domain, and ``dirichlet`` flags the faces that prescribe the
    value: lower and upper of each axis, then the walls inside the bounding box.

    ``ranges`` ``(P, 8)`` gets the ranges of a patch, the others the lists, with the patches
    numbered from 0 in ``transfers``. ``sizes`` gets the lengths of ``segments``, ``nodes``,
    ``link_nodes``, ``link_sources``, ``zeros`` and ``transfers``; a list longer than its array
    is not written completely, and the call must be repeated with larger ones.
    """
    corners = [
        c for c in range(8) if all(real[a] or not (c >> a) & 1 for a in range(3))
    ]
    halo = np.where(real != 0, 1, 0)
    runs, spots, edges, links, starts, sources, fixed_nodes, pairs = (
        [] for _ in range(8)
    )
    num_segments = num_nodes = num_sources = 0
    for p, box in enumerate(boxes):
        low, high = box[:3], box[3:]
        number = np.where(real != 0, high - low + 1, 1)
        state = np.zeros(high - low + 2 * halo, dtype=np.uint8)
        neighbours = []
        for image in itertools.product((-1, 0, 1), repeat=3):
            if any(s and not (periodic[a] and real[a]) for a, s in enumerate(image)):
                continue
            shift = np.array(image) * cells
            query = np.concatenate([low - halo - shift, high + halo - shift])
            for others, bit in ((domain, DOMAIN), (boxes, LEVEL), (finer, REFINED)):
                for b in _over(others, query):
                    begin = np.maximum(others[b, :3], query[:3]) - query[:3]
                    end = np.minimum(others[b, 3:], query[3:]) - query[:3]
                    state[tuple(map(slice, begin, end))] |= bit
                    if bit == LEVEL:
                        neighbours.append((b, shift))
        state[
            tuple(slice(h, n - h) for h, n in zip(halo, state.shape, strict=True))
        ] |= OWN
        # per corner of a node, the state of its cell there
        around = {
            c: state[
                tuple(
                    slice((c >> a) & 1, ((c >> a) & 1) + number[a])
                    if real[a]
                    else slice(None)
                    for a in range(3)
                )
            ]
            for c in corners
        }
        inside = {c: (cell & DOMAIN) != 0 for c, cell in around.items()}
        own = {c: (cell & OWN) != 0 for c, cell in around.items()}
        refined = {c: (cell & REFINED) != 0 for c, cell in around.items()}
        flat = np.arange(int(np.prod(number)), dtype=np.int64).reshape(tuple(number))
        flat = flat + offsets[p]

        for v in range(2):
            leaf = {c: own[c] & ~refined[c] if v else own[c] for c in corners}
            regular = np.logical_and.reduce([leaf[c] for c in corners])
            if v:
                regular &= ~np.logical_or.reduce([refined[c] for c in corners])
            live = np.logical_or.reduce(
                [inside[c] & ~refined[c] if v else inside[c] for c in corners]
            )
            edge = np.zeros((*regular.shape[:2], 1), dtype=np.int8)
            jumps = np.diff(regular.astype(np.int8), axis=2, prepend=edge, append=edge)
            first = np.argwhere(jumps == 1)
            last = np.argwhere(jumps == -1)
            run = np.column_stack(
                [flat[tuple(first.T)], last[:, 2] - first[:, 2]]
            ).astype(np.int32)
            runs.append(run)
            ranges[p, 2 * v : 2 * v + 2] = num_segments, num_segments + run.shape[0]
            num_segments += run.shape[0]
            spot = live & ~regular
            spots.append(flat[spot].astype(np.int32))
            count = np.zeros(int(spot.sum()), dtype=np.int32)
            for c, a in itertools.product(corners, range(3)):
                if real[a]:
                    count += leaf[c][spot].astype(np.int32) << (
                        8 * a + 4 * ((c >> a) & 1)
                    )
            edges.append(count)
            ranges[p, 4 + 2 * v : 6 + 2 * v] = num_nodes, num_nodes + count.shape[0]
            num_nodes += count.shape[0]
            if v == 0:
                surface = np.argwhere(spot)

        # the patches below, and the nodes that take their correction from each
        step = np.where(real != 0, 2, 1)
        parents = _over(coarse, np.concatenate([low // step, (high - 1) // step + 1]))
        for q in parents:
            begin = np.maximum(low, step * coarse[q, :3])
            end = np.minimum(high, step * coarse[q, 3:])
            end = np.where((end == high) & (real != 0), end + 1, end)
            pairs.append(np.concatenate([[p, q], begin, end])[None])

        # the surface nodes: linked to the level below, to their first copy, or prescribed
        at = tuple(surface.T)
        position = surface + low
        numbers = flat[at]
        coarser = np.zeros(numbers.size, dtype=bool)
        wall = np.zeros(numbers.size, dtype=bool)
        for c in corners:
            coarser |= inside[c][at] & ((around[c][at] & LEVEL) == 0)
            for a in range(3):
                if not real[a]:
                    continue
                gap = inside[c][at] & ~inside[c ^ (1 << a)][at]
                upper = not (c >> a) & 1
                face = position[:, a] == (cells[a] if upper else 0)
                face &= not periodic[a]
                kind = np.where(face, dirichlet[2 * a + upper], dirichlet[6])
                wall |= gap & (kind != 0)
        master = numbers.copy()
        for b, shift in neighbours:
            local = position - shift - boxes[b, :3]
            size = np.where(real != 0, boxes[b, 3:] - boxes[b, :3] + 1, 1)
            local = np.where(real != 0, local, 0)
            here = ((local >= 0) & (local < size)).all(axis=1)
            copy = (local[:, 0] * size[1] + local[:, 1]) * size[2] + local[:, 2]
            master = np.where(here, np.minimum(master, offsets[b] + copy), master)
        fixed_nodes.append(
            numbers[wall & ~coarser & (master == numbers)].astype(np.int32)
        )
        own_cell = np.zeros((numbers.size, 3), dtype=np.int64)
        for c in reversed(corners):
            here = own[c][at]
            bits = np.array([(c >> a) & 1 for a in range(3)])
            cell = np.where(real != 0, (position - 1 + bits) // 2, 0)
            own_cell[here] = cell[here]
        home = np.full(numbers.size, -1)
        for q in reversed(parents):
            in_box = (own_cell >= coarse[q, :3]) & (own_cell < coarse[q, 3:])
            home[in_box.all(axis=1)] = q
        linked = np.flatnonzero(coarser | (master != numbers))
        links.append(numbers[linked].astype(np.int32))
        # the eight coarse nodes around a hanging one, those that coincide marked by -1
        below = np.full((linked.size, 8), -1, dtype=np.int64)
        below[:, 0] = master[linked]
        hangs = np.flatnonzero(coarser[linked])
        q, g = home[linked[hangs]], position[linked[hangs]]
        if hangs.size:
            size = np.where(real != 0, coarse[q, 3:] - coarse[q, :3] + 1, 1)
        for k, offset in enumerate(itertools.product((0, 1), repeat=3)):
            if not hangs.size:
                break
            local = np.where(real != 0, (g + offset) // 2 - coarse[q, :3], 0)
            new = ((np.array(offset) == 0) | ((real != 0) & (g % 2 == 1))).all(axis=1)
            number = (local[:, 0] * size[:, 1] + local[:, 1]) * size[:, 2] + local[:, 2]
            below[hangs, k] = np.where(new, coarse_offsets[q] + number, -1)
        used = below >= 0
        sources.append(below[used].astype(np.int32))
        ends = num_sources + np.cumsum(used.sum(axis=1))
        starts.append(np.concatenate([[num_sources], ends])[:-1].astype(np.int32))
        num_sources = int(ends[-1]) if ends.size else num_sources
    sizes[0] = _written(segments, runs)
    sizes[1] = _written(nodes, spots)
    _written(counts, edges)
    sizes[2] = _written(link_nodes, links)
    _written(link_starts, [*starts, np.array([num_sources], dtype=np.int32)])
    sizes[3] = _written(link_sources, sources)
    sizes[4] = _written(zeros, fixed_nodes)
    sizes[5] = _written(transfers, pairs)
