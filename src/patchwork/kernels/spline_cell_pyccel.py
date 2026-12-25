"""The stencil of a position along one grid axis for B-spline weights of degree 0 to 3.

The Pyccel version of ``spline_cell.cuh`` (CUDA) and ``spline_cell.py`` (NumPy), shared
by the Pyccel spline kernels (``scatter_spline_*``, ``gather_spline_*``). A Pyccel kernel
imports it::

    from patchwork.kernels.spline_cell_pyccel import spline_cell

and cunumpy's kernel cache (``PyccelCache``) builds this module with the kernel.
``rel`` is the position in units of cells from the first node.

A plain function, not ``@inline``: it has local variables and a loop, and the
kernels call it from chunk functions whose calls are per thread, so its locals are
private to the thread. Comparisons instead of ``min``/``max``, which Pyccel turns
into calls. A ``periodic`` code of 2 marks a clamped axis (`clamped_cell`).

The cubic stencil (`cubic_cell`) is the exception: the kernels call it from their
hot loops and Pyccel inlines it, so those loops carry no degree test and no node
loop. It takes no clamped axis, which keeps the local arrays in the caller.
"""

import numpy as np
from pyccel.decorators import inline, stack_array


@stack_array("left", "right")
def clamped_cell(
    rel: float,
    num: int,
    degree: int,
    staggered: int,
    node: "int[:]",
    weight: "float[:]",
) -> None:
    """The clamped B-spline stencil of ``rel`` (in cells) on an axis of ``num`` nodes.

    The knots are the nodes, the end ones repeated ``degree + 1`` times
    (``t_k = clip(k - degree, 0, num - 1)``); there are ``num + degree - 1`` functions.
    With ``staggered`` 0 these are the ``degree + 1`` B-splines of degree ``degree``
    that are non-zero in the cell of ``rel``, indexed from the first one; with 1 the
    ``degree`` rescaled B-splines ``D_i = p / (t_(i+p) - t_i) B_(i,p-1)`` (``i >= 1``),
    indexed ``i - 1``, for which ``B_(i,p)' = D_i - D_(i+1)``. Cox-de Boor recursion.
    """
    left = np.zeros(4)
    right = np.zeros(4)
    r = rel
    if r < 0.0:
        r = 0.0
    if r > num - 1:
        r = num - 1.0
    cell = int(r)
    if cell > num - 2:
        cell = num - 2
    span = cell + degree
    order = degree - staggered
    weight[0] = 1.0
    for k in range(1, order + 1):
        low = span + 1 - k - degree
        high = span + k - degree
        if low < 0:
            low = 0
        if high > num - 1:
            high = num - 1
        left[k] = r - low
        right[k] = high - r
        saved = 0.0
        for m in range(k):
            temp = weight[m] / (right[m + 1] + left[k - m])
            weight[m] = saved + right[m + 1] * temp
            saved = left[k - m] * temp
        weight[k] = saved
    for m in range(order + 1):
        node[m] = cell + m
        if staggered == 1:
            i = cell + 1 + m
            low = i - degree
            high = i
            if low < 0:
                low = 0
            if high > num - 1:
                high = num - 1
            weight[m] = weight[m] * degree / (high - low)


@inline
def cubic_cell(
    rel: float, num: int, periodic: int, node: "int[:]", weight: "float[:]"
) -> None:
    """The four nodes and cubic B-spline weights of ``rel`` (in cells).

    The cubic path of `spline_cell` on a periodic (1) or bounded (0) axis, inlined
    into the deposit and gather kernels. The weights are the ``degree = 3`` ones of
    `spline_cell`; the nodes start at the cell of ``rel`` minus one and wrap (periodic)
    or fold onto the edge (bounded).
    """
    r = rel
    if periodic == 1:
        if not (r >= 0.0 and r < num):
            r = r - num * (r // num)
    else:
        if r < 0.0:
            r = 0.0
        if r > num - 1:
            r = num - 1.0
    middle = int(r)
    offset = r - middle
    complement = 1.0 - offset
    square = offset * offset
    cube = square * offset
    weight[0] = complement * complement * complement / 6.0
    weight[1] = (3.0 * cube - 6.0 * square + 4.0) / 6.0
    weight[2] = (-3.0 * cube + 3.0 * square + 3.0 * offset + 1.0) / 6.0
    weight[3] = cube / 6.0
    first = middle - 1
    if periodic == 1:
        k = first
        if k < 0:
            k += num
        node[0] = k
        node[1] = middle
        k = middle + 1
        if k >= num:
            k -= num
        node[2] = k
        k = middle + 2
        if k >= num:
            k -= num
            if k >= num:
                k -= num
        node[3] = k
    else:
        edge = num - 1
        k = first
        if k < 0:
            k = 0
        node[0] = k
        node[1] = middle
        k = middle + 1
        if k > edge:
            k = edge
        node[2] = k
        k = middle + 2
        if k > edge:
            k = edge
        node[3] = k


def spline_cell(
    rel: float, num: int, periodic: int, degree: int, node: "int[:]", weight: "float[:]"
) -> None:
    """Fill the ``degree + 1`` stencil nodes and weights of ``rel`` along one axis.

    The stencil of an even degree is centred on the nearest node, the one of an odd
    degree on the cell holding the position; ``offset`` is the position from the
    middle node (``[-1/2, 1/2]`` for even, ``[0, 1)`` for odd degrees). On a periodic
    axis the ``num`` nodes cover ``num`` cells and the position wraps; on a bounded
    one it is clamped to ``[0, num - 1]`` and a stencil node past the edge is the
    edge node.
    """
    if periodic == 2:
        clamped_cell(rel, num, degree, 0, node, weight)
        return
    if degree == 3:
        cubic_cell(rel, num, periodic, node, weight)
        return
    r = rel
    if periodic == 1:
        if not (r >= 0.0 and r < num):
            r = r - num * (r // num)
    else:
        if r < 0.0:
            r = 0.0
        if r > num - 1:
            r = num - 1.0
    middle = int(r + 0.5) if degree % 2 == 0 else int(r)
    offset = r - middle
    if degree == 0:
        weight[0] = 1.0
    elif degree == 1:
        weight[0] = 1.0 - offset
        weight[1] = offset
    else:  # degree 2; degree 3 returned above, through cubic_cell
        weight[0] = 0.5 * (0.5 - offset) * (0.5 - offset)
        weight[1] = 0.75 - offset * offset
        weight[2] = 0.5 * (0.5 + offset) * (0.5 + offset)
    first = middle - degree // 2
    for a in range(degree + 1):
        k = first + a
        if periodic == 1:
            # The stencil reaches one node past each edge at most, so comparisons
            # wrap it: an integer modulo per node costs as much as the deposit
            # itself on the hot path (only a one-node axis needs the extra step).
            if k < 0:
                k += num
            elif k >= num:
                k -= num
                if k >= num:
                    k -= num
        else:
            if k < 0:
                k = 0
            if k > num - 1:
                k = num - 1
        node[a] = k
