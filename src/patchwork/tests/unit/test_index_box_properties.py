"""Property tests of the index-box helpers against their Dafny proofs.

``verification/index_box.dfy`` proves these properties for a model of the box helpers
of ``mesh/hierarchy.py``, for every box and every ratio. The tests below assert the same
lemmas on the Python functions themselves, on random boxes, so that the model and the
code cannot drift apart. Each test names the lemma it mirrors.
"""

from __future__ import annotations

import math

from hypothesis import given
from hypothesis import strategies as st

from patchwork.mesh.hierarchy import (
    _box,
    _coarsen_box,
    _overlap,
    _refine_box,
    _shared_cells,
)

ratios = st.integers(min_value=1, max_value=8)
bounds = st.integers(min_value=-1000, max_value=1000)


@st.composite
def ranges(draw: st.DrawFn, valid: bool) -> tuple[int, int]:
    """One axis: any pair of integers, or a non-empty non-negative range."""
    if valid:
        lo = draw(st.integers(min_value=0, max_value=1000))
        return lo, lo + draw(st.integers(min_value=1, max_value=200))
    return draw(bounds), draw(bounds)


@st.composite
def boxes(draw: st.DrawFn, ndim: int | None = None, valid: bool = False):
    """A box of 1 to 3 axes (``Box``), valid (``Valid``) if asked."""
    if ndim is None:
        ndim = draw(st.integers(min_value=1, max_value=3))
    return tuple(draw(ranges(valid)) for _ in range(ndim))


@st.composite
def box_pairs(draw: st.DrawFn, valid: bool = False):
    """Two boxes with the same number of axes."""
    ndim = draw(st.integers(min_value=1, max_value=3))
    return draw(boxes(ndim, valid)), draw(boxes(ndim, valid))


def _refine(box, ratio: int):
    """``Refine``: the same ratio on every axis."""
    return _refine_box(box, (ratio,) * len(box))


def _coarsen(box, ratio: int):
    """``Coarsen``: the same ratio on every axis."""
    return _coarsen_box(box, (ratio,) * len(box))


def _cells(box) -> int:
    """``Cells``: prod(hi - lo)."""
    return math.prod(hi - lo for lo, hi in box)


def _aligned(box, ratio: int) -> bool:
    """``Aligned``: every bound is a multiple of the ratio."""
    return all(lo % ratio == 0 and hi % ratio == 0 for lo, hi in box)


@given(boxes(), ratios)
def test_coarsen_refine(box, ratio):
    """``CoarsenRefine``: coarsening a refined box gives it back."""
    assert _coarsen(_refine(box, ratio), ratio) == box


@given(boxes(), ratios)
def test_refine_coarsen_iff_aligned(box, ratio):
    """``RefineCoarsen`` and ``RefineCoarsenOnlyIfAligned``."""
    round_trip = _refine(_coarsen(box, ratio), ratio)
    assert (round_trip == box) == _aligned(box, ratio)


@given(boxes(), ratios)
def test_coarsen_floor(box, ratio):
    """``CoarsenFloor``: coarsening rounds every bound down by less than a cell."""
    back = _refine(_coarsen(box, ratio), ratio)
    for (lo, hi), (lo_back, hi_back) in zip(box, back, strict=True):
        assert lo_back <= lo < lo_back + ratio
        assert hi_back <= hi < hi_back + ratio


@given(boxes(valid=True), ratios)
def test_refine_valid(box, ratio):
    """``RefineValid``: a refined box is a box, aligned to the level below."""
    fine = _refine(box, ratio)
    assert _box(fine, len(box)) == fine
    assert _aligned(fine, ratio)


@given(boxes(valid=True), ratios)
def test_coarsen_valid(box, ratio):
    """``CoarsenValid``: coarsening an aligned box keeps it a box."""
    aligned = _refine(box, ratio)
    coarse = _coarsen(aligned, ratio)
    assert _box(coarse, len(box)) == coarse


@given(boxes(), ratios)
def test_cells_refine(box, ratio):
    """``CellsRefine``: a refined box has ratio**ndim times the cells."""
    assert _cells(_refine(box, ratio)) == ratio ** len(box) * _cells(box)


@given(boxes(valid=True))
def test_shared_self(box):
    """``SharedSelf``: a box shares all its cells with itself."""
    assert _shared_cells(box, box) == _cells(box)


@given(box_pairs(), ratios)
def test_shared_refine(pair, ratio):
    """``SharedRefine``: refining both boxes multiplies the shared cells."""
    a, b = pair
    fine = _shared_cells(_refine(a, ratio), _refine(b, ratio))
    assert fine == ratio ** len(a) * _shared_cells(a, b)


@given(box_pairs())
def test_overlap_iff_shared(pair):
    """``OverlapIffShared``: ``_overlap`` and ``_shared_cells`` agree."""
    a, b = pair
    assert _shared_cells(a, b) >= 0
    assert _overlap(a, b) == (_shared_cells(a, b) > 0)
