"""A rank without markers gathers and deposits nothing, and wrong shapes are still refused."""

import cunumpy as xp
import numpy as np
import pytest

from patchwork import Field, UniformMesh
from patchwork.fields._types import BlockGrid
from patchwork.fields.edges import CUBIC_EDGES, QUADRATIC_EDGES, WHITNEY
from patchwork.fields.splines import CLAMPED_SPLINES, SPLINES
from patchwork.fields.weighting import CUBIC, LINEAR, QUADRATIC

SHAPE = (6, 5, 7)
ALL = (*SPLINES.values(), *CLAMPED_SPLINES.values())
NODES = [shape.nodes for shape in ALL]
FORMS = [form for shape in SPLINES.values() for form in (shape.faces, shape.cells)]
EDGES = [shape.edges for shape in ALL]


def _grid(ndim):
    return BlockGrid.from_geometry(
        (0.0,) * ndim, (0.5,) * ndim, SHAPE[:ndim], (True, False, True)[:ndim]
    )


def _name(weighting):
    return repr(weighting)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("weighting", [*NODES, *FORMS], ids=_name)
def test_a_gather_at_no_positions_returns(weighting, ndim, dtype):
    if ndim not in weighting.gather:
        pytest.skip("the faces are 3D only")
    components = 3 if "faces" in weighting.name else 1
    field = xp.asarray(np.ones((*SHAPE[:ndim], components)))
    empty = xp.asarray(np.zeros((ndim, 0), dtype=dtype))
    result = xp.asarray(np.zeros((components, 0), dtype=dtype))
    weighting.gather_block(empty, field, result, _grid(ndim))
    assert result.shape == (components, 0)
    # a result with room for markers would keep its old values
    stale = xp.asarray(np.ones((components, 2), dtype=dtype))
    with pytest.raises(ValueError, match="0 positions"):
        weighting.gather_block(empty, field, stale, _grid(ndim))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("weighting", EDGES, ids=lambda w: w.name)
def test_an_edge_weighting_without_markers_returns(weighting, ndim, dtype):
    grid = _grid(ndim)
    edges = xp.asarray(np.ones((*SHAPE[:ndim], ndim)))
    empty = xp.asarray(np.zeros((ndim, 0), dtype=dtype))
    charges = xp.asarray(np.zeros(0, dtype=dtype))
    weighting.gather_block(empty, edges, empty.copy(), grid)
    weighting.deposit_paths_block(empty, empty, charges, edges, grid)
    np.testing.assert_array_equal(xp.to_numpy(edges), 1.0)


@pytest.mark.parametrize(
    "weighting", [WHITNEY, QUADRATIC_EDGES, CUBIC_EDGES], ids=lambda w: w.name
)
def test_wrong_shapes_are_refused_without_markers(weighting):
    grid = _grid(2)
    empty = np.zeros((2, 0))
    edges = np.zeros((*SHAPE[:2], 2))
    with pytest.raises(ValueError, match="edge field on this grid"):
        weighting.gather_block(empty, edges[:-1], empty, grid)
    with pytest.raises(ValueError, match="edge field on this grid"):
        weighting.deposit_paths_block(empty, empty, np.zeros(0), edges[:-1], grid)
    with pytest.raises(ValueError, match="0 positions"):
        weighting.gather_block(empty, edges, np.zeros((2, 3)), grid)
    with pytest.raises(ValueError, match="paths from"):
        weighting.deposit_paths_block(empty, empty, np.ones(3), edges, grid)
    with pytest.raises(ValueError, match="paths from"):
        weighting.deposit_paths_block(empty, np.zeros((2, 3)), np.zeros(0), edges, grid)


@pytest.mark.parametrize("weighting", [LINEAR, QUADRATIC, CUBIC], ids=_name)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_field_gather_at_no_positions(weighting, ndim):
    field = Field(
        UniformMesh(
            ndim=ndim,
            lower_bound=(0.0,) * ndim,
            upper_bound=(1.0,) * ndim,
            num_gridpoints=SHAPE[:ndim],
            num_ghost_points=2,
        ),
        num_components=2,
    )
    gathered = field.gather(xp.zeros((ndim, 0)), weighting)
    assert gathered.shape == (2, 0)
