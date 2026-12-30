"""`CoordinateMap.show` and `AMRHierarchy.show`: the domain and the cells in physical space."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib import pyplot as plt

pytest.importorskip("plotly")
pytest.importorskip("plasma_plots.mapped_domains")

from patchwork import AMRHierarchy, AnnulusMap, TokamakMap
from patchwork.tests.unit.test_maps_contract import every_map

pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg")
TURN = 2.0 * np.pi


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    """No browser opens for a 3D domain."""
    import plotly.graph_objects as go

    monkeypatch.setattr(go.Figure, "show", lambda self: None)
    yield
    plt.close("all")


def surface(result) -> float:
    """The area of the triangles of a 3D figure."""
    area = 0.0
    for mesh in result.fig.data:
        if mesh.type == "mesh3d":
            points = np.stack([mesh.x, mesh.y, mesh.z], axis=1).astype(float)
            a, b, c = points[mesh.i], points[mesh.j], points[mesh.k]
            area += 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    return area


@pytest.mark.parametrize("mapping", every_map())
def test_every_map_shows_its_domain(mapping) -> None:
    result = mapping.show()
    if mapping.ndim == 2:
        assert result.ax.get_aspect() == 1.0
        assert result.ax.has_data()
    else:
        assert surface(result) > 0.0


def test_the_cells_of_a_refined_ring() -> None:
    mesh = AMRHierarchy((4, 16), map=AnnulusMap(2))
    mesh.add_patch(1, ((2, 6), (0, 8)))
    mesh.allocate_field("phi", centering="node", units="V")
    for patch in mesh.local_patches:
        patch.field("phi").local[...] = 3.0
    levels = mesh.show()
    assert len(levels.ax.get_legend().get_texts()) == 2
    colored = mesh.show("phi", clim=(0.0, 4.0))
    coarse = colored.ax.collections[0].get_array()
    assert np.ma.count_masked(coarse) == 2 * 4
    assert set(np.ma.compressed(coarse)) == {3.0}


def test_the_levels_of_a_torus_meet_at_the_cut() -> None:
    """A finer patch inside changes the drawn surface by no more than its better sections."""
    plain = AMRHierarchy((12, 12, 16), map=TokamakMap(3))
    refined = AMRHierarchy((12, 12, 16), map=TokamakMap(3))
    refined.add_patch(1, ((8, 16), (8, 16), (0, 32)))
    assert surface(refined.show()) == pytest.approx(surface(plain.show()), rel=1e-3)
    assert surface(plain.show(cut=None)) > surface(plain.show())


def test_a_line_is_refused() -> None:
    with pytest.raises(ValueError, match="1-D"):
        AMRHierarchy((8,)).show()
