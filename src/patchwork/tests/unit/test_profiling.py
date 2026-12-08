"""Patchwork's profiling regions: off by default, on with ``enable_tags``."""

from __future__ import annotations

import pytest
import scope_profiler as sp

from patchwork import AMRHierarchy


@pytest.fixture(autouse=True)
def _fresh_profiler():
    """No profiling state from other tests, and none left for them."""
    sp.reset()
    yield
    sp.reset()


def regions_of_a_halo_exchange(**setup_kwargs) -> set[str]:
    """The names of the regions recorded around one halo exchange."""
    sp.ProfileManager.setup(output=None, **setup_kwargs)
    mesh = AMRHierarchy(base_shape=(8, 8))
    mesh.add_patch(level=1, box=((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1)
    with sp.region("user.step"):
        mesh.exchange_halos("u")
    results = sp.finalize(verbose=False, return_results=True)
    return set(results.region_names)


def test_patchwork_regions_are_off_by_default():
    names = regions_of_a_halo_exchange()

    assert "user.step" in names
    assert not {name for name in names if name.startswith("patchwork.")}


def test_enable_tags_records_the_patchwork_regions():
    names = regions_of_a_halo_exchange(enable_tags=["patchwork"])

    assert {
        "user.step",
        "patchwork.exchange_halos",
        "patchwork.build_schedule",
    } <= names


def test_the_opt_in_tag_has_an_entry_point():
    """``scope-profiler tags`` finds the tag through the package's entry point."""
    from importlib.metadata import entry_points

    from patchwork._profiling import PROFILE_TAGS

    found = {
        entry_point.name: entry_point.value
        for entry_point in entry_points(group="scope_profiler.opt_in_tags")
    }
    assert found.get("patchwork") == "patchwork"
    assert "patchwork" in PROFILE_TAGS


def test_rank_cells_counts_this_ranks_cells_of_a_level_or_all():
    from patchwork._profiling import rank_cells

    mesh = AMRHierarchy(base_shape=(8, 8))
    mesh.add_patch(level=1, box=((4, 12), (4, 12)))

    assert rank_cells(mesh, "u") == 64 + 64
    assert rank_cells(mesh, "u", level=1) == 64
    assert rank_cells(mesh, "u", level=0) == 64


def test_markers_counts_the_first_argument():
    import numpy as np

    from patchwork._profiling import markers

    assert markers(None, np.zeros(5), np.zeros(5)) == 5
    assert markers(None, np.zeros((3, 2))) == 3
    assert markers(None, np.float64(0.5)) == 1
    assert markers(None, [1.0, 2.0]) == 2
    assert markers(None) == 0


def test_the_mesh_regions_report_their_work():
    import numpy as np

    sp.ProfileManager.setup(output=None, enable_tags=["patchwork"])
    mesh = AMRHierarchy(base_shape=(8, 8))
    mesh.add_patch(level=1, box=((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1)
    mesh.allocate_field("rho", centering="node")
    mesh.exchange_halos("u")
    x = np.array([0.1, 0.4, 0.6])
    mesh.deposit(x, x, np.ones(3), "rho")
    results = sp.finalize(verbose=False, return_results=True)

    def work(name):
        region = results.get_region(name)
        return region.work_totals

    assert work("patchwork.exchange_halos")[0] == 128
    assert work("patchwork.exchange_halos")[2] == "cell"
    assert work("patchwork.deposit")[0] == 3
    assert work("patchwork.deposit")[2] == "marker"
