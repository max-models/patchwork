"""A field has a mesh: the algebra, what combines, and the gradient of a split field.

Rank-count agnostic: these run serially and under any ``mpirun -n N``.
"""

from __future__ import annotations

import operator

import cunumpy as xp
import numpy as np
import pytest
from cunumpy import kernel_testing
from maybempi import MPI
from mpiarray import DistributedArray
from mpiarray.grid import Grid

from patchwork import Field, UniformMesh
from patchwork.fields.mesh import Mesh

SHAPE = (9, 8, 7)


def _split_mesh(num_ghost_points: int = 1) -> UniformMesh:
    return UniformMesh(
        3,
        (0.0, -1.0, 0.0),
        (1.0, 1.0, 3.0),
        SHAPE,
        num_ghost_points=num_ghost_points,
        comm=MPI.COMM_WORLD,
        domain_decomposition=(True, True, False),
        periodic=(False, True, False),
    )


def _filled(mesh: UniformMesh, values: np.ndarray, dtype: type = float) -> Field:
    field = Field(mesh, values.shape[-1], dtype)
    field.set_field_data(xp.asarray(values))
    return field


def _own(field: Field, values: np.ndarray) -> np.ndarray:
    """This rank's nodes of a global array."""
    return values[field.field_data.layout.global_slices()]


def _spacing() -> np.ndarray:
    return UniformMesh(
        3, (0.0, -1.0, 0.0), (1.0, 1.0, 3.0), SHAPE, periodic=(False, True, False)
    ).grid_spacing


def _gradient(data: np.ndarray, periodic: tuple[bool, ...], spacing=None) -> np.ndarray:
    """The gradient by the formulas for a whole array."""
    spacing = _spacing() if spacing is None else spacing
    parts = []
    for axis, h in enumerate(map(float, spacing)):
        if periodic[axis]:
            ahead, behind = np.roll(data, -1, axis), np.roll(data, 1, axis)
            parts.append((ahead - behind) / (2.0 * h))
        else:
            parts.append(np.gradient(data, h, axis=axis))
    return np.stack(parts, axis=-1)


OPERATIONS = {
    "cross": (lambda e, b, p: e.cross(b), lambda e, b, p: np.cross(e, b)),
    "dot": (
        lambda e, b, p: e.dot(b),
        lambda e, b, p: np.sum(e * b, axis=-1)[..., None],
    ),
    "scale and add": (lambda e, b, p: 2.7 * e + b, lambda e, b, p: 2.7 * e + b),
    "sqrt": (lambda e, b, p: np.sqrt(p), lambda e, b, p: np.sqrt(p)),
    "magnitude": (
        lambda e, b, p: e.magnitude(),
        lambda e, b, p: np.sqrt(np.sum(e * e, axis=-1))[..., None],
    ),
    "broadcast": (lambda e, b, p: e / p - p, lambda e, b, p: e / p - p),
    "ufunc broadcast": (
        lambda e, b, p: np.maximum(p, e),
        lambda e, b, p: np.maximum(p, e),
    ),
    "power": (lambda e, b, p: p**1.5, lambda e, b, p: p**1.5),
    "negative": (lambda e, b, p: abs(-e), lambda e, b, p: abs(-e)),
    "comparison": (lambda e, b, p: e > b, lambda e, b, p: e > b),
    "gradient": (
        lambda e, b, p: p.gradient().astype(p.dtype),
        lambda e, b, p: _gradient(p[..., 0], (False, True, False)),
    ),
}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", OPERATIONS)
def test_operations_equal_the_formulas_on_plain_arrays(name: str, dtype: type) -> None:
    """Bitwise, on every rank's nodes, and in the dtype of the fields."""
    rng = np.random.default_rng(1)
    e, b = (rng.normal(size=(*SHAPE, 3)).astype(dtype) for _ in range(2))
    p = rng.uniform(0.5, 2.0, (*SHAPE, 1)).astype(dtype)
    mesh = _split_mesh()
    on_fields, on_arrays = OPERATIONS[name]
    result = on_fields(*(_filled(mesh, values, dtype) for values in (e, b, p)))
    expected = on_arrays(e, b, p)
    assert result.mesh is mesh
    assert result.dtype == expected.dtype == (bool if name == "comparison" else dtype)
    np.testing.assert_array_equal(xp.to_numpy(result.local), _own(result, expected))


def test_every_operation_keeps_float32_and_mixing_gives_float64() -> None:
    mesh = _split_mesh()
    ones = np.ones((*SHAPE, 3))
    single, double = _filled(mesh, ones, np.float32), _filled(mesh, ones)
    scalar = Field(mesh, dtype=np.float32) + 2.0
    for result in (
        single.copy(),
        single * 2.0,
        1 - single,
        scalar * single,
        single.cross(single),
        single.dot(single),
        single.magnitude(),
        scalar.gradient(),
        scalar.node_volumes(),
        single.smooth(in_place=False),
        np.exp(single),
    ):
        assert result.dtype == np.float32
    for result in (single + double, single.cross(double), single.dot(double)):
        assert result.dtype == np.float64
    single += double
    assert single.dtype == np.float32


def test_equal_meshes_combine_and_the_result_is_on_the_first() -> None:
    first, second = _split_mesh(), _split_mesh()
    a, b = Field(first, 3) + 1.0, Field(second, 3) + 2.0
    assert first is not second
    assert (a + b).mesh is first
    assert a.cross(b).mesh is first
    assert float(xp.max(a.dot(b).local)) == 6.0
    a += b
    assert float(xp.max(a.local)) == 3.0
    # bounds that differ by round-off, as from another formula
    nudged = UniformMesh(1, (0.0,), (0.1 + 0.2,), 5)
    assert (Field(nudged) + Field(UniformMesh(1, (0.0,), (0.3,), 5))).mesh is nudged


KWARGS = {
    "ndim": 2,
    "lower_bound": (0.0, 0.0),
    "upper_bound": (1.0, 2e-9),  # a side far below any absolute tolerance
    "num_gridpoints": (12, 9),
}
DIFFERENT = {
    "lower_bound": {"lower_bound": (0.5, 0.0)},
    "upper_bound": {"upper_bound": (1.0, 3e-9)},
    "spacing": {"num_gridpoints": (12, 10)},
    "periodic axes": {"periodic": (True, False)},
    "num_ghost_points": {"num_ghost_points": 1},
    "ndim": {
        "ndim": 1,
        "lower_bound": (0.0,),
        "upper_bound": (1.0,),
        "num_gridpoints": 12,
    },
}


@pytest.mark.parametrize("name", DIFFERENT)
def test_different_meshes_raise_and_the_error_names_the_difference(name: str) -> None:
    field = Field(UniformMesh(**KWARGS), 3)
    other = Field(UniformMesh(**{**KWARGS, **DIFFERENT[name]}), 3)
    for combine in (
        operator.add,
        operator.iadd,
        operator.lt,
        np.maximum,
        Field.cross,
        Field.dot,
    ):
        with pytest.raises(ValueError, match=name):
            combine(field, other)


@pytest.mark.mpi(min_size=2)
def test_fields_split_in_other_ways_raise() -> None:
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    kwargs = {**KWARGS, "num_gridpoints": (4 * size, 4 * size), "comm": comm}
    along_x = UniformMesh(**kwargs, domain_decomposition=(True, False))
    along_y = UniformMesh(**kwargs, domain_decomposition=(False, True))
    cuts = ((0, *range(3, 4 * size - 4, 4), 4 * size), None)
    if size == 2:
        cuts = ((0, 3, 8), None)
    for other in (
        along_y,
        along_x.with_node_cuts(cuts),
        UniformMesh(**{**kwargs, "comm": None}),
    ):
        with pytest.raises(ValueError, match="split over the ranks"):
            Field(along_x) + Field(other)


@pytest.mark.mpi(min_size=2)
def test_moving_one_field_leaves_the_others_on_the_mesh() -> None:
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    nodes = 4 * size
    mesh = UniformMesh(
        1, (0.0,), (1.0,), nodes, 1, comm=comm, domain_decomposition=(True,)
    )
    data = np.arange(float(nodes))[:, None]
    moved, kept = _filled(mesh, data), _filled(mesh, data)
    cuts = ((0, *range(5, nodes - 2, 4), nodes),)
    moved.set_node_cuts(cuts)
    assert kept.mesh is mesh
    assert mesh.node_cuts != cuts
    assert moved.mesh.node_cuts == cuts
    with pytest.raises(ValueError, match="split over the ranks"):
        moved + kept
    kept.set_node_cuts(cuts)
    np.testing.assert_array_equal((moved + kept).to_numpy(), 2 * data)


def test_the_mesh_does_not_change() -> None:
    mesh = _split_mesh()
    assert isinstance(mesh, Grid)
    assert isinstance(mesh, Mesh)
    with pytest.raises(TypeError, match="does not change"):
        mesh.set_node_cuts(None)
    with pytest.raises(TypeError, match="needs a mesh such as UniformMesh, got Grid"):
        Field(Grid(1, (0.0,), (1.0,), 5))  # type: ignore[arg-type]


def test_cross_needs_three_components_and_dot_equal_ones() -> None:
    mesh = _split_mesh()
    vector = Field(mesh, 3)
    for count in (1, 2):
        with pytest.raises(ValueError, match="3 components"):
            vector.cross(Field(mesh, count))
        with pytest.raises(ValueError, match="3 components"):
            Field(mesh, count).cross(vector)
        with pytest.raises(ValueError, match="same number of components"):
            vector.dot(Field(mesh, count))


def test_the_density_of_a_periodic_block_with_halos_has_the_whole_charge() -> None:
    """One undivided block: what its halo nodes collect belongs to it."""
    mesh = UniformMesh(2, (0.0, 0.0), (1.0, 1.0), 6, num_ghost_points=1, periodic=True)
    field = Field(mesh)
    points = np.random.default_rng(2).uniform(0.0, 1.0, (2, 200))
    field.deposit_density(points, np.ones(200))
    assert float((field * field.node_volumes()).sum()) == pytest.approx(200.0)


# The gradient of a split field ------------------------------------------------#


def _no_gather(*args: object, **kwargs: object) -> None:
    raise AssertionError("the gradient gathered the field")


@pytest.mark.parametrize("num_ghost_points", [0, 1, 2])
@pytest.mark.parametrize("periodic", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("shape", [(12, 10), "one node per rank", "two nodes"])
def test_the_gradient_of_a_split_field_is_the_serial_one(
    shape: tuple[int, int] | str,
    periodic: tuple[bool, bool],
    num_ghost_points: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One halo exchange and no gather; the halos of the field stay as they are."""
    size = MPI.COMM_WORLD.Get_size()
    decomposition = (True, True)
    if shape == "one node per rank":
        shape, decomposition = (max(size, 2), 5), (True, False)
    elif shape == "two nodes":
        shape = (2, 2) if size == 4 else (2, max(2, size))
        decomposition = (size in (2, 4), size > 2)
    if num_ghost_points > 1 and min(shape) < 2 * size:
        pytest.skip("mpiarray refuses halos wider than a block")
    data = np.random.default_rng(3).normal(size=shape)
    mesh = UniformMesh(
        2,
        (0.0, 0.0),
        (1.0, 2.0),
        shape,
        num_ghost_points=num_ghost_points,
        comm=MPI.COMM_WORLD,
        domain_decomposition=decomposition,
        periodic=periodic,
    )
    assert mesh.distributed == (size > 1)
    field = _filled(mesh, data[..., None])
    layout = field.field_data.layout
    halo = np.ones(layout.storage_shape, dtype=bool)
    halo[layout.interior] = False
    field.local_with_halos[xp.asarray(halo)] = np.nan
    before = field.local_with_halos.copy()

    exchanges = []
    exchange = DistributedArray.update_halos
    with monkeypatch.context() as patch:
        for name in ("gather", "_gather_all", "to_numpy", "redistribute"):
            patch.setattr(DistributedArray, name, _no_gather)
        patch.setattr(
            DistributedArray,
            "update_halos",
            lambda self, *args, **kw: (
                exchanges.append(1) or exchange(self, *args, **kw)
            ),
        )
        gradient = field.gradient()

    assert len(exchanges) == 1
    expected = _gradient(data, periodic, mesh.grid_spacing)
    np.testing.assert_array_equal(xp.to_numpy(gradient.local), _own(gradient, expected))
    np.testing.assert_array_equal(
        xp.to_numpy(field.local_with_halos), xp.to_numpy(before)
    )


# The device -------------------------------------------------------------------#

DEVICE = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork import Field, UniformMesh

def run():
    mesh = UniformMesh(2, (0, 0), (1, 1), (6, 5), 1, periodic=(True, False))
    rng = np.random.default_rng(0)
    fields = [Field(mesh, 3), Field(mesh, 3), Field(mesh)]
    for field in fields:
        field.set_field_data(xp.asarray(rng.uniform(1, 2, field.field_data.shape)))
    e, b, p = fields
    results = [
        e.cross(b), e.dot(b), 2.0 * e + b, np.sqrt(p), p * e, e.magnitude(),
        p.gradient(), p.node_volumes(), e.copy(), e.astype(np.float32),
    ]
    e *= p
    return [result.local_with_halos for result in [*results, e]]

host = run()
with kernel_testing.fake_cupy_session():
    device = run()
    assert all(xp.is_gpu(values) for values in device)
    device = [xp.to_numpy(values) for values in device]
for a, b in zip(host, device, strict=True):
    np.testing.assert_allclose(a, b, rtol=1e-14)
"""


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() > 1, reason="starts a process")
def test_results_of_device_fields_stay_on_the_device() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(DEVICE, timeout=120)


# Another mesh -----------------------------------------------------------------#


class _Pieces:
    """Two pieces of a line in one flat array: the smallest thing a `Field` can live on."""

    ndim = 1

    def __init__(self, sizes: tuple[int, int]) -> None:
        self.sizes = sizes

    def create_storage(self, num_components: int, dtype: object) -> _FlatValues:
        return _FlatValues(self, np.zeros((sum(self.sizes), num_components), dtype))

    def node_volumes(self, dtype: object) -> _FlatValues:
        return _FlatValues(self, np.ones((sum(self.sizes), 1), dtype))

    def mismatch(self, other: object) -> str | None:
        return "not the same pieces"


class _FlatValues:
    def __init__(self, mesh: _Pieces, values: np.ndarray) -> None:
        self.mesh, self.values = mesh, values

    def with_values(self, values: np.ndarray) -> _FlatValues:
        return _FlatValues(self.mesh, values)

    def elementwise(self, op, *operands):
        arrays = [getattr(item, "values", item) for item in operands]
        return self.with_values(op(*arrays))

    def update(self, op, operand) -> None:
        op(self.values, getattr(operand, "values", operand), out=self.values)

    def copy(self) -> _FlatValues:
        return self.with_values(self.values.copy())


def test_the_algebra_runs_on_any_mesh() -> None:
    """`Field` asks a mesh and its storage for nothing but the interface."""
    mesh = _Pieces((3, 4))
    e, b, p = Field(mesh, 3), Field(mesh, 3), Field(mesh)  # type: ignore[arg-type]
    e += np.array([1.0, 0.0, 0.0])
    b += np.array([0.0, 2.0, 0.0])
    p += 4.0
    np.testing.assert_array_equal(e.cross(b)._storage.values, [[0.0, 0.0, 2.0]] * 7)
    np.testing.assert_array_equal(np.sqrt(p)._storage.values, np.full((7, 1), 2.0))
    np.testing.assert_array_equal((p * e + b)._storage.values, [[4.0, 2.0, 0.0]] * 7)
    np.testing.assert_array_equal(b.magnitude()._storage.values, np.full((7, 1), 2.0))
    assert e.copy().dot(b).mesh is mesh
    with pytest.raises(ValueError, match="not the same pieces"):
        e + Field(_Pieces((3, 4)), 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="only for a field on a UniformMesh"):
        e.field_data  # noqa: B018
