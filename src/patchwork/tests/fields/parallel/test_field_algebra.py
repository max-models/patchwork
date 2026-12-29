"""The algebra of a `Field`, on a uniform grid and on a hierarchy of patches.

Every test runs on both, from the fixture ``ground``, and compares the arrays of the blocks
that a rank holds with NumPy on those of the operands. Rank-count agnostic: they run
serially and under any ``mpirun -n N``.
"""

from __future__ import annotations

import operator
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from patchwork import Field, UniformMesh
from patchwork.tests.unit._components_job import mesh_of


@dataclass
class Ground:
    """A mesh, and how to fill and read the fields on it."""

    mesh: Any

    def blocks(self, field: Field) -> list[Any]:
        """The writable arrays of the rank's own nodes, components last."""
        if isinstance(self.mesh, UniformMesh):
            return [field.local]
        return [field.on_patch(patch).local for patch in self.mesh.local_patches]

    def arrays(self, field: Field) -> list[np.ndarray]:
        return [xp.to_numpy(block).copy() for block in self.blocks(field)]

    def random(self, count: int, seed: int, dtype: Any = float) -> Field:
        """Values between 0.5 and 2; the halo nodes stay zero."""
        field = Field(self.mesh, count, dtype)
        rng = np.random.default_rng([seed, MPI.COMM_WORLD.Get_rank()])
        for block in self.blocks(field):
            block[...] = xp.asarray(rng.uniform(0.5, 2.0, block.shape))
        return field

    def assert_equal(self, field: Field, expected: list[np.ndarray]) -> None:
        """Bitwise, on every block."""
        assert field.mesh is self.mesh
        for mine, theirs in zip(self.arrays(field), expected, strict=True):
            np.testing.assert_array_equal(mine, theirs)
            assert mine.dtype == theirs.dtype


@pytest.fixture(
    params=["uniform", "patches", "2D patches", "split patches", "a rank without any"]
)
def ground(request: pytest.FixtureRequest) -> Iterator[Ground]:
    """A split uniform grid, and three levels of patches spread over the ranks."""
    if request.param == "uniform":
        yield Ground(
            UniformMesh(
                3,
                (0.0, -1.0, 0.0),
                (1.0, 1.0, 3.0),
                (9, 8, 7),
                num_ghost_points=1,
                comm=MPI.COMM_WORLD,
                domain_decomposition=(True, True, False),
                periodic=(False, True, False),
            )
        )
        return
    placed = {"split patches": "split", "a rank without any": "idle"}
    ndim = 2 if request.param == "2D patches" else 3
    mesh = mesh_of(ndim, placed.get(request.param, "spread"))
    assert mesh.max_level == 2
    yield Ground(mesh)


OPERATIONS = {
    "cross": (lambda e, b, p: e.cross(b), lambda e, b, p: np.cross(e, b)),
    "dot": (
        lambda e, b, p: e.dot(b),
        lambda e, b, p: np.sum(e * b, axis=-1)[..., None],
    ),
    "scale and add": (lambda e, b, p: 2 * e + b, lambda e, b, p: 2 * e + b),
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
    "reflected": (lambda e, b, p: 1 - 2.0 / e, lambda e, b, p: 1 - 2.0 / e),
    "power": (lambda e, b, p: p**2, lambda e, b, p: p**2),
    "negative": (lambda e, b, p: abs(-e), lambda e, b, p: abs(-e)),
    "comparison": (lambda e, b, p: e > b, lambda e, b, p: e > b),
    "logarithm of a quotient": (
        lambda e, b, p: np.log(e / b) * p,
        lambda e, b, p: np.log(e / b) * p,
    ),
}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", OPERATIONS)
def test_operations_equal_numpy_on_every_block(
    ground: Ground, name: str, dtype: type
) -> None:
    """Bitwise, in the dtype of the fields; the operands stay as they are."""
    fields = [ground.random(n, seed, dtype) for seed, n in enumerate((3, 3, 1))]
    before = [ground.arrays(field) for field in fields]
    on_fields, on_arrays = OPERATIONS[name]
    expected = [on_arrays(*arrays) for arrays in zip(*before, strict=True)]
    result = on_fields(*fields)
    assert result.dtype == (bool if name == "comparison" else dtype)
    ground.assert_equal(result, expected)
    for field, arrays in zip(fields, before, strict=True):
        ground.assert_equal(field, arrays)


@pytest.mark.mpi(min_size=2)
def test_the_operations_on_several_ranks(ground: Ground) -> None:
    """The test above, among those that every pull request runs under ``mpirun``."""
    for name in OPERATIONS:
        test_operations_equal_numpy_on_every_block(ground, name, np.float64)


def test_a_ufunc_with_two_results(ground: Ground) -> None:
    field = ground.random(3, 0)
    parts = np.modf(field)
    for number, part in enumerate(parts):
        ground.assert_equal(part, [np.modf(a)[number] for a in ground.arrays(field)])


@pytest.mark.parametrize("name", ["iadd", "isub", "imul", "itruediv"])
def test_in_place_operations(ground: Ground, name: str) -> None:
    apply = getattr(operator, name)
    plain = getattr(operator, name.removeprefix("i"))
    e, b, p = ground.random(3, 0), ground.random(3, 1), ground.random(1, 2)
    for other in (b, p, 2.5):
        expected = [
            plain(a, o)
            for a, o in zip(
                ground.arrays(e),
                ground.arrays(other)
                if isinstance(other, Field)
                else [other] * len(ground.blocks(e)),
                strict=True,
            )
        ]
        held, same = e.storage, apply(e, other)
        assert same is e and e.storage is held
        ground.assert_equal(e, expected)
    with pytest.raises(ValueError, match="1 components"):
        p += e
    single = ground.random(3, 0, np.float32)
    apply(single, b)
    assert single.dtype == np.float32


def test_a_value_per_component(ground: Ground) -> None:
    field = ground.random(3, 0)
    scale = np.array([1.0, 0.0, -2.0])
    ground.assert_equal(field * scale, [a * scale for a in ground.arrays(field)])


def test_float32_stays_and_mixing_gives_float64(ground: Ground) -> None:
    single, double = ground.random(3, 0, np.float32), ground.random(3, 1)
    scalar = ground.random(1, 2, np.float32)
    for result in (
        single.copy(),
        single.copy(copy_data=False),
        single * 2.0,
        1 - single,
        scalar * single,
        single.cross(single),
        single.dot(single),
        single.magnitude(),
        np.exp(single),
        double.astype(np.float32),
    ):
        assert result.dtype == np.float32
    for result in (single + double, single.cross(double), single.dot(double)):
        assert result.dtype == np.float64


def test_copies_and_constants(ground: Ground) -> None:
    field = ground.random(3, 0)
    before = ground.arrays(field)
    copy, empty = field.copy(), field.copy(copy_data=False)
    ground.assert_equal(copy, before)
    ground.assert_equal(empty, [np.zeros_like(a) for a in before])
    copy.set_field_data(2.0)
    copy.set_field_data(5.0, component=1)
    ground.assert_equal(copy, [np.full_like(a, 2.0) + [0, 3, 0] for a in before])
    ground.assert_equal(field, before)


def test_cross_needs_three_components_and_dot_equal_ones(ground: Ground) -> None:
    vector = Field(ground.mesh, 3)
    for count in (1, 2):
        with pytest.raises(ValueError, match="3 components"):
            vector.cross(Field(ground.mesh, count))
        with pytest.raises(ValueError, match="3 components"):
            Field(ground.mesh, count).cross(vector)
        with pytest.raises(ValueError, match="same number of components"):
            vector.dot(Field(ground.mesh, count))
    with pytest.raises(ValueError, match="2 and 3 components"):
        vector + Field(ground.mesh, 2)


@pytest.mark.filterwarnings("error")
def test_the_halo_nodes_give_no_warning(ground: Ground) -> None:
    """A division by a field whose halos were never filled, and by one with a zero."""
    e, p = ground.random(3, 0), ground.random(1, 1)
    ground.assert_equal(
        e / p, [a / b for a, b in zip(ground.arrays(e), ground.arrays(p), strict=True)]
    )
    whole = (4.0 * ground.random(3, 2)).astype(np.int64)  # 0 in the halos
    ground.assert_equal(
        np.floor_divide(7, whole),
        [np.floor_divide(7, a) for a in ground.arrays(whole)],
    )
    if isinstance(ground.mesh, UniformMesh):
        return  # mpiarray gives no warnings, and in place it divides the halos too
    e /= p
    for block in ground.blocks(p):
        block[(0,) * block.ndim] = 0.0
    if ground.blocks(p):
        with pytest.warns(RuntimeWarning, match="divide by zero"):
            result = 1.0 / p
        assert all(np.isinf(a).sum() == 1 for a in ground.arrays(result))
        with (
            np.errstate(divide="raise"),
            pytest.raises(FloatingPointError, match="divide by zero"),
        ):
            1.0 / p
    with np.errstate(divide="ignore"):
        1.0 / p
