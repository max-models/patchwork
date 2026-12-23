"""Save or load a hierarchy: ``mpirun -n N python _mpi_output_job.py save|load FILE [PLACEMENT]``.

A test runs it twice with different numbers of ranks. The values of a field on a patch are
random numbers seeded by the patch and the field, so the loading run knows them without
the saving one. Prints ``MPI_JOB_OK`` on rank 0 if every value is the same.
"""

from __future__ import annotations

import sys
import zlib

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()

#: Fields of every kind of centering, type, halo and split.
FIELDS = {
    "n": {"conservative": True, "units": "m^-3", "long_name": "Density"},
    "phi": {"centering": "node", "halo": 2, "dtype": np.float32},
    "flux/x": {"centering": "x-face", "split": 1},
    "a": {"centering": "x-edge", "dtype": complex, "split": None},
    "count": {"dtype": np.int64, "halo": 0},
}
#: Level, box and ranks (one, some or all) of the fine patches.
PATCHES = (
    (1, ((8, 16), (8, 24)), 0),
    (1, ((16, 28), (8, 20)), SIZE - 1),
    (2, ((20, 44), (20, 36)), None),
)


def values(patch, name: str) -> np.ndarray:
    """The whole field on a patch, the same on any number of ranks."""
    kind = FIELDS[name]
    seed = zlib.crc32(repr((patch.level, patch.box, name)).encode())
    random = np.random.default_rng(seed)
    shape = tuple(
        n + on
        for n, on in zip(
            patch.shape,
            {"node": (1, 1), "x-face": (1, 0), "x-edge": (0, 1)}.get(
                kind.get("centering"), (0, 0)
            ),
            strict=True,
        )
    )
    dtype = np.dtype(kind.get("dtype", float))
    if dtype.kind == "i":
        return random.integers(-(2**62), 2**62, shape)
    data = random.standard_normal(shape)
    if dtype.kind == "c":
        data = data + 1j * random.standard_normal(shape)
    return data.astype(dtype)


def build(comm, placement: str = "all") -> AMRHierarchy:
    """An L of two base boxes with patches on two finer levels."""
    size = comm.Get_size()
    mesh = AMRHierarchy(
        (16, 16),
        ((-0.1, 0.7), (0.0, 1.0 / 3.0)),
        periodic=(False, True),
        base_boxes=[((0, 8), (0, 16)), ((8, 16), (0, 12))],
        placement=placement,
        comm=comm,
    )
    for level, box, ranks in PATCHES:
        if ranks is not None:
            ranks = min(ranks, size - 1)
        mesh.add_patch(level, box, ranks=ranks if placement == "all" else None)
    for name, options in FIELDS.items():
        mesh.allocate_field(name, **options)
    for patch in mesh.local_patches:
        for name in FIELDS:
            array = patch.field(name)
            array.local[...] = values(patch, name)[array.layout.global_slices()]
    mesh.attrs = {"time": 0.1, "step": 7, "run": "test", "drift": np.arange(3.0)}
    return mesh


def differences(mesh: AMRHierarchy) -> list[str]:
    """What is not as `build` made it."""
    wrong = []
    if [(p.level, p.box) for p in mesh.patches] != sorted(
        [(0, ((0, 8), (0, 16))), (0, ((8, 16), (0, 12)))] + [p[:2] for p in PATCHES]
    ):
        wrong.append("patches")
    if mesh.bounds != ((-0.1, 0.7), (0.0, 1.0 / 3.0)) or mesh.periodic != (False, True):
        wrong.append("geometry")
    if mesh.field_names != tuple(FIELDS):
        wrong.append("field names")
    if (mesh.attrs["time"], mesh.attrs["step"], mesh.attrs["run"]) != (0.1, 7, "test"):
        wrong.append("attrs")
    for patch in mesh.patches:
        for name in FIELDS:
            data, expected = mesh.gather(patch, name), values(patch, name)
            if data.dtype != expected.dtype or not np.array_equal(data, expected):
                wrong.append(f"{name} on {patch.level} {patch.box}")
    return wrong


def main() -> None:
    action, path = sys.argv[1:3]
    placement = sys.argv[3] if len(sys.argv) > 3 else "all"
    if action == "save":
        build(WORLD, placement).save(path)
        wrong = []
    else:
        mesh = AMRHierarchy.load(path)
        wrong = differences(mesh)
        if mesh.placement != placement:
            wrong.append("placement")
    if any(WORLD.allgather(bool(wrong))):
        print(f"[rank {RANK}] FAILED: {wrong}", flush=True)
        WORLD.Abort(1)
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
