"""Halos and restrictions large enough for threads: prints ``DIGEST <hash>``.

Run by ``test_threads.py`` at several thread and rank counts; the values must not depend on
the threads. Under MPI every rank also builds the meshes on its own and compares.

With ``started`` as its argument the job prints instead ``STARTED <kernel> ...``: the kernels
that ran on all of ``OMP_NUM_THREADS`` threads. It fails where a small case starts threads.
With ``forked`` it prints ``FORKED <exit code>`` of a child forked after threaded calls.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import multiprocessing
import os
import sys

import numpy as np
from cunumpy.threads import openmp_threads
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.mesh import halos

# (dimensions, base cells, base tile, level-1 box, fine tile, halo). The first two are far
# above the smallest work that is threaded, the others below it.
LARGE = ((3, 48, 16, (16, 80), 16, 2), (2, 256, 16, (64, 448), 16, 2))
SMALL = (
    (3, 8, 4, (4, 12), 4, 1),
    (2, 16, 8, (8, 24), 8, 1),
    (1, 64, 8, (32, 96), 8, 2),
)


def tiles(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    pieces = list(itertools.pairwise([*range(lo, hi, size), hi]))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


# Refined by 3 instead of 2.
RATIO_3 = ((2, 144, 12, (36, 396), 12, 2, 3), (3, 12, 6, (9, 27), 9, 1, 3))
# Two levels only (the last entry): under MPI they use kernels of their own.
TWO_LEVELS = (
    (3, 64, 16, (32, 96), 16, 2, 2, 1),
    (3, 8, 4, (4, 12), 4, 1, 2, 1),
    (2, 256, 16, (64, 448), 16, 2, 2, 1),
)


def build(case, centering: str, periodic: bool, comm) -> AMRHierarchy:
    ndim, n, tile, (lo, hi), fine, halo, ratio, top = (*case, *(2, 2)[len(case) - 6 :])
    mesh = AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=tiles(0, n, tile, ndim),
        periodic=(periodic,) * ndim,
        refinement_ratio=ratio,
        placement="balanced",
        comm=comm,
    )
    size = comm.Get_size()
    for index, box in enumerate(tiles(lo, hi, fine, ndim)):
        mesh.add_patch(level=1, box=box, ranks=index % size)
    middle = ratio * (lo + hi) // 2
    inner = tiles(middle - fine, middle + fine, fine, ndim) if top == 2 else []
    for index, box in enumerate(inner):
        mesh.add_patch(level=2, box=box, ranks=index % size)
    mesh.allocate_field("u", halo=halo, centering=centering)
    for index, patch in enumerate(mesh.patches):
        if patch in mesh.local_patches:
            local = patch.field("u").local
            if MPI.COMM_WORLD.Get_size() == 1:
                # different values on the copies of a shared node: shows the write order
                local[...] = np.random.default_rng(index).random(local.shape)
            else:
                # the order also depends on the ranks, so there the copies are equal
                phase = np.zeros(local.shape)
                for axis, count in enumerate(local.shape):
                    place = np.arange(count) + patch.box[axis][0]
                    phase += np.expand_dims(
                        (1.7 + axis) * place,
                        tuple(k for k in range(local.ndim) if k != axis),
                    )
                local[...] = np.sin(phase * phase + patch.level)
    return mesh


def values(mesh: AMRHierarchy) -> dict[int, np.ndarray]:
    local = mesh.local_patches
    return {
        index: np.asarray(patch.field("u").local_with_halos).copy()
        for index, patch in enumerate(mesh.patches)
        if patch in local
    }


NO_FORK_RULE = 77  # exit code: this cunumpy leaves a forked child on all threads


class CountedKernel:
    """A kernel of `halos` that notes how many threads its calls start (Linux only)."""

    found: dict[str, int] = {}

    def __init__(self, name: str) -> None:
        self.name, self.kernel = name, getattr(halos, name)

    def selected(self) -> str:
        return self.kernel.selected()

    def resolve(self) -> CountedKernel:
        return self

    def __call__(self, *args):
        # Tells the threads of earlier calls to end (2: omp_pause_hard). They may still be
        # listed for a moment: compare the ids, not the counts.
        ctypes.CDLL("libgomp.so.1").omp_pause_resource_all(2)
        before = set(os.listdir("/proc/self/task"))
        result = self.kernel.resolve()(*args)
        started = len(set(os.listdir("/proc/self/task")) - before)
        self.found[self.name] = max(started, self.found.get(self.name, 0))
        return result


def fill_and_restrict(cases, comm) -> None:
    for case, centering in itertools.product(cases, ("cell", "node")):
        mesh = build(case, centering, False, comm)
        mesh.exchange_halos("u")
        mesh.restrict("u")


def started() -> None:
    comm = MPI.COMM_WORLD
    names = ("halo_apply", "halo_grouped", "local_halo", "restrict", "restrict_means")
    for name in names:
        setattr(halos, f"_fast_{name}_kernel", CountedKernel(f"_fast_{name}_kernel"))
    fill_and_restrict((*SMALL, TWO_LEVELS[1]), comm)
    assert CountedKernel.found, "no compiled kernel ran"
    assert not any(CountedKernel.found.values()), CountedKernel.found
    fill_and_restrict((*LARGE, TWO_LEVELS[0]), comm)
    others = int(os.environ["OMP_NUM_THREADS"]) - 1
    every = {
        name
        for found in comm.allgather(CountedKernel.found)
        for name, count in found.items()
        if count == others
    }
    if comm.Get_rank() == 0:
        print("STARTED", *sorted(name[6:-7] for name in every), flush=True)


def in_the_child(comm) -> None:
    if openmp_threads() != 1:
        os._exit(NO_FORK_RULE)  # a threaded kernel would wait forever
    fill_and_restrict((*LARGE[:1], TWO_LEVELS[0]), comm)


def forked() -> None:
    comm = MPI.COMM_WORLD
    fill_and_restrict(
        LARGE[:1], comm
    )  # the child loads the kernels of two levels itself
    child = multiprocessing.get_context("fork").Process(
        target=in_the_child, args=(comm,)
    )
    child.start()
    child.join(60)
    exitcode = child.exitcode
    child.kill()
    print("FORKED", exitcode, flush=True)


def no_fine_patches() -> list[np.ndarray]:
    """Halos of a base level alone; there is nothing to restrict."""
    mesh = AMRHierarchy(
        base_shape=(256, 256),
        bounds=((0.0, 1.0),) * 2,
        base_boxes=tiles(0, 256, 16, 2),
        comm=MPI.COMM_SELF,
    )
    mesh.allocate_field("u", halo=2, centering="cell")
    for index, patch in enumerate(mesh.patches):
        patch.field("u").local[...] = np.random.default_rng(index).random((16, 16))
    mesh.exchange_halos("u")
    before = values(mesh)
    mesh.restrict("u")
    after = values(mesh)
    assert all((after[index] == value).all() for index, value in before.items())
    return list(after.values())


def not_a_number() -> list[np.ndarray]:
    """A NaN reaches the values that read it only, and a refused call changes nothing."""
    mesh = build(LARGE[1], "cell", False, MPI.COMM_SELF)
    mesh.patches[-1].field("u").local[3, 5] = np.nan
    before = values(mesh)
    for call in (mesh.exchange_halos, mesh.restrict):
        try:
            call("no such field")
        except KeyError:
            continue
        raise AssertionError("an unknown field was accepted")
    after = values(mesh)
    for index, value in before.items():
        np.testing.assert_array_equal(after[index], value)
    mesh.exchange_halos("u")
    mesh.restrict("u")
    found = values(mesh)
    assert 1 < sum(np.isnan(value).sum() for value in found.values()) < 100
    # the sign and payload of a NaN may differ between compiled loops
    return [np.nan_to_num(value, nan=-7.0) for value in found.values()]


def main() -> None:
    comm = MPI.COMM_WORLD
    digest = hashlib.sha256()
    for case, centering, periodic in itertools.product(
        LARGE + SMALL + RATIO_3 + TWO_LEVELS, ("cell", "node"), (False, True)
    ):
        mesh = build(case, centering, periodic, comm)
        alone = build(case, centering, periodic, MPI.COMM_SELF)
        for one in (mesh, alone):
            one.restrict(
                "u"
            )  # before an exchange makes the copies of shared nodes equal
        for step in range(3):
            for one in (mesh, alone):
                one.exchange_halos("u")
                one.restrict("u")
            mine, expected = values(mesh), values(alone)
            for index, value in mine.items():
                np.testing.assert_allclose(
                    value,
                    expected[index],
                    rtol=0,
                    atol=1e-13,
                    err_msg=str((case, centering, periodic, step, index)),
                )
            merged = {k: v for part in comm.allgather(mine) for k, v in part.items()}
            assert len(merged) == len(mesh.patches)
            for index in sorted(merged):
                digest.update(np.ascontiguousarray(merged[index]).tobytes())
    for values_of in (no_fine_patches, not_a_number):
        for value in values_of():
            digest.update(np.ascontiguousarray(value).tobytes())
    if comm.Get_rank() == 0:
        print("DIGEST", digest.hexdigest())
        sys.stdout.flush()


if __name__ == "__main__":
    {"started": started, "forked": forked}.get(sys.argv[-1], main)()
