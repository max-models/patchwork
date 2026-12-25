"""Distributed node deposit and gather on fake CuPy, with empty ranks too.

Run under ``mpirun -n N`` (N = 2, 3). Rank 0 owns the only patch; the other
ranks have no local patches and still join the host/device collectives.
Prints ``MPI_GPU_JOB_OK`` when the composite charge and gather match.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
from cunumpy import kernel_testing
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.spaces.nodes import CompositeNodes

WORLD = MPI.COMM_WORLD
RANK = WORLD.Get_rank()
SIZE = WORLD.Get_size()


def main() -> None:
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        periodic=(False, True),
        base_boxes=[((0, 8), (0, 8))],
        base_ranks=[0],
        comm=WORLD,
    )
    mesh.allocate_field("q", centering="node", halo=1)
    rng = np.random.default_rng(7)
    x = rng.uniform(0.01, 0.99, 300)
    y = rng.uniform(0.01, 0.99, 300)
    q = rng.normal(size=300)
    mine = mesh.owner(x, y, "q") == RANK
    lx, ly, lq = x[mine], y[mine], q[mine]
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)
    mesh.deposit(xp.asarray(lx), xp.asarray(ly), xp.asarray(lq), "q")
    mesh.accumulate_halos("q")
    deposited = xp.to_numpy(nodes.from_patches("q"))
    np.testing.assert_allclose(deposited, expected, rtol=1e-12, atol=1e-12)
    assert abs(float(deposited.sum()) - float(q.sum())) <= 1e-10 * np.abs(q).sum()
    values = rng.normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    found = xp.to_numpy(mesh.interpolate(xp.asarray(lx), xp.asarray(ly), "q"))
    if lx.size:
        expected_gather = nodes.evaluation(np.array([lx, ly])) @ values
        np.testing.assert_allclose(found, expected_gather, rtol=1e-12, atol=1e-12)
    else:
        assert found.shape == (0,)
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_GPU_JOB_OK", flush=True)


if __name__ == "__main__":
    with (
        kernel_testing.fake_cupy_session(),
        xp.kernels.use_device_kernel_implementation("cuda"),
    ):
        xp.mpi.set_mpi_cuda_aware(False)
        main()
