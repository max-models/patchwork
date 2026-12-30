"""The CUDA kernels and the device paths of locate and deposit, without a GPU.

The CUDA kernels' bodies run on the CPU through cunumpy's emulation (one thread at a
time, atomics as plain additions) and are compared with the host kernels. The device
paths of `AMRHierarchy.locate`, `AMRHierarchy.wrap` and `CompositeNodes.deposit` run on
cunumpy's fake CuPy in a child process, with every launch emulated and no fallback to
the host kernels allowed.
"""

from __future__ import annotations

import itertools
import shutil

import numpy as np
import pytest
from cunumpy import kernel_testing

from patchwork import AMRHierarchy
from patchwork.kernels import (
    block_cg,
    block_chebyshev,
    block_prolong,
    block_restrict,
    block_stencil,
    csr_apply,
    csr_cg_step,
    csr_chebyshev,
    csr_combine,
    csr_relax,
    dense_apply,
    deposit_nodes,
    deposit_nodes_1d,
    deposit_nodes_3d,
    gather_blocks,
    locate_points,
    multigrid_vcycle,
    scatter_blocks,
    stencil_apply,
    stencil_cg,
    stencil_cycle,
)
from patchwork.mesh import hierarchy
from patchwork.spaces.nodes import CompositeNodes, _deposit_kernel
from patchwork.tests.unit.test_gap_walls import gapped, wall_points
from patchwork.tests.unit.test_kernels import _meshes, _points

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="no C++ compiler")

MESHES = list(_meshes())


def test_every_kernel_has_a_cuda_version() -> None:
    for module in (
        locate_points,
        deposit_nodes,
        deposit_nodes_1d,
        deposit_nodes_3d,
        gather_blocks,
        scatter_blocks,
        multigrid_vcycle,
        block_stencil,
        block_cg,
        block_chebyshev,
        block_prolong,
        block_restrict,
        csr_apply,
        csr_cg_step,
        csr_chebyshev,
        csr_combine,
        csr_relax,
        dense_apply,
        stencil_apply,
        stencil_cg,
        stencil_cycle,
    ):
        assert module.kernel.has_cuda, module.__name__


@pytest.mark.parametrize("name", MESHES)
def test_the_cuda_locate_gives_what_the_host_one_gives(name: str) -> None:
    mesh = _meshes()[name]
    coordinates = _points(mesh)
    found, cell, wrapped = mesh._cells(coordinates)
    size = coordinates[0].size
    points = np.zeros((3, size))
    for axis, values in enumerate(mesh.logical_points(coordinates)):
        points[axis] = values
    found_d = np.empty(size, dtype=np.int64)
    cell_d = np.empty((3, size), dtype=np.int64)
    wrapped_d = np.empty((3, size))
    kernel_testing.emulate_cuda_kernel(
        locate_points.kernel.cuda_kernel,
        points,
        *mesh._locator(),
        found_d,
        cell_d,
        wrapped_d,
        n_threads=size,
    )
    assert np.array_equal(found, found_d)
    for axis in range(mesh.ndim):
        assert np.array_equal(cell[axis], cell_d[axis])
        assert np.allclose(wrapped[axis], wrapped_d[axis], atol=1e-14, equal_nan=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", MESHES)
def test_the_cuda_deposit_gives_what_the_host_one_gives(name: str, dtype: type) -> None:
    mesh = _meshes()[name]
    nodes = CompositeNodes(mesh)
    points = np.stack(_points(mesh)).astype(dtype)
    charges = np.linspace(0.5, 1.5, points.shape[1], dtype=dtype)
    patches = np.empty(charges.size, dtype=np.int64)
    charge = nodes.deposit(points, charges, patches=patches)
    patches_d = np.empty_like(patches)
    charge_d = np.zeros_like(charge)
    kernel_testing.emulate_cuda_kernel(
        _deposit_kernel(mesh.ndim).cuda_kernel.instantiate(Real=dtype, Charge=dtype),
        points,
        charges,
        *nodes._deposit_maps(on_device=False),
        patches_d,
        charge_d,
        n_threads=charges.size,
    )
    assert np.array_equal(patches, patches_d)
    assert np.allclose(charge, charge_d, rtol=1e-12, atol=1e-12)
    assert charge.sum() > 0


@pytest.mark.parametrize("periodic", [None, (0, 5), (2, 7)])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_deposit_at_the_walls_of_a_gap(ndim: int, periodic) -> None:
    """On the walls, by rounding on either side of them, and clearly in the gap."""
    mesh = gapped(ndim, 0.1, 1.1, 7)
    gap = 3.5  # the middle of a cell in the gap
    if periodic:  # the cells of the domain: the gap ends at the seam
        gap = 5.5 if periodic[0] == 0 else 0.5
        boxes = [(periodic, *((0, 7),) * (ndim - 1))]
        mesh = AMRHierarchy(
            (7,) * ndim, ((0.1, 1.2),) * ndim, periodic=(True,) * ndim, base_boxes=boxes
        )
    nodes = CompositeNodes(mesh)
    walls = nodes.coordinates.T if periodic else wall_points(nodes)
    points = np.hstack([np.nextafter(walls, to) for to in (-9.0, 9.0)] + [walls])
    points = np.hstack([points, np.full((ndim, 1), 0.1 + 1.1 * gap / 7)])
    count = points.shape[1]
    charge, patches = np.zeros(nodes.num_nodes), np.empty(count, dtype=np.int64)
    kernel_testing.emulate_cuda_kernel(
        _deposit_kernel(ndim).cuda_kernel.instantiate(Real=float, Charge=float),
        points,
        np.ones(count),
        *nodes._deposit_maps(on_device=False),
        patches,
        charge,
        n_threads=count,
    )
    assert charge.sum() == pytest.approx(count - 1, rel=1e-12)
    np.testing.assert_allclose(
        charge, nodes.deposit(points, np.ones(count)), rtol=0, atol=1e-10
    )
    np.testing.assert_array_equal(patches, mesh.locate(*points))


@pytest.mark.parametrize("ndim", [2, 3])
def test_the_cuda_deposit_at_a_corner_with_the_gap_all_around(ndim: int) -> None:
    boxes = itertools.product(((0, 2), (0, 4)), repeat=ndim)
    cases = [(box, False, 2.0) for box in boxes]
    cases.append((((2, 4),) * ndim, True, 0.0))  # at the seams of all axes
    for box, periodic, at in cases:
        mesh = AMRHierarchy((4,) * ndim, base_boxes=[box], periodic=(periodic,) * ndim)
        nodes = CompositeNodes(mesh)
        cell = [1.3 if part == (0, 4) else at for part in box]
        point = np.array(cell)[:, None] / 4
        charge = np.zeros(nodes.num_nodes)
        kernel_testing.emulate_cuda_kernel(
            _deposit_kernel(ndim).cuda_kernel.instantiate(Real=float, Charge=float),
            point,
            np.ones(1),
            *nodes._deposit_maps(on_device=False),
            np.empty(1, dtype=np.int64),
            charge,
            n_threads=1,
        )
        assert np.abs(charge).sum() == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(
            charge, nodes.deposit(point, np.ones(1)), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_deposit_at_an_outer_bound_beyond_a_gap(ndim: int) -> None:
    """Without a periodic axis a charge there is not wrapped to the other end."""
    for cells, bound in (((0, 3), 1.0), ((1, 4), 0.0)):
        boxes = [(cells, *((0, 4),) * (ndim - 1))]
        nodes = CompositeNodes(AMRHierarchy((4,) * ndim, base_boxes=boxes))
        charge = np.zeros(nodes.num_nodes)
        kernel_testing.emulate_cuda_kernel(
            _deposit_kernel(ndim).cuda_kernel.instantiate(Real=float, Charge=float),
            np.array([[bound], *[[0.4]] * (ndim - 1)]),
            np.ones(1),
            *nodes._deposit_maps(on_device=False),
            np.empty(1, dtype=np.int64),
            charge,
            n_threads=1,
        )
        assert not charge.any()


@pytest.mark.parametrize("name", MESHES)
def test_many_points_are_located_a_part_at_a_time(name: str, monkeypatch) -> None:
    mesh = _meshes()[name]
    coordinates = _points(mesh)
    whole = mesh.locate(*coordinates)
    sizes = []
    cells = mesh._cells
    monkeypatch.setattr(hierarchy, "LOCATE_CHUNK", 7)
    monkeypatch.setattr(
        mesh,
        "_cells",
        lambda points, logical: (sizes.append(points[0].size), cells(points, logical))[
            1
        ],
    )
    found = mesh.locate(*coordinates)
    assert np.array_equal(found, whole)
    assert found.dtype == whole.dtype
    assert max(sizes) == 7
    assert sum(sizes) == whole.size


DEVICE_CHECK = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing

from patchwork import AMRHierarchy
from patchwork.spaces.nodes import CompositeNodes
from patchwork.tests.unit.test_kernels import _meshes, _points

graded = AMRHierarchy(
    (8, 6), (None, (0.0, 2.0)), periodic=(False, True),
    axis_nodes=(np.array([0, 0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0]), None),
)
graded.add_patch(level=1, box=((2, 10), (0, 12)))
meshes = {**_meshes(), "graded": graded}
for name, mesh in meshes.items():
    coordinates = _points(mesh)
    host = mesh.locate(*coordinates)
    nodes = CompositeNodes(mesh)
    points = np.stack(coordinates)
    charges = np.linspace(0.5, 1.5, points.shape[1])
    patches = np.empty(charges.size, dtype=np.int64)
    charge = nodes.deposit(points, charges, patches=patches)
    wrapped = np.array(points)
    mesh.wrap(wrapped)
    with kernel_testing.fake_cupy_session(), \\
            xp.kernels.use_device_kernel_implementation("cuda"):
        found = mesh.locate(*[xp.asarray(values) for values in coordinates])
        patches_d = xp.empty(charges.size, dtype=np.int64)
        charge_d = nodes.deposit(xp.asarray(points), xp.asarray(charges), patches=patches_d)
        wrapped_d = xp.asarray(points)
        mesh.wrap(wrapped_d)
        assert xp.is_gpu(found) and xp.is_gpu(charge_d), name
        assert np.array_equal(host, xp.to_numpy(found)), name
        assert np.array_equal(patches, xp.to_numpy(patches_d)), name
        assert np.allclose(charge, xp.to_numpy(charge_d), rtol=1e-12, atol=1e-12), name
        assert np.allclose(wrapped, xp.to_numpy(wrapped_d), equal_nan=True), name

    # float32 markers: read as they are, the same charge as of their float64 copies
    single = points.astype(np.float32), charges.astype(np.float32)
    charge = nodes.deposit(*(each.astype(float) for each in single))
    with kernel_testing.fake_cupy_session(), \\
            xp.kernels.use_device_kernel_implementation("cuda"):
        charge_d = nodes.deposit(*(xp.asarray(each) for each in single))
        assert np.allclose(charge, xp.to_numpy(charge_d), rtol=1e-12, atol=1e-12), name
        assert mesh.wrapped(xp.asarray(single[0])).dtype == np.float32, name
"""


def test_locate_deposit_and_wrap_stay_on_the_device() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(DEVICE_CHECK, timeout=900)


def _block_arguments(ndim: int, seed: int) -> tuple:
    """Markers in the blocks of three patches: ``rel``, ``count``, ``stride``, ``base``."""
    rng = np.random.default_rng(seed)
    num = 300
    shapes = rng.integers(3, 7, size=(3, ndim))
    sizes = np.prod(shapes, axis=1)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    patch = rng.integers(0, 3, num)
    count = shapes[patch].T.copy()
    # C order in each block: the last axis varies fastest
    stride = np.ones((ndim, num), dtype=np.int64)
    for axis in range(ndim - 2, -1, -1):
        stride[axis] = stride[axis + 1] * count[axis + 1]
    rel = rng.uniform(-0.3, 1.0, (ndim, num)) * (count - 1) + 0.1
    base = starts[patch].astype(np.int64)
    return rel, count.astype(np.int64), stride, base, int(starts[-1])


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_block_scatter_and_gather_give_what_the_host_ones_give(
    ndim: int, degree: int
) -> None:
    rel, count, stride, base, total = _block_arguments(ndim, 10 * ndim + degree)
    values = np.random.default_rng(degree).standard_normal(rel.shape[1])
    values[::7] = 0.0
    buffer, buffer_d = np.zeros(total), np.zeros(total)
    scatter_blocks.kernel(rel, count, stride, base, values, degree, buffer)
    kernel_testing.emulate_cuda_kernel(
        scatter_blocks.kernel.cuda_kernel,
        rel, count, stride, base, values, degree, buffer_d,
        n_threads=rel.shape[1],
    )  # fmt: skip
    assert np.allclose(buffer, buffer_d, rtol=1e-12, atol=1e-12)
    field = np.random.default_rng(7).standard_normal(total)
    result, result_d = np.empty(rel.shape[1]), np.empty(rel.shape[1])
    gather_blocks.kernel(rel, count, stride, base, degree, field, result)
    kernel_testing.emulate_cuda_kernel(
        gather_blocks.kernel.cuda_kernel,
        rel, count, stride, base, degree, field, result_d,
        n_threads=rel.shape[1],
    )  # fmt: skip
    assert np.allclose(result, result_d, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("rows", [1, 60, 300])
def test_the_cuda_csr_cg_step_gives_what_the_host_one_gives(
    rows: int, index: type
) -> None:
    """One CUDA CG step in a single block, in emulation, against the C++ one."""
    rng = np.random.default_rng(21)
    off = rng.uniform(-1.0, 0.0, max(rows - 1, 0))
    diagonal = np.full(rows, 2.5)
    matrix = (
        np.diag(diagonal) + np.diag(off, -1) + np.diag(off, 1)
        if rows > 1
        else np.diag(diagonal)
    )
    import scipy.sparse as sparse

    csr = sparse.csr_matrix(matrix)
    ptr, idx = csr.indptr.astype(index), csr.indices.astype(index)
    z, direction, image, x, residual = rng.normal(size=(5, rows))
    sums = np.array([1.5, 0.0, 0.0])
    host = (ptr.copy(), idx.copy(), csr.data.copy(), z.copy(), direction.copy(),
            image.copy(), x.copy(), residual.copy(), sums.copy())  # fmt: skip
    device = tuple(a.copy() for a in host)
    csr_cg_step.kernel(*host[:3], 1, *host[3:])
    arguments = (*device[:3], 1, *device[3:])
    kernel_testing.emulate_cuda_kernel(
        csr_cg_step.kernel.cuda_kernel.kernel_for(*arguments),
        *arguments,
        grid=1,
        block=64,
    )  # fmt: skip
    for name, a, b in zip(
        ("z", "direction", "image", "x", "residual", "sums"),
        host[3:],
        device[3:],
        strict=True,
    ):
        scale = max(1.0, float(np.abs(a).max(initial=0.0)))
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12 * scale, err_msg=name)


def test_the_cuda_csr_cg_step_on_the_real_gpu_gives_what_the_host_one_gives() -> None:
    """One CUDA CG step on the RTX against the C++ one, for both index types."""
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy cannot compile CUDA kernels")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    import cunumpy as xp
    import scipy.sparse as sparse

    rng = np.random.default_rng(21)
    rows = 300
    off = rng.uniform(-1.0, 0.0, rows - 1)
    csr = sparse.diags([off, np.full(rows, 2.5), off], [-1, 0, 1], format="csr")
    z, direction, image, x, residual = rng.normal(size=(5, rows))
    sums = np.array([1.5, 0.0, 0.0])
    for index in (np.int32, np.int64):
        arrays = (
            csr.indptr.astype(index),
            csr.indices.astype(index),
            csr.data,
            z,
            direction,
            image,
            x,
            residual,
            sums,
        )
        host = tuple(a.copy() for a in arrays)
        device = tuple(cupy.asarray(a) for a in arrays)
        csr_cg_step.kernel(*host[:3], 1, *host[3:])
        with xp.kernels.use_device_kernel_implementation("cuda"):
            csr_cg_step.kernel(*device[:3], 1, *device[3:])
        cupy.cuda.Stream.null.synchronize()
        assert xp.is_gpu(device[-1])
        for name, a, b in zip(
            ("z", "direction", "image", "x", "residual", "sums"),
            host[3:],
            device[3:],
            strict=True,
        ):
            scale = max(1.0, float(np.abs(a).max(initial=0.0)))
            np.testing.assert_allclose(
                cupy.asnumpy(b), a, rtol=0, atol=1e-9 * scale, err_msg=name
            )


@pytest.mark.parametrize("name", ["periodic", "3d", "even-body"])
def test_the_cuda_block_kernels_give_what_the_host_ones_give(name: str) -> None:
    """Every block kernel on every level, every mode: one thread per node or cell."""
    from patchwork.tests.unit.test_block_poisson import (
        _run,
        block_levels,
        kernel_arguments,
    )

    for depth, level in enumerate(block_levels(name)):
        for case, (kernel, arguments) in kernel_arguments(level, depth).items():
            host = _run(kernel, arguments)
            device = _run(
                lambda *a, kernel=kernel: kernel_testing.emulate_cuda_kernel(
                    kernel.cuda_kernel,
                    *a,
                    n_threads=kernel.cuda_kernel.n_threads_from(a),
                ),
                arguments,
            )
            for a, b in zip(host, device, strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, err_msg=case)


def _gauss_seidel_poisson(singular: bool = False):
    from patchwork.solvers.multigrid import MultigridBackend
    from patchwork.solvers.nodal_poisson import NodalPoisson
    from patchwork.spaces.boundaries import Neumann

    mesh = AMRHierarchy(base_shape=(24, 16))
    mesh.add_patch(level=1, box=((12, 36), (8, 24)))
    faces = None
    if singular:
        names = ("x_lower", "x_upper", "y_lower", "y_upper")
        faces = {face: Neumann(0.0) for face in names}
    backend = MultigridBackend(
        smoother="gauss-seidel", smoothing_steps=1, coarsest_unknowns=60
    )
    return NodalPoisson(mesh, faces=faces, backend=backend)


@pytest.mark.parametrize(
    ("values", "vectors"),
    [(np.float32, np.float32), (np.float32, np.float64), (np.float64, np.float64)],
)
@pytest.mark.parametrize("singular", [False, True])
def test_the_cuda_vcycle_gives_what_the_host_one_gives(
    singular: bool, values: type, vectors: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("patchwork.solvers.multigrid.CYCLE_VALUES", values)
    multigrid = _gauss_seidel_poisson(singular).solver
    arguments = multigrid._compiled
    assert arguments is not None and multigrid.num_levels > 2
    b = np.random.default_rng(3).standard_normal(multigrid.matrix.shape[0])
    assert arguments["a"][2].dtype == np.int32 and arguments["a"][3].dtype == values
    scale = 2.0**-5
    work = [np.zeros((3, arguments["work"][0].size), dtype=vectors) for _ in range(2)]
    host = multigrid._run_kernel(arguments, b, tuple(work[0]), scale)
    device = np.empty_like(b)
    kernel_testing.emulate_cuda_kernel(
        multigrid_vcycle.kernel.cuda_kernel.instantiate(
            Index=np.int32, Value=values, Real=vectors
        ),
        arguments["levels"], arguments["offsets"], *arguments["a"],
        *arguments["p"], *arguments["r"], arguments["coarse"],
        *arguments["colours"], multigrid.smoothing_steps, 1,
        scale, arguments["order"], b, device, *work[1],
        grid=1, block=64,
    )  # fmt: skip
    tolerance = 1e-12 if vectors is np.float64 else 1e-5
    assert np.allclose(device, host, rtol=0, atol=tolerance * abs(host).max())


SOLVE_CHECK = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing

from patchwork.tests.unit.test_device import _gauss_seidel_poisson

for singular in (False, True):
    multigrid = _gauss_seidel_poisson(singular).solver
    b = np.random.default_rng(4).standard_normal(multigrid.matrix.shape[0])
    host = multigrid.solve(b)
    iterations = multigrid.iterations
    with kernel_testing.fake_cupy_session(), \\
            xp.kernels.use_device_kernel_implementation("cuda"):
        device = multigrid.solve(xp.asarray(b))
        assert xp.is_gpu(device)
        assert multigrid.iterations == iterations, (multigrid.iterations, iterations)
        assert np.allclose(xp.to_numpy(device), host, rtol=0, atol=1e-9 * abs(host).max())
"""


def test_the_multigrid_solve_stays_on_the_device() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(SOLVE_CHECK, timeout=900)


@pytest.mark.slow
def test_the_default_multigrid_solve_on_the_device_gives_what_the_host_one_gives() -> (
    None
):
    done = kernel_testing.run_in_fake_cupy_subprocess(
        "import cunumpy as xp\n"
        "from cunumpy import kernel_testing\n"
        "from patchwork.tests.unit._device_solve_job import main\n"
        "with kernel_testing.fake_cupy_session(), \\\n"
        "        xp.kernels.use_device_kernel_implementation('cuda'):\n"
        "    main()\n",
        timeout=900,
    )
    assert "DEVICE_SOLVE_OK 54 cases" in done.stdout


@pytest.mark.slow
def test_the_cell_solve_on_the_device_gives_what_the_host_one_gives() -> None:
    done = kernel_testing.run_in_fake_cupy_subprocess(
        "import cunumpy as xp\n"
        "from cunumpy import kernel_testing\n"
        "from patchwork.tests.unit._device_cell_job import main\n"
        "with kernel_testing.fake_cupy_session(), \\\n"
        "        xp.kernels.use_device_kernel_implementation('cuda'):\n"
        "    main()\n",
        timeout=900,
    )
    assert "DEVICE_CELLS_OK 36 cases" in done.stdout


FIELDS_CHECK = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing

from patchwork.tests.unit.test_markers import hierarchy, markers


def run(degree, device):
    mesh = hierarchy(halo=2)
    mesh.allocate_field("u", halo=1)  # cell-centered: interpolated halos, mean restriction
    x, y, q, _ = markers()
    if device:
        x, y, q = (xp.asarray(a) for a in (x, y, q))
    mesh.deposit(x, y, q, "q", splines=degree)
    mesh.accumulate_halos("q")
    mesh.exchange_halos("q")
    for patch in mesh.local_patches:
        u = patch.field("u").local
        i, j = np.meshgrid(*(np.arange(lo, hi) for lo, hi in patch.box), indexing="ij")
        u[...] = xp.asarray(np.sin(0.3 * i + 0.1 * j)) if device else np.sin(0.3 * i + 0.1 * j)
    mesh.restrict("u")
    mesh.exchange_halos("u")
    mesh.exchange_halos("u", interpolation="quadratic")
    values = mesh.interpolate(x, y, "q", splines=degree)
    assert xp.is_gpu(values) == device
    assert all(xp.is_gpu(patch.field("q").local) == device for patch in mesh.local_patches)
    fields = [
        xp.to_numpy(patch.field(name).local_with_halos)
        for name in ("q", "u") for patch in mesh.local_patches
    ]
    return xp.to_numpy(values), fields


for degree in (1, 2):
    host = run(degree, False)
    with kernel_testing.fake_cupy_session(), \\
            xp.kernels.use_device_kernel_implementation("cuda"):
        device = run(degree, True)
    assert np.allclose(host[0], device[0], rtol=0, atol=1e-12), degree
    for a, b in zip(host[1], device[1], strict=True):
        assert np.allclose(a, b, rtol=0, atol=1e-12), degree
"""


def test_deposit_halos_restriction_and_gather_stay_on_the_device() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(FIELDS_CHECK, timeout=900)


POISSON_CHECK = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from cunumpy.profiling import count_transfers

from patchwork import NodalPoisson
from patchwork.tests.unit.test_device import _gauss_seidel_poisson

multigrid = _gauss_seidel_poisson()
lu = NodalPoisson(multigrid.nodes.hierarchy)
x, y = multigrid.nodes.coordinates.T
source = np.exp(-((x - 0.4) ** 2 + (y - 0.6) ** 2) / 0.02)
for solver in (multigrid, lu):
    host = solver.solve(source)
    with kernel_testing.fake_cupy_session(), \\
            xp.kernels.use_device_kernel_implementation("cuda"):
        device = solver.solve(xp.asarray(source))
        assert xp.is_gpu(device)
        assert np.allclose(xp.to_numpy(device), host, rtol=0, atol=1e-8 * abs(host).max())
        charge = xp.asarray(source * solver.volumes)
        assert np.allclose(
            xp.to_numpy(solver.solve(charge=charge)), host, rtol=0,
            atol=1e-8 * abs(host).max(),
        )
        if solver is multigrid:
            # the operators and maps stay on the device: a second solve copies nothing
            with count_transfers() as counter:
                solver.solve(xp.asarray(source) * 2.0)
            copies = [event for event in counter.events if event.kind == "to_device"]
            assert len(copies) <= 1, copies  # the source itself
"""


def test_a_nodal_solve_stays_on_the_device() -> None:
    """A CuPy source: the multigrid's potential on the device, the LU's through the host."""
    kernel_testing.run_in_fake_cupy_subprocess(POISSON_CHECK, timeout=900)


BLOCK_CHECK = """
import mpiarray as mpa
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from cunumpy.profiling import count_transfers
from maybempi import MPI

from patchwork import BlockMultigridBackend, BlockPoisson, Dirichlet, PetscBackend
from patchwork.solvers.distributed import has_petsc

shape = (17, 13)
faces = {"x_lower": Dirichlet(1.0), "y_upper": Dirichlet(-0.5)}
x, y = np.meshgrid(np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij")
source = np.exp(-((x - 0.4) ** 2 + (y - 0.6) ** 2) / 0.02)
backends = [BlockMultigridBackend(rtol=1e-12, coarsest_nodes=20)]
if has_petsc():
    backends.append(PetscBackend(rtol=1e-12))
def build(backend):
    return BlockPoisson(
        mpa.Layout(shape, comm=MPI.COMM_WORLD), ((0.0, 1.0), (0.0, 1.0)),
        faces=faces, backend=backend,
    )


for backend in backends:
    built_on_host = build(backend)
    host = built_on_host.solve(source)
    with kernel_testing.fake_cupy_session():
        # a solver built on the host takes a CuPy source too (through copies)
        device = built_on_host.solve(xp.asarray(source))
        assert xp.is_gpu(device)
        assert np.allclose(xp.to_numpy(device), host, rtol=0, atol=1e-8 * abs(host).max())
        block = build(backend)
        device = block.solve(xp.asarray(source))
        assert xp.is_gpu(device)
        assert np.allclose(xp.to_numpy(device), host, rtol=0, atol=1e-8 * abs(host).max())
        if isinstance(backend, BlockMultigridBackend):
            assert block.system.device and not built_on_host.system.device
            # the coarsest level's inverse and the down/up graphs are on the device
            assert block.system._coarsest.on_device
            assert block.system._graph is not None
            # and the CG step is captured as two graphs
            assert block.system._cg is not None
            assert {"down", "up"} <= set(block.system._cg)
            # and one built on the device a NumPy source
            assert np.allclose(block.solve(source), host, rtol=0, atol=1e-8 * abs(host).max())
            # only the source and the gathered coarsest level's vectors are copied
            coarsest = block.system.levels[-1].num_nodes
            assert len(block.system.levels) > 1
            with count_transfers() as counter:
                block.solve(xp.asarray(source) * 2.0)
            sizes = [e.nbytes for e in counter.events if e.kind == "to_device"]
            assert sizes.count(source.nbytes) <= 1, sizes
            assert all(s <= 8 * coarsest for s in sizes if s != source.nbytes), sizes
"""


def test_a_block_solve_stays_on_the_device() -> None:
    """A CuPy source of `BlockPoisson`: the block multigrid on the device, PETSc through the host."""
    kernel_testing.run_in_fake_cupy_subprocess(BLOCK_CHECK, timeout=900)


SCHEDULES_CHECK = """
from contextlib import contextmanager
from itertools import product

import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from cunumpy.profiling import count_transfers

from patchwork import AMRHierarchy
from patchwork.mesh import halos, schedules

calls = []


@contextmanager
def counted_calls(device):
    # name the calls that build or upload a schedule's arrays
    if not device:
        yield
        return
    import cupy
    places = ((cupy, "asarray"), (cupy, "full"), (halos, "_expanded_rows"))
    kept = [getattr(*place) for place in places]
    for (module, name), function in zip(places, kept, strict=True):
        def counted(*args, _f=function, _name=name, **kwargs):
            if _name != "asarray" or isinstance(args[0], np.ndarray):
                calls.append(_name)
            return _f(*args, **kwargs)
        setattr(module, name, counted)
    try:
        yield
    finally:
        for (module, name), function in zip(places, kept, strict=True):
            setattr(module, name, function)


def run(ndim, periodic, levels, dtype, device):
    mesh = AMRHierarchy(base_shape=(8,) * ndim, periodic=(periodic,) + (False,) * (ndim - 1))
    if levels > 1:
        mesh.add_patch(level=1, box=((4, 10),) * ndim)
        mesh.add_patch(level=1, box=((10, 14),) + ((4, 10),) * (ndim - 1))
    calls.clear()
    with counted_calls(device):
        mesh.allocate_field("u", halo=1, dtype=dtype)
    assert bool(calls) == device  # the schedules are built here
    if device and levels > 1 and schedules.fast_capable(mesh):
        assert not periodic
        assert "_expanded_rows" in calls, ndim  # a corner and fractions per point
    fields = []
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        for patch in mesh.local_patches:
            values = rng.normal(size=patch.field("u").local.shape).astype(dtype)
            patch.field("u").local[...] = xp.asarray(values) if device else values
        calls.clear()
        with count_transfers() as counter, counted_calls(device):
            mesh.restrict("u")
            mesh.exchange_halos("u")
        assert not calls, (ndim, levels, calls)
        if device:
            assert not counter.events, (ndim, levels, counter.events)
        fields += [xp.to_numpy(p.field("u").local_with_halos).copy() for p in mesh.local_patches]
    return fields


for ndim, periodic, levels in product((1, 2, 3), (False, True), (1, 2)):
    for dtype, tolerance in ((np.float64, 1e-12), (np.float32, 1e-6)):
        host = run(ndim, periodic, levels, dtype, False)
        with kernel_testing.fake_cupy_session(), \\
                xp.kernels.use_device_kernel_implementation("cuda"):
            device = run(ndim, periodic, levels, dtype, True)
        for a, b in zip(host, device, strict=True):
            assert np.allclose(b, a, rtol=0, atol=tolerance * max(abs(a).max(), 1.0)), (
                ndim, periodic, levels, dtype)
"""


def test_a_second_halo_fill_and_restriction_build_and_copy_nothing() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(SCHEDULES_CHECK, timeout=900)


def test_the_device_halo_fill_and_restriction_give_what_the_host_ones_give() -> None:
    done = kernel_testing.run_in_fake_cupy_subprocess(
        "import cunumpy as xp\n"
        "from cunumpy import kernel_testing\n"
        "from patchwork.tests.unit._device_halos_job import main\n"
        "with kernel_testing.fake_cupy_session(), \\\n"
        "        xp.kernels.use_device_kernel_implementation('cuda'):\n"
        "    main()\n",
        timeout=900,
    )
    assert "DEVICE_HALOS_OK 158 cases" in done.stdout


MARKERS_CHECK = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from cunumpy.profiling import count_transfers

from patchwork import AMRHierarchy
from patchwork.mesh import hierarchy

uploads = []


def run(ndim, periodic, dtype, device, active="cupy"):
    mesh = AMRHierarchy(
        base_shape=(12,) * ndim,
        base_boxes=[((0, 4),) + ((0, 12),) * (ndim - 1), ((8, 12),) + ((0, 12),) * (ndim - 1)],
        bounds=((-0.3, 0.7),) * ndim,
        periodic=(False,) + (periodic,) * (ndim - 1),
    )
    mesh.add_patch(level=1, box=((2, 8),) + ((4, 12),) * (ndim - 1))
    mesh.allocate_field("q", centering="node", halo=1)
    rng = np.random.default_rng(3)
    x = rng.uniform(-0.3, 0.7, (ndim, 400))
    x[:, :12] = np.array(mesh.spacing(1))[:, None] * np.arange(12, 24) - 0.3  # on faces
    x[0, 12:15] = -0.3, 0.7, 0.2
    x[-1, 15:20] = np.nan, np.inf, 1.4, 1e30, -1e30  # outside, or around the period
    x, q = x.astype(dtype), rng.normal(size=400)
    results = []

    def step(positions, charge):
        with xp.use_backend(active if device else "numpy"):
            mesh.deposit(*positions, charge, "q")
            found = [mesh.interpolate(*positions, "q")]
        assert all(xp.is_gpu(f) == device for f in found)
        found += [patch.field("q").local_with_halos for patch in mesh.local_patches]
        assert all(xp.is_gpu(f) == device for f in found)
        results.extend(xp.to_numpy(f).copy() for f in found)

    if not device:
        step(x, q)
        step(x[:, ::-1], q)
    else:
        a, b = xp.asarray(x), xp.asarray(q)
        turned = xp.asarray(np.ascontiguousarray(x[:, ::-1]))
        step(a, b)
        uploads.clear()
        with count_transfers() as counter:
            with xp.use_backend(active):
                mesh.deposit(*turned, b, "q")
                mesh.interpolate(*turned, "q")
        assert not uploads and not counter.events, (uploads, counter.events)
        step(turned, b)
        # rows further apart than they are long are read in place, others are joined
        wide = xp.zeros((ndim, 500))
        wide[:, 50:450] = a
        rows = tuple(wide[:, 50:450])
        matrix = mesh._point_matrix(rows)
        assert matrix.data.ptr == rows[0].data.ptr and matrix.shape == (ndim, 400)
        joined = mesh._point_matrix(tuple(xp.zeros(5) + k for k in range(ndim)))
        assert np.array_equal(xp.to_numpy(joined), np.arange(ndim)[:, None] * np.ones(5))
        nothing = tuple(a[:, :0])
        assert mesh.interpolate(*nothing, "q").shape == (0,)
    # a new patch: the tables are made again
    mesh.add_patch(level=1, box=((16, 20),) + ((4, 12),) * (ndim - 1))
    step(*((xp.asarray(x), xp.asarray(q)) if device else (x, q)))
    return results


def counted(function):
    def upload(values, *args, **kwargs):
        if isinstance(values, np.ndarray):
            uploads.append(values.nbytes)
        return function(values, *args, **kwargs)
    return upload


def forbidden(*args, **kwargs):
    raise AssertionError("the general path ran")


for ndim in (1, 2, 3):
    for periodic in (False, True):
        for dtype in (np.float64, np.float32):
            host = run(ndim, periodic, dtype, False)
            with kernel_testing.fake_cupy_session(), \\
                    xp.kernels.use_device_kernel_implementation("cuda"):
                import cupy
                kept, general = cupy.asarray, hierarchy.AMRHierarchy._linear_corners
                cupy.asarray = counted(kept)
                hierarchy.AMRHierarchy._linear_corners = forbidden
                try:
                    device = run(ndim, periodic, dtype, True)
                finally:
                    cupy.asarray = kept
                    hierarchy.AMRHierarchy._linear_corners = general
            assert len(host) == len(device)
            for a, b in zip(host, device, strict=True):
                assert np.allclose(b, a, rtol=0, atol=1e-12 * max(abs(a).max(), 1.0)), (
                    ndim, periodic, dtype)
"""


def test_a_second_deposit_and_gather_copy_nothing() -> None:
    """One kernel call on the device gives the host's fields and values."""
    kernel_testing.run_in_fake_cupy_subprocess(MARKERS_CHECK, timeout=900)


def test_the_cuda_stencil_kernels_give_what_the_host_ones_give() -> None:
    """The three matrix-free multigrid kernels on the real GPU against the host."""
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy cannot compile CUDA kernels")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    import cunumpy as xp

    from patchwork import NodalPoisson
    from patchwork.solvers.multigrid import MultigridBackend
    from patchwork.solvers.stencil_multigrid import INTERVAL, StencilMultigrid
    from patchwork.tests.unit.test_stencil_multigrid import nested

    def on_gpu(arguments: tuple) -> tuple:
        return tuple(
            cupy.asarray(a) if isinstance(a, np.ndarray) else a for a in arguments
        )

    rng = np.random.default_rng(11)
    for ndim in (2, 3):
        mesh = nested(ndim, 8 if ndim == 3 else 12, levels=2)
        solver = NodalPoisson(
            mesh, backend=MultigridBackend(coarsest_unknowns=30, matrix_free=True)
        )
        assert isinstance(solver.solver, StencilMultigrid)
        levels = solver.solver.levels_of_nodes
        args = levels.arguments

        # the operator (what 0)
        x, out = rng.standard_normal(levels.size), np.zeros(levels.size)
        host = (x.copy(), out.copy())
        stencil_apply.kernel(*args, 0, 0, *host)
        device_args = on_gpu((*args, 0, 0, x.copy(), out.copy()))
        with xp.kernels.use_device_kernel_implementation("cuda"):
            stencil_apply.kernel(*device_args)
        cupy.cuda.Stream.null.synchronize()
        assert xp.is_gpu(device_args[-1])
        for name, a, b in zip(
            ("x", "out"), host, (device_args[-2], device_args[-1]), strict=True
        ):
            scale = max(np.abs(a).max(initial=0.0), 1.0)
            assert np.allclose(cupy.asnumpy(b), a, rtol=0, atol=1e-9 * scale), (
                ndim,
                name,
            )

        # both halves of the V-cycle in double and single precision
        for kind, tolerance in ((np.float64, 1e-9), (np.float32, 1e-4)):
            xs = rng.standard_normal(levels.vector_size).astype(kind)
            bs = rng.standard_normal(levels.vector_size).astype(kind)
            for up in (0, 1):
                step = np.zeros(levels.size, dtype=kind)
                rest = np.zeros(levels.size, dtype=kind)
                host = (xs.copy(), bs.copy(), step.copy(), rest.copy())
                device = (xs.copy(), bs.copy(), step.copy(), rest.copy())
                stencil_cycle.kernel(*args, up, 2, *INTERVAL, *host)
                device_args = on_gpu((*args, up, 2, *INTERVAL, *device))
                with xp.kernels.use_device_kernel_implementation("cuda"):
                    stencil_cycle.kernel(*device_args)
                cupy.cuda.Stream.null.synchronize()
                assert xp.is_gpu(device_args[-1])
                for name, a, b in zip(
                    ("xs", "bs", "step", "rest"),
                    host,
                    device_args[-4:],
                    strict=True,
                ):
                    scale = max(np.abs(a).max(initial=0.0), 1.0)
                    assert np.allclose(
                        cupy.asnumpy(b), a, rtol=0, atol=tolerance * scale
                    ), (ndim, kind, up, name)

        # one conjugate-gradient step
        z = rng.standard_normal(levels.size)
        direction, image, x, residual = (
            rng.standard_normal(levels.size) for _ in range(4)
        )
        sums = np.array([1.5, 0.0, 0.0])
        host = tuple(v.copy() for v in (z, direction, image, x, residual, sums))
        device = tuple(v.copy() for v in (z, direction, image, x, residual, sums))
        stencil_cg.kernel(*args, 0.25, *host)
        device_args = on_gpu((*args, 0.25, *device))
        with xp.kernels.use_device_kernel_implementation("cuda"):
            stencil_cg.kernel(*device_args)
        cupy.cuda.Stream.null.synchronize()
        assert xp.is_gpu(device_args[-1])
        for name, a, b in zip(
            ("direction", "image", "x", "residual", "sums"),
            host[1:],
            device_args[-5:],
            strict=True,
        ):
            scale = max(np.abs(a).max(initial=0.0), 1.0)
            assert np.allclose(cupy.asnumpy(b), a, rtol=0, atol=1e-9 * scale), (
                ndim,
                name,
            )


def test_the_device_cycle_runs_as_captured_cuda_graphs() -> None:
    """The device V-cycle is a CUDA graph that replays its new input."""
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy has no CUDA graphs")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    import cunumpy as xp

    if not xp.is_gpu(xp.zeros(1)):  # graphs are captured on the CuPy backend only
        pytest.skip("run with CUNUMPY_BACKEND=cupy")

    from patchwork import AMRHierarchy, NodalPoisson
    from patchwork.solvers import multigrid
    from patchwork.solvers.multigrid import MultigridBackend

    mesh = AMRHierarchy(base_shape=(16, 16))
    solver = NodalPoisson(
        mesh, backend=MultigridBackend(coarsest_unknowns=5, matrix_free=False)
    )
    source = np.random.default_rng(3).standard_normal(solver.nodes.num_nodes)
    host = solver.solve(source)
    device = solver.solve(cupy.asarray(source))
    assert isinstance(device, cupy.ndarray)
    kept = cupy.asnumpy(device).copy()
    np.testing.assert_allclose(kept, host, rtol=0, atol=1e-9 * abs(host).max())
    cycle = solver.solver._device_cycle
    assert cycle is not None
    assert cycle._graph is not None and cycle._graph.captured
    assert cycle._graph_down is None and cycle._graph_up is None

    other = np.random.default_rng(4).standard_normal(solver.nodes.num_nodes)
    expected = solver.solve(other)
    again = solver.solve(cupy.asarray(other))
    np.testing.assert_allclose(
        cupy.asnumpy(again), expected, rtol=0, atol=1e-9 * abs(expected).max()
    )
    np.testing.assert_array_equal(cupy.asnumpy(device), kept)

    # a coarsest level solved on the host leaves the two ways as graphs around it
    limit, multigrid.DENSE_COARSEST = multigrid.DENSE_COARSEST, 0
    try:
        large = NodalPoisson(
            mesh, backend=MultigridBackend(coarsest_unknowns=5, matrix_free=False)
        )
        expected = large.solve(source)
        device = large.solve(cupy.asarray(source))
        assert isinstance(device, cupy.ndarray)
        np.testing.assert_allclose(
            cupy.asnumpy(device), expected, rtol=0, atol=1e-9 * abs(expected).max()
        )
        cycle = large.solver._device_cycle
        assert cycle is not None and callable(cycle._coarsest)
        assert cycle._graph is None
        assert cycle._graph_down.captured and cycle._graph_up.captured
    finally:
        multigrid.DENSE_COARSEST = limit


FFT_BY_AXIS_CHECK = """
import itertools

import cunumpy as xp
import numpy as np
from cunumpy import kernel_testing

from patchwork.solvers.backends import FFTSolver

FFTSolver.EXTENSION_LIMIT = 0  # as on large grids: one axis after the other
unknowns = {"periodic": 0, "dirichlet": -1, "neumann": 1}
cells, spacing = (8, 6, 5), (0.5, 0.25, 0.2)
checked = 0
for kinds in itertools.product(unknowns, repeat=3):
    shape = tuple(n + unknowns[kind] for n, kind in zip(cells, kinds))
    volumes = np.full(shape, np.prod(spacing))
    for axis, kind in enumerate(kinds):
        if kind == "neumann":  # half a cell at the walls
            sides = np.moveaxis(volumes, axis, 0)
            sides[0] *= 0.5
            sides[-1] *= 0.5
    solver = FFTSolver(shape, kinds, cells, spacing, volumes.ravel())
    if solver.extends:  # at most one axis with walls: never by axis
        continue
    source = np.random.default_rng(3).normal(size=volumes.size)
    if "dirichlet" not in kinds:
        source -= source.mean()  # singular: only such a source has a solution
    host = solver.solve(source)
    with kernel_testing.fake_cupy_session():
        device = solver.solve(xp.asarray(source))
        assert xp.is_gpu(device)
        device = xp.to_numpy(device)
    assert np.abs(host).max() > 1e-3
    np.testing.assert_allclose(device, host, rtol=0, atol=1e-12 * np.abs(host).max())
    checked += 1
print("FFT_BY_AXIS_OK", checked)
"""


def test_the_transforms_by_axis_on_the_device_give_what_the_host_gives() -> None:
    """All 20 mixes of sides with walls along two or three axes."""
    done = kernel_testing.run_in_fake_cupy_subprocess(FFT_BY_AXIS_CHECK, timeout=300)
    assert "FFT_BY_AXIS_OK 20" in done.stdout
