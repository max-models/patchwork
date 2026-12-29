"""The solver backends: the same operator, solved with an LU, the FFT or PETSc."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse.linalg

from patchwork import (
    AMRHierarchy,
    AutoBackend,
    Backend,
    CompositeEdges,
    CompositeNodes,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedNeumann,
    FFTBackend,
    LUBackend,
    Neumann,
    NodalPoisson,
    PetscBackend,
)
from patchwork.solvers import backends
from patchwork.solvers.backends import (
    CapacitanceSolver,
    FFTSolver,
    LaggedLU,
    TridiagonalLU,
    backend_of,
)


def _mesh(shape, periodic=None) -> AMRHierarchy:
    """A uniform mesh on a box with unequal sides and spacings."""
    bounds = tuple((0.0, 1.0 + 0.3 * axis) for axis in range(len(shape)))
    return AMRHierarchy(base_shape=shape, bounds=bounds, periodic=periodic)


CASES = {
    "1d dirichlet": (
        (17,),
        (False,),
        {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(lambda x: 3.0 * x)},
    ),
    "2d dirichlet": (
        (20, 13),
        (False, False),
        {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(lambda x, y: y)},
    ),
    "2d dirichlet x, periodic y": (
        (20, 13),
        (False, True),
        {
            "x_lower": Dirichlet(-2.0),
            "x_upper": Dirichlet(lambda x, y: np.sin(2.0 * np.pi * y / 1.3)),
        },
    ),
    "2d periodic x, dirichlet y": (
        (16, 9),
        (True, False),
        {"y_lower": Dirichlet(0.2), "y_upper": Dirichlet(lambda x, y: x)},
    ),
    "2d dirichlet x, neumann y": (
        (20, 13),
        (False, False),
        {"y_lower": Neumann(1.0), "y_upper": Neumann(lambda x, y: x * x)},
    ),
    "2d neumann x, dirichlet y": (
        (11, 12),
        (False, False),
        {"x_lower": Neumann(0.5), "x_upper": Neumann(0.0)},
    ),
    "3d dirichlet x, periodic y, neumann z": (
        (9, 8, 7),
        (False, True, False),
        {
            "x_lower": Dirichlet(1.0),
            "x_upper": Dirichlet(lambda x, y, z: z),
            "z_lower": Neumann(0.5),
            "z_upper": Neumann(0.0),
        },
    ),
}


@pytest.fixture(params=["dense", "transforms"])
def fft_path(request, monkeypatch) -> str:
    """Both paths of `FFTSolver`: the dense matrices and the transforms."""
    if request.param == "transforms":
        monkeypatch.setattr(FFTSolver, "DENSE_AXIS_LIMIT", 0)
    else:
        monkeypatch.setattr(backends, "_kernel_threads", lambda: 2)
    return request.param


@pytest.mark.parametrize("case", CASES)
def test_the_fft_gives_the_lu_solution_to_round_off(case: str, fft_path: str) -> None:
    shape, periodic, faces = CASES[case]
    mesh = _mesh(shape, periodic)
    direct = NodalPoisson(mesh, faces=faces)
    fast = NodalPoisson(mesh, faces=faces, nodes=direct.nodes, backend="fft")
    source = np.random.default_rng(0).standard_normal(direct.nodes.num_nodes)

    expected = direct.solve(source)
    found = fast.solve(source)

    assert isinstance(fast.solver, FFTSolver)
    dense = fast.solver._dense is not None
    assert dense == (fft_path == "dense" and len(shape) > 1)
    assert np.abs(found - expected).max() < 1e-13 * np.abs(expected).max()
    charge = direct.nodes.volumes * source
    assert (
        np.abs(fast.solve(charge=charge) - expected).max()
        < 1e-13 * np.abs(expected).max()
    )


@pytest.mark.parametrize(
    ("shape", "periodic", "neumann"),
    [
        ((16,), (True,), False),
        ((12, 10), (True, True), False),
        ((15,), (False,), True),
        ((12, 10), (False, False), True),
        ((12, 10), (True, False), True),
        ((6, 5, 4), (True, False, False), True),
        ((6, 5, 4), (True, True, True), False),
    ],
)
def test_the_fft_solves_a_singular_operator_for_the_zero_mean_solution(
    shape, periodic, neumann, fft_path
) -> None:
    mesh = _mesh(shape, periodic)
    faces = (
        {
            face: Neumann(0.0)
            for face in (
                f"{axis}_{side}" for axis in "xyz" for side in ("lower", "upper")
            )
        }
        if neumann
        else {}
    )
    faces = {
        face: condition
        for face, condition in faces.items()
        if face[0] in "xyz"[: len(shape)] and not periodic["xyz".index(face[0])]
    }
    with pytest.raises(ValueError, match="singular"):
        NodalPoisson(mesh, faces=faces)
    solver = NodalPoisson(mesh, faces=faces, backend="fft")
    volumes = solver.nodes.volumes
    source = np.random.default_rng(1).standard_normal(volumes.size)
    source -= volumes @ source / volumes.sum()  # the solvable part

    potential = solver.solve(source)

    residual = solver.matrix @ potential - solver.load @ source
    assert np.abs(residual).max() < 1e-12 * np.abs(solver.load @ source).max()
    assert abs(volumes @ potential) < 1e-12 * np.abs(potential).max()


def test_the_spectral_fft_inverts_the_exact_laplacian_of_a_mode() -> None:
    mesh = _mesh((32, 16), (True, True))
    solver = NodalPoisson(mesh, backend=FFTBackend(spectral=True))
    x, y = solver.nodes.coordinates.T
    kx, ky = 2.0 * np.pi * 3, 2.0 * np.pi * 2 / 1.3
    mode = np.sin(kx * x) * np.cos(ky * y)

    potential = solver.solve((kx**2 + ky**2) * mode)

    assert np.abs(potential - mode).max() < 1e-13


def test_the_fft_runs_in_threads() -> None:
    shape, periodic, faces = CASES["2d dirichlet x, periodic y"]
    mesh = _mesh(shape, periodic)
    one = NodalPoisson(mesh, faces=faces, backend="fft")
    two = NodalPoisson(mesh, faces=faces, backend=FFTBackend(workers=2))
    source = np.random.default_rng(2).standard_normal(one.nodes.num_nodes)
    expected = one.solve(source)
    assert np.abs(expected - two.solve(source)).max() < 1e-13 * np.abs(expected).max()


def _disc(points: np.ndarray) -> np.ndarray:
    return (points[0] - 0.5) ** 2 + (points[1] - 0.5) ** 2 < 0.04


def _slab(points: np.ndarray) -> np.ndarray:
    return np.abs(points[0] - 0.5) < 0.1


def _ball(points: np.ndarray) -> np.ndarray:
    return sum((points[axis] - 0.45) ** 2 for axis in range(len(points))) < 0.06


def _refined() -> AMRHierarchy:
    mesh = _mesh((8, 8))
    mesh.add_patch(level=1, box=((4, 12), (4, 12)))
    return mesh


@pytest.mark.parametrize(
    ("mesh", "faces", "embedded", "reason"),
    [
        (lambda: _mesh((8,)), {}, [EmbeddedDirichlet(_slab, 1.0)], "2D and 3D"),
        (
            lambda: _mesh((8, 8), (True, False)),
            {"y_lower": Neumann(0.0), "y_upper": Neumann(0.0)},
            [EmbeddedDirichlet(_disc, 1.0)],
            "Dirichlet axis",
        ),
        (
            lambda: _refined(),
            {},
            [],
            "uniform mesh",
        ),
        (
            lambda: AMRHierarchy(
                base_shape=(8, 8), base_boxes=[((0, 4), (0, 8)), ((4, 8), (0, 4))]
            ),
            {},
            [],
            "fills its box",
        ),
        (lambda: _mesh((8, 8)), {"x_lower": Neumann(0.0)}, [], "same kind"),
        (
            lambda: AMRHierarchy(
                base_shape=(8, 8),
                bounds=((0.0, 1.0), (0.0, 1.0)),
                geometry="cylindrical",
            ),
            {},
            [],
            "Cartesian",
        ),
    ],
)
def test_the_fft_refuses_what_it_cannot_solve(mesh, faces, embedded, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        NodalPoisson(mesh(), faces=faces, embedded=embedded, backend="fft")


def test_spectral_needs_every_axis_periodic() -> None:
    with pytest.raises(ValueError, match="spectral"):
        NodalPoisson(_mesh((8, 8), (False, True)), backend=FFTBackend(spectral=True))


def test_auto_takes_the_fft_where_it_applies_and_the_lu_elsewhere() -> None:
    shape, periodic, faces = CASES["2d dirichlet x, periodic y"]
    uniform = NodalPoisson(_mesh(shape, periodic), faces=faces, backend="auto")
    refined = NodalPoisson(_refined(), backend="auto")
    singular = _mesh((8,), (True,))

    assert isinstance(uniform.solver, FFTSolver)
    assert not isinstance(refined.solver, FFTSolver)
    assert isinstance(NodalPoisson(singular, backend="auto").solver, FFTSolver)
    # a singular operator the FFT cannot take falls to the LU, which refuses it
    neumann = {face: Neumann(0.0) for face in ("x_lower", "x_upper")}
    refined_line = AMRHierarchy(base_shape=(8,))
    refined_line.add_patch(level=1, box=((4, 8),))
    with pytest.raises(ValueError, match="singular"):
        NodalPoisson(refined_line, faces=neumann, backend="auto")


def test_backends_by_name_and_by_instance() -> None:
    assert isinstance(backend_of("lu"), LUBackend)
    assert isinstance(backend_of("fft"), FFTBackend)
    assert isinstance(backend_of("auto"), AutoBackend)
    assert isinstance(backend_of("petsc"), PetscBackend)
    assert backend_of("multigrid").name == "multigrid"
    assert backend_of("distributed-multigrid").name == "distributed-multigrid"
    custom = FFTBackend(workers=1)
    assert backend_of(custom) is custom
    assert "workers=1" in repr(custom)
    assert "rtol=1e-08" in repr(PetscBackend(rtol=1e-8))
    assert repr(LUBackend()) == "LUBackend()"
    with pytest.raises(ValueError, match="backend"):
        backend_of("mumps")
    with pytest.raises(NotImplementedError):
        Backend().setup(NodalPoisson(_mesh((4,))).system)


def test_every_backend_name_works_in_a_fresh_process() -> None:
    """The multigrid modules register themselves on import; a lookup imports them."""
    script = (
        "from patchwork import AMRHierarchy, NodalPoisson\n"
        "for name in ('multigrid', 'distributed-multigrid'):\n"
        "    solver = NodalPoisson(AMRHierarchy(base_shape=(8, 8)), backend=name)\n"
        "    assert solver.backend.name == name\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_mesh_without_unknowns_needs_no_backend() -> None:
    solver = NodalPoisson(_mesh((1,)), backend="fft")
    assert solver.solver is None
    assert solver.solve(np.ones(2)) == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize("body", [False, True])
def test_a_line_is_factorized_as_a_tridiagonal_matrix(body: bool) -> None:
    embedded = (
        [EmbeddedDirichlet(lambda points: np.abs(points[0] - 0.61) < 0.13, 2.0)]
        if body
        else []
    )
    faces = {"x_lower": Dirichlet(1.0), "x_upper": Neumann(0.5)}
    solver = NodalPoisson(_mesh((40,)), faces=faces, embedded=embedded)
    rhs = np.random.default_rng(3).standard_normal(solver.free.size)

    assert isinstance(solver.solver, TridiagonalLU)
    # Shortley-Weller rows next to a body are not symmetric: the pivoted LU
    assert solver.solver.symmetric is not body
    expected = scipy.sparse.linalg.spsolve(solver.matrix.tocsc(), rhs)
    assert (
        np.abs(solver.solver.solve(rhs) - expected).max()
        < 1e-12 * np.abs(expected).max()
    )
    assert isinstance(NodalPoisson(_mesh((40,)), backend="auto").solver, TridiagonalLU)


@pytest.mark.parametrize("cells", [2, 3, 4])
def test_a_line_with_a_few_unknowns_next_to_a_body(cells: int) -> None:
    body = EmbeddedDirichlet(lambda points: points[0] > 0.9, 2.0)  # one cut edge
    solver = NodalPoisson(_mesh((cells,)), embedded=[body])
    assert solver.free.size == cells - 1
    if cells > 2:  # the row next to the body
        assert solver.matrix[-1, -2] != solver.matrix[-2, -1]
    exact = 2.0 / 0.9 * solver.nodes.coordinates[solver.free, 0]
    assert solver.solve(np.zeros(cells + 1))[solver.free] == pytest.approx(exact)


COEFFICIENTS = {
    "number": lambda n: {"coefficient": 4.0},
    "same per cell": lambda n: {"coefficient": np.full(n.cell_corners.shape[0], 0.5)},
    "varying": lambda n: {"coefficient": 1.0 + np.arange(n.cell_corners.shape[0])},
    "per axis": lambda n: {
        "coefficient": np.tile(1.0 + np.arange(n.ndim), (n.cell_corners.shape[0], 1))
    },
}


@pytest.mark.parametrize("name", COEFFICIENTS)
@pytest.mark.parametrize("backend", ["auto", "fft"])
@pytest.mark.parametrize("shape", [(9,), (9, 6), (6, 5, 4)])
def test_the_fft_does_not_drop_a_coefficient(shape, backend, name) -> None:
    mesh = _mesh(shape)
    nodes = CompositeNodes(mesh)
    options = COEFFICIENTS[name](nodes)
    faces = {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(-0.5)}
    source = np.random.default_rng(5).standard_normal(nodes.num_nodes)
    expected = NodalPoisson(mesh, nodes=nodes, faces=faces, **options).solve(source)
    varies = name == "varying" or (name == "per axis" and len(shape) > 1)

    if backend == "fft" and varies:
        with pytest.raises(ValueError, match="one number everywhere"):
            NodalPoisson(mesh, nodes=nodes, faces=faces, backend=backend, **options)
        return
    solver = NodalPoisson(mesh, nodes=nodes, faces=faces, backend=backend, **options)

    if len(shape) > 1:
        assert isinstance(solver.solver, FFTSolver) is not varies
    assert solver.solve(source) == pytest.approx(expected, rel=1e-10)
    # a coefficient that is set later, and one that is taken away
    later = NodalPoisson(mesh, nodes=nodes, faces=faces, backend=backend)
    plain = later.solve(source)
    later.set_coefficient(**options)
    assert later.solve(source) == pytest.approx(expected, rel=1e-10)
    later.set_coefficient(None)
    assert later.solve(source) == pytest.approx(plain, rel=1e-10)


def test_the_fft_takes_a_constant_edge_coefficient_and_refuses_another() -> None:
    mesh = _mesh((8, 7))
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    source = np.random.default_rng(6).standard_normal(nodes.num_nodes)
    values = np.full(edges.num_edges, 3.0)
    solver = NodalPoisson(
        mesh, nodes=nodes, edges=edges, backend="fft", edge_coefficient=values
    )
    plain = NodalPoisson(mesh, nodes=nodes).solve(source)
    assert solver.solve(source) == pytest.approx(plain / 3.0, rel=1e-10)
    values[4] = 2.0
    with pytest.raises(ValueError, match="one number everywhere"):
        solver.set_coefficient(edge_coefficient=values)


def test_a_periodic_box_takes_a_constant_coefficient() -> None:
    mesh = _mesh((8, 6), (True, True))
    source = np.random.default_rng(7).standard_normal(48)
    plain = NodalPoisson(mesh, backend="fft").solve(source)
    for backend in ("fft", "auto"):
        scaled = NodalPoisson(mesh, backend=backend, coefficient=8.0).solve(source)
        assert scaled == pytest.approx(plain / 8.0, rel=1e-10)


def test_a_periodic_line_with_a_body_is_not_tridiagonal() -> None:
    body = EmbeddedDirichlet(lambda points: np.abs(points[0] - 0.5) < 0.1, 1.0)
    solver = NodalPoisson(_mesh((16,), (True,)), embedded=[body], backend="auto")
    assert not isinstance(solver.solver, TridiagonalLU | FFTSolver)


AMG = pytest.mark.skipif(
    __import__("importlib").util.find_spec("pyamg") is None, reason="needs pyamg"
)


def _sphere_case(ndim: int, reaction: float | None = None):
    """A body at 1 V in a box at 0 V (2D: a disc), with a source, LU and AMG."""
    from patchwork import AMGBackend

    shape = (24,) * ndim
    bounds = tuple((-1.0, 1.0) for _ in range(ndim))
    faces = {
        f"{axis}_{side}": Dirichlet(0.0)
        for axis in "xyz"[:ndim]
        for side in ("lower", "upper")
    }

    def body(points):
        return np.sum(np.asarray(points) ** 2, axis=0) < 0.3**2

    solutions = []
    for backend in (LUBackend(), AMGBackend(rtol=1e-12)):
        solver = NodalPoisson(
            AMRHierarchy(base_shape=shape, bounds=bounds),
            faces=faces,
            embedded=[EmbeddedDirichlet(body, 1.0)],
            backend=backend,
        )
        if reaction is not None:
            solver.set_reaction(reaction)
        source = np.cos(np.asarray(solver.nodes.coordinates)[:, 0])
        solutions.append((solver, solver.solve(source)))
    return solutions


@AMG
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("reaction", [None, 40.0])
def test_amg_solves_as_the_lu(ndim, reaction) -> None:
    (_, direct), (solver, amg) = _sphere_case(ndim, reaction)
    np.testing.assert_allclose(amg, direct, rtol=0.0, atol=1e-9)
    assert 0 < solver.solver.iterations < 40  # the V-cycle preconditions well


@AMG
def test_the_amg_preconditioner_serves_a_nearby_operator() -> None:
    from patchwork import AMGSolver

    (_, _), (solver, _) = _sphere_case(3)
    assert isinstance(solver.solver, AMGSolver)
    # the Laplacian's V-cycle preconditions GMRES on the operator with a reaction term
    nearby = solver.stiffness + scipy.sparse.diags(
        np.full(solver.unknowns.size, 5.0) * solver.volumes[solver.unknowns]
    )
    b = np.ones(solver.unknowns.size)
    x, info = scipy.sparse.linalg.gmres(
        nearby, b, M=solver.solver.preconditioner, rtol=1e-10, restart=40, maxiter=2
    )
    assert info == 0
    np.testing.assert_allclose(nearby @ x, b, atol=1e-8)


@AMG
def test_amg_refuses_a_singular_operator_and_reports_a_failed_solve() -> None:
    from patchwork import AMGBackend, AMGSolver

    with pytest.raises(ValueError, match="singular"):
        neumann = {
            f"{axis}_{side}": Neumann(0.0)
            for axis in "xy"
            for side in ("lower", "upper")
        }
        NodalPoisson(AMRHierarchy(base_shape=(8, 8)), faces=neumann, backend="amg")
    assert backend_of("amg").name == "amg"
    assert "rtol=1e-06" in repr(AMGBackend(rtol=1e-6))
    hard = AMGSolver(scipy.sparse.random(30, 30, 0.2, random_state=0) + scipy.sparse.eye(30) * 1e-3,
                     symmetric=False, rtol=1e-14, max_iterations=50)  # fmt: skip
    with pytest.raises(RuntimeError, match="did not reach"):
        hard.solve(np.ones(30))
    np.testing.assert_array_equal(hard.solve(np.zeros(30)), 0.0)
    assert hard.iterations == 0


def test_the_fft_keeps_the_transforms_on_one_thread(monkeypatch) -> None:
    shape, periodic, faces = CASES["2d dirichlet x, periodic y"]
    monkeypatch.setattr(backends, "_kernel_threads", lambda: 1)
    solver = NodalPoisson(_mesh(shape, periodic), faces=faces, backend="fft").solver
    assert isinstance(solver, FFTSolver)
    assert solver._dense is None


@pytest.mark.parametrize(
    ("loaded", "setting", "threads"), [(6, "3", 6), (None, "3,2", 3), (None, "", 5)]
)
def test_kernel_threads_reads_the_runtime_then_the_environment(
    monkeypatch, loaded, setting, threads
) -> None:
    import cunumpy.threads  # noqa: PLC0415

    monkeypatch.setattr(cunumpy.threads, "openmp_threads", lambda: loaded)
    monkeypatch.setenv("OMP_NUM_THREADS", setting)
    monkeypatch.setattr(backends.os, "cpu_count", lambda: 5)
    assert backends._kernel_threads() == threads


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_solve_plain_into_gives_the_reduced_solution(dtype, monkeypatch) -> None:
    """One pass each way: the potential of ``load @ source + constant``, in the output's type."""
    monkeypatch.setattr(backends, "_kernel_threads", lambda: 2)
    faces = {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(lambda x, y, z: y + z)}
    mesh = _mesh((9, 8, 7), (False, True, True))
    poisson = NodalPoisson(mesh, faces=faces, backend="fft")
    load = poisson.load.tocsr()
    weights = np.ascontiguousarray(load.data, dtype=float)
    n = poisson.nodes.num_nodes
    charge = np.random.default_rng(1).standard_normal(n).astype(dtype)
    start = int(load.indices[0])
    source = np.zeros(n)
    source[start : start + weights.size] = charge[start : start + weights.size]
    expected = poisson.solve_reduced(load @ source + poisson.constant)

    out = np.full(n, np.nan, dtype=dtype)
    assert poisson.solve_plain_into(out, charge, weights)
    tolerance = 1e-5 if dtype == np.float32 else 1e-13
    assert np.abs(out - expected).max() < tolerance * np.abs(expected).max()
    # the prescribed values outside the unknowns
    assert np.array_equal(out[:start], poisson._values[:start].astype(dtype))


def test_solve_plain_into_declines_what_it_does_not_take(monkeypatch) -> None:
    faces = {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(0.0)}
    mesh = _mesh((9, 8, 7), (False, True, True))
    monkeypatch.setattr(backends, "_kernel_threads", lambda: 2)
    poisson = NodalPoisson(mesh, faces=faces, backend="fft")
    n = poisson.nodes.num_nodes
    weights = np.ones(poisson.constant.size)
    good = np.zeros(n)
    assert not poisson.solve_plain_into(np.zeros(n, dtype=np.int32), good, weights)
    assert not poisson.solve_plain_into(good[::2], good, weights)
    assert not poisson.solve_plain_into(good, np.zeros(n + 1), weights)
    monkeypatch.setattr(FFTSolver, "DENSE_AXIS_LIMIT", 0)
    transforms = NodalPoisson(mesh, faces=faces, backend="fft")
    assert not transforms.solve_plain_into(good.copy(), good, weights)
    assert not NodalPoisson(mesh, faces=faces).solve_plain_into(
        good.copy(), good, weights
    )


@pytest.mark.parametrize("case", [case for case in CASES if not case.startswith("1d")])
@pytest.mark.parametrize("kind", ["dirichlet", "neumann"])
def test_the_fft_with_a_body_gives_the_lu_solution_to_round_off(
    case: str, kind: str, fft_path: str
) -> None:
    shape, periodic, faces = CASES[case]
    shape = tuple(2 * n for n in shape)
    if kind == "dirichlet":
        body = EmbeddedDirichlet(_ball, 1.5)
    else:
        body = EmbeddedNeumann(_ball, 0.7)
    mesh = _mesh(shape, periodic)
    direct = NodalPoisson(mesh, faces=faces, embedded=[body])
    fast = NodalPoisson(
        mesh, faces=faces, embedded=[body], nodes=direct.nodes, backend="fft"
    )
    source = np.random.default_rng(3).standard_normal(direct.nodes.num_nodes)

    expected = direct.solve(source)
    found = fast.solve(source)

    assert isinstance(fast.solver, CapacitanceSolver)
    assert 0 < fast.solver.rows.size < fast.solver.size // 4
    # the dense eigenvectors are exact to a few 1e-13; the correction amplifies that
    assert np.abs(found - expected).max() < 1e-10 * np.abs(expected).max()


def test_the_box_green_function_by_images_is_the_inverse_stencil() -> None:
    kinds = ("dirichlet", "neumann", "periodic")
    cells, spacing = (6, 5, 4), (0.3, 0.2, 0.25)
    ranges = backends._box_ranges(kinds, cells)
    shape = tuple(axis.size for axis in ranges)
    lattice = np.stack(
        [axis.ravel() for axis in np.meshgrid(*ranges, indexing="ij")], axis=1
    )
    volumes = np.ones(lattice.shape[0])
    stencil = backends._box_operator(kinds, shape, spacing, volumes).toarray()
    green = backends._box_green(kinds, cells, spacing, lattice, lattice)
    assert np.abs(stencil @ green - np.eye(len(green))).max() < 1e-10


def test_auto_takes_the_fft_with_a_body_above_the_limit_of_the_lu(monkeypatch) -> None:
    faces = {"x_lower": Dirichlet(0.0)}
    small = NodalPoisson(
        _mesh((16, 16)),
        faces=faces,
        embedded=[EmbeddedDirichlet(_disc, 1.0)],
        backend="auto",
    )
    assert not isinstance(small.solver, CapacitanceSolver)
    monkeypatch.setattr(backends, "AUTO_LU_UNKNOWNS", 100)
    large = NodalPoisson(
        _mesh((16, 16)),
        faces=faces,
        embedded=[EmbeddedDirichlet(_disc, 1.0)],
        backend="auto",
    )
    assert isinstance(large.solver, CapacitanceSolver)
    monkeypatch.setattr(backends, "CAPACITANCE_MAX_ROWS_PER_ROOT", 0.2)
    many = NodalPoisson(
        _mesh((16, 16)),
        faces=faces,
        embedded=[EmbeddedDirichlet(_disc, 1.0)],
        backend="auto",
    )
    assert not isinstance(many.solver, CapacitanceSolver)


def _coefficient_case(shape=(24, 20)):
    mesh = _mesh(shape)
    faces = {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(lambda x, y: y)}
    solver = NodalPoisson(mesh, faces=faces, backend="lu")
    centres = solver.nodes.cell_centers
    return solver, centres


def test_a_new_coefficient_keeps_the_lu_factors_while_they_converge() -> None:
    solver, centres = _coefficient_case()
    assert isinstance(solver.solver, LaggedLU)
    right_hand_side = np.cos(3.0 * solver.nodes.coordinates[solver.unknowns, 1])
    factorizations = []
    for k in range(4):
        weight = 1.0 + 0.5 * np.exp(-((centres[:, 0] - 0.4 - 0.01 * k) ** 2) / 0.05)
        solver.set_coefficient(weight)
        lagged = solver.solver.solve(right_hand_side)
        exact = scipy.sparse.linalg.spsolve(solver.matrix.tocsc(), right_hand_side)
        assert np.allclose(lagged, exact, rtol=0.0, atol=1e-9 * np.abs(exact).max())
        factorizations.append(solver.solver.factorizations)
    # the steps after the first move the coefficient a little: no factorization
    assert factorizations[1:] == [factorizations[0]] * 3
    assert 0 < solver.solver.iterations <= backends.LAG_MAX_ITERATIONS
    # two solves of one step: the second also with the kept factors, a matrix too
    both = solver.solver.solve(np.stack([right_hand_side, 2.0 * right_hand_side], 1))
    assert np.allclose(both[:, 1], 2.0 * both[:, 0])


def test_a_far_coefficient_or_new_size_is_factorized_again() -> None:
    solver, centres = _coefficient_case()
    right_hand_side = np.ones(solver.unknowns.size)
    solver.set_coefficient(1.0 + 1.0e4 * (centres[:, 0] > 0.5))
    result = solver.solver.solve(right_hand_side)
    assert solver.solver.factorizations == 2
    assert solver.solver.current and solver.solver.iterations > 0
    exact = scipy.sparse.linalg.spsolve(solver.matrix.tocsc(), right_hand_side)
    assert np.allclose(result, exact, rtol=1e-10, atol=0.0)
    # back to the factorized operator: SuperLU alone
    assert np.array_equal(solver.solver.solve(right_hand_side), result)
    assert solver.solver.iterations == 0
    other = _coefficient_case((10, 9))[0]
    solver.solver.update(other.system)
    assert solver.solver.factorizations == 3 and solver.solver.current
