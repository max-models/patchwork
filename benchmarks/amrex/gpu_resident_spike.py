"""GPU-resident step spike (issue #1605): timings, copies and memory on the RTX PRO 4000.

Prototype only (no library API change): runs halo fill/restriction, linear marker
deposit/gather, locate/key/sort, a NodalPoisson multigrid V-cycle/solve and a 2D
regrid/tag step, on CPU and GPU with the same boxes, markers and field dtype, and
writes one JSON line per measured operation.

GPU timing: CUDA default-stream synchronise before and after the timed call,
``time.perf_counter``; one untimed warm-up before the timed repetitions.
Transfers and cunumpy sync events come from ``cunumpy.profiling.count_transfers``;
device memory from the CuPy pool and ``cudaMemGetInfo``. For the launch/sync
counts, run one filtered operation under Nsight Systems with ``--nsys``:

    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        --trace=cuda -o profile python benchmarks/amrex/gpu_resident_spike.py \
        --filter NAME --nsys
    nsys stats --report cuda_api_sum profile.nsys-rep
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import cunumpy as xp

from patchwork import AMRHierarchy, CompositeNodes, NodalPoisson, gradient_tags
from patchwork.solvers.multigrid import MultigridBackend
from patchwork.spaces.nodes import CompositeNodes as Nodes


def boxes(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    """Boxes covering [lo, hi) with at most size cells per axis."""
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(zip(edges[:-1], edges[1:], strict=True))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def hierarchy(ndim: int, n: int, nlevels: int = 3, *,
              split: bool = True, bounds: bool = True) -> AMRHierarchy:
    """The benchmark hierarchy: n**ndim base cells, finer levels over the middle half."""
    mesh = AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim if bounds else None,
        base_boxes=boxes(0, n, 64, ndim) if split else None,
        placement="balanced" if split else "all",
    )
    lo, hi = 0, n
    for level in range(1, nlevels):
        quarter = (hi - lo) // 4
        lo, hi = 2 * (lo + quarter), 2 * (hi - quarter)
        patches = boxes(lo, hi, 64, ndim) if split else [((lo, hi),) * ndim]
        for box in patches:
            mesh.add_patch(level=level, box=box)
    return mesh


def halo_mesh(ndim: int, n: int, tile: int) -> AMRHierarchy:
    """The B4 halo hierarchy: base boxes of 64, fine level over the middle half."""
    mesh = AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=boxes(0, n, 64, ndim),
    )
    for box in boxes(n // 2, 3 * n // 2, tile, ndim):
        mesh.add_patch(level=1, box=box)
    return mesh


def dens(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
    """The moving Gaussian charge of B5."""
    width = 0.002
    cx, cy = 0.25 + 0.5 * t, 0.3 + 0.4 * t
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / width) / (np.pi * width)


def gaussian_source(ndim: int, n: int, mesh: AMRHierarchy) -> tuple[np.ndarray, np.ndarray]:
    """The B1/B2 Gaussian source and exact solution."""
    solver = NodalPoisson(mesh, backend="multigrid")
    points = solver.nodes.coordinates.T
    s = 0.1
    r2 = ((points - 0.5) ** 2).sum(axis=0)
    exact = np.exp(-r2 / s**2)
    source = -exact * (4.0 * r2 / s**4 - 2.0 * ndim / s**2)
    return source, exact


class Peak:
    """Peak CuPy pool and device memory use."""

    def __init__(self) -> None:
        self.pool = 0.0
        self.used = 0.0
        self.total = 0.0
        self.sample()

    def sample(self) -> None:
        import cupy as cp

        pool = cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()
        self.pool = max(self.pool, pool.used_bytes() / 1024**2)
        self.used = max(self.used, (total - free) / 1024**2)
        self.total = total / 1024**2


def sync(gpu: bool) -> None:
    if gpu:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()


def transfer_totals(counter) -> dict:
    return {
        "copies_to_device": counter.to_device,
        "copies_to_host": counter.to_host,
        "bytes_to_device": counter.bytes_to_device,
        "bytes_to_host": counter.bytes_to_host,
        "cunumpy_syncs": counter.syncs,
        "fallbacks": counter.fallbacks,
        "kernel_conversions": counter.kernel_conversions,
    }


def measure(
    name: str,
    backend: str,
    fn,
    meta: dict | None = None,
    repeats: int = 3,
    nsys_filter: str | None = None,
    nsys: bool = False,
    first_fn=None,
) -> dict | None:
    """Time ``fn`` after one warm-up and return its row (or None if filtered out)."""
    if nsys_filter and nsys_filter != name:
        return None
    from cunumpy.profiling import count_transfers

    gpu = backend == "cupy"
    if gpu:
        import cupy as cp

    xp.set_backend(backend, strict=True)
    first_ms = None
    if first_fn is not None:
        sync(gpu)
        t0 = time.perf_counter()
        first_fn()
        sync(gpu)
        first_ms = 1e3 * (time.perf_counter() - t0)
    sync(gpu)
    fn()
    sync(gpu)
    peak = Peak() if gpu else None
    if gpu and nsys:
        cp.cuda.profiler.start()
    times = []
    counters = []
    sync(gpu)
    for _ in range(repeats):
        if gpu:
            peak.sample()
        with count_transfers() as counter:
            sync(gpu)
            start = time.perf_counter()
            fn()
            sync(gpu)
            times.append(time.perf_counter() - start)
        counters.append(counter)
    if gpu and nsys:
        cp.cuda.profiler.stop()
    n = len(counters)
    totals = {
        key: sum(transfer_totals(c)[key] for c in counters) / n
        for key in (
            "copies_to_device",
            "copies_to_host",
            "bytes_to_device",
            "bytes_to_host",
            "cunumpy_syncs",
            "fallbacks",
            "kernel_conversions",
        )
    }
    row = {
        "name": name,
        "backend": "gpu" if gpu else "cpu",
        "op": meta.pop("op") if meta else name,
        "ms": 1e3 * float(np.median(times)),
        "min_ms": 1e3 * float(np.min(times)),
        "max_ms": 1e3 * float(np.max(times)),
        "repeats": repeats,
        "first_ms": first_ms,
        "sync_method": (
            "CUDA default stream synchronize before/after; time.perf_counter"
            if gpu
            else "host clock"
        ),
        **totals,
    }
    if meta:
        row.update(meta)
    if gpu:
        peak.sample()
        row.update(
            {
                "device_pool_mb": peak.pool,
                "device_used_mb": peak.used,
                "device_total_mb": peak.total,
            }
        )
    return row


def field_charge(mesh: AMRHierarchy, name: str) -> float:
    """Total charge on the composite nodes (host copy; for the accuracy check)."""
    nodes = Nodes(mesh)
    total = 0.0
    for patch, (_, index) in zip(mesh.patches, nodes._patch_reads(), strict=True):
        local = patch.field(name).local
        array = local.get() if hasattr(local, "get") else np.asarray(local)
        total += float(np.sum(array[index]))
    return total


def halo_rows(backend: str, nsys_filter: str | None, nsys: bool) -> list[dict]:
    rows = []
    xp.set_backend(backend, strict=True)
    gpu = backend == "cupy"
    for ndim, n, tile in ((2, 128, 32), (2, 128, 8), (3, 32, 16), (3, 32, 4)):
        mesh = halo_mesh(ndim, n, tile)
        mesh.allocate_field("u", halo=1)
        for patch in mesh.local_patches:
            patch.field("u").local[...] = patch.level + 1.0
        patches = len(mesh.patches)
        cells = int(sum(np.prod(p.shape) for p in mesh.patches))
        meta = {"op": "halo", "ndim": ndim, "n_cell": n, "tile": tile,
                "patches": patches, "cells": cells, "dtype": "float64"}
        name = f"halo_fill_{ndim}d_n{n}_tile{tile}_{backend}"
        row = measure(
            name, backend, lambda m=mesh: m.exchange_halos("u"),
            {**meta, "op": "halo_fill"}, repeats=10,
            nsys_filter=nsys_filter, nsys=nsys,
            first_fn=lambda m=mesh: m.exchange_halos("u"),
        )
        if row:
            rows.append(row)
        name = f"halo_restrict_{ndim}d_n{n}_tile{tile}_{backend}"
        row = measure(
            name, backend, lambda m=mesh: m.restrict("u"),
            {**meta, "op": "halo_restrict"}, repeats=10,
            nsys_filter=nsys_filter, nsys=nsys,
            first_fn=lambda m=mesh: m.restrict("u"),
        )
        if row:
            rows.append(row)
    return rows


def marker_rows(
    backend: str, nsys_filter: str | None, nsys: bool
) -> list[dict]:
    rows = []
    gpu = backend == "cupy"
    xp.set_backend(backend, strict=True)
    for ndim, n in ((2, 64), (3, 32)):
        mesh = hierarchy(ndim, n)
        mesh.allocate_field("rho", centering="node", halo=1)
        for count in (100_000, 1_000_000):
            dtypes = [np.float64]
            if count == 1_000_000:
                dtypes.append(np.float32)
            for dtype in dtypes:
                xp.set_backend(backend, strict=True)
                rng = np.random.default_rng(1)
                points = np.clip(
                    rng.normal(0.5, 0.15, (ndim, count)), 1e-6, 1 - 1e-6
                ).astype(dtype)
                charges = np.ones(count, dtype=dtype)
                if gpu:
                    import cupy as cp

                    x = cp.asarray(points)
                    w = cp.asarray(charges)
                else:
                    x, w = points, charges
                dname = "fp32" if dtype == np.float32 else "fp64"
                label = f"{ndim}d_n{n}_{count}_{dname}"
                meta = {
                    "op": "markers", "ndim": ndim, "n_cell": n,
                    "count": count, "dtype": dname,
                    "markers": count,
                }
                deposit = lambda m=mesh, pts=x, q=w: (
                    m.deposit(*pts, q, name="rho"), m.accumulate_halos("rho")
                )
                row = measure(
                    f"deposit_{label}_{backend}", backend, deposit,
                    {**meta, "op": "deposit"}, nsys_filter=nsys_filter, nsys=nsys,
                )
                if row:
                    sync(gpu)
                    charge = field_charge(mesh, "rho")
                    row["charge_ratio"] = charge / count
                    rows.append(row)
                mesh.exchange_halos("rho")
                sync(gpu)
                gather = lambda m=mesh, pts=x: (
                    m.exchange_halos("rho"), m.interpolate(*pts, name="rho")
                )
                row = measure(
                    f"gather_{label}_{backend}", backend, gather,
                    {**meta, "op": "gather"}, nsys_filter=nsys_filter, nsys=nsys,
                )
                if row:
                    rows.append(row)

                finest = np.array(mesh.spacing(mesh.max_level))
                cells = np.round(1 / finest).astype(np.int64)
                if gpu:
                    import cupy as cp

                    finest_g = cp.asarray(finest)
                    cells_g = cp.asarray(cells)

                def sort_key(m=mesh, pts=x, fg=finest, cg=cells,
                             fg_g=(finest_g if gpu else None),
                             cg_g=(cells_g if gpu else None)):
                    found = m.locate(*pts)
                    if gpu:
                        index = xp.minimum(
                            (pts / fg_g[:, None]).astype(xp.int64),
                            cg_g[:, None] - 1,
                        )
                    else:
                        index = np.minimum(
                            (pts / fg[:, None]).astype(np.int64), cg[:, None] - 1
                        )
                    key = found.astype(xp.int64)
                    for axis in range(ndim):
                        key = key * cg[axis] + index[axis]
                    return xp.algorithms.sort_by_key(key)

                row = measure(
                    f"sort_key_{label}_{backend}", backend, sort_key,
                    {**meta, "op": "sort_key"}, nsys_filter=nsys_filter, nsys=nsys,
                )
                if row:
                    rows.append(row)

                if count == 1_000_000 and dtype == np.float64:
                    nodes = Nodes(mesh)
                    if gpu:
                        stacked = xp.stack(x)
                    else:
                        stacked = np.stack(x)
                    composite = lambda nd=nodes, p=stacked, q=w: nd.deposit(p, q)
                    row = measure(
                        f"composite_deposit_{label}_{backend}", backend, composite,
                        {**meta, "op": "composite_deposit"},
                        nsys_filter=nsys_filter, nsys=nsys,
                    )
                    if row:
                        rows.append(row)
    return rows


def solver_rows(
    backend: str, nsys_filter: str | None, nsys: bool
) -> list[dict]:
    rows = []
    gpu = backend == "cupy"
    for ndim, n in ((2, 512), (3, 64)):
        smoothers = ("chebyshev", "gauss-seidel") if gpu else ("chebyshev",)
        for smoother in smoothers:
            xp.set_backend(backend, strict=True)
            mesh = hierarchy(ndim, n, split=False, bounds=True)
            source, exact = gaussian_source(ndim, n, mesh)
            backend_obj = MultigridBackend(smoother=smoother)
            sync(gpu)
            t0 = time.perf_counter()
            solver = NodalPoisson(mesh, backend=backend_obj)
            setup_s = time.perf_counter() - t0
            if gpu:
                import cupy as cp

                rhs = cp.asarray(source)
            else:
                rhs = source
            sync(gpu)
            out = solver.solve(rhs)
            sync(gpu)
            error = float(np.abs(
                (out.get() if hasattr(out, "get") else np.asarray(out)) - exact
            ).max())
            reduced_host = solver.load @ source + solver.constant
            reduced = (cp.asarray(reduced_host) if gpu else reduced_host)
            meta = {
                "op": "solve", "ndim": ndim, "n_cell": n,
                "smoother": smoother, "setup_ms": 1e3 * setup_s,
                "iterations": getattr(solver.solver, "iterations", None),
                "error": error, "dtype": "float64",
            }
            row = measure(
                f"solve_{ndim}d_n{n}_{smoother}_{backend}", backend,
                lambda s=solver, r=rhs: s.solve(r), meta,
                repeats=3, nsys_filter=nsys_filter, nsys=nsys,
            )
            if row:
                rows.append(row)
            meta_cycle = {
                "op": "vcycle", "ndim": ndim, "n_cell": n,
                "smoother": smoother, "setup_ms": 1e3 * setup_s,
                "dtype": "float64",
            }
            row = measure(
                f"vcycle_{ndim}d_n{n}_{smoother}_{backend}", backend,
                lambda s=solver, r=reduced: s.solver.cycle(r), meta_cycle,
                repeats=5, nsys_filter=nsys_filter, nsys=nsys,
            )
            if row:
                rows.append(row)
    return rows


def regrid_rows(backend: str, nsys_filter: str | None, nsys: bool) -> list[dict]:
    rows = []
    gpu = backend == "cupy"
    xp.set_backend(backend, strict=True)
    mesh = AMRHierarchy(base_shape=(32, 32))
    mesh.allocate_field("rho")

    def deposit(m: AMRHierarchy, t: float) -> None:
        for patch in m.local_patches:
            x, y = patch.local_cell_centers(m, "rho")
            value = dens(x, y, t)
            if gpu:
                import cupy as cp

                patch.field("rho").local[...] = cp.asarray(value)
            else:
                patch.field("rho").local[...] = value

    def one_step(m: AMRHierarchy, t: float) -> AMRHierarchy:
        deposit(m, t)
        tags = gradient_tags(m, "rho", 10.0)
        return m.regrid(tags, max_patch_size=32)

    deposit(mesh, 0.0)
    while True:
        deeper = one_step(mesh, 0.0)
        if deeper.max_level == mesh.max_level:
            break
        mesh = deeper
    sync(gpu)
    tags = gradient_tags(mesh, "rho", 10.0)
    sync(gpu)
    row = measure(
        f"gradient_tags_2d_n32_{backend}", backend,
        lambda m=mesh: gradient_tags(m, "rho", 10.0),
        {"op": "gradient_tags", "ndim": 2, "n_cell": 32, "steps": 20},
        nsys_filter=nsys_filter, nsys=nsys,
        first_fn=lambda m=mesh: gradient_tags(m, "rho", 10.0),
    )
    if row:
        rows.append(row)
    # steady-state regrid step: a fresh hierarchy each call keeps the cost comparable
    def timed_regrid_step(m=mesh):
        nonlocal_mesh = m
        return one_step(nonlocal_mesh, 0.5)

    # measure three steps on the current mesh; each step changes the hierarchy
    if nsys_filter is None or nsys_filter == f"regrid_step_2d_n32_{backend}":
        times = []
        counters = []
        from cunumpy.profiling import count_transfers

        one_step(mesh, 0.5)
        sync(gpu)
        for step in range(1, 4):
            sync(gpu)
            with count_transfers() as counter:
                start = time.perf_counter()
                mesh = one_step(mesh, step / 3)
                sync(gpu)
                times.append(time.perf_counter() - start)
            counters.append(counter)
        n = len(counters)
        totals = {
            key: sum(transfer_totals(c)[key] for c in counters) / n
            for key in (
                "copies_to_device", "copies_to_host", "bytes_to_device",
                "bytes_to_host", "cunumpy_syncs", "fallbacks",
                "kernel_conversions",
            )
        }
        rows.append({
            "name": f"regrid_step_2d_n32_{backend}",
            "backend": "gpu" if gpu else "cpu",
            "op": "regrid_step", "ndim": 2, "n_cell": 32,
            "levels": mesh.max_level + 1, "patches": len(mesh.patches),
            "ms": 1e3 * float(np.median(times)),
            "min_ms": 1e3 * float(np.min(times)),
            "max_ms": 1e3 * float(np.max(times)),
            "repeats": n, "first_ms": None,
            "sync_method": (
                "CUDA default stream synchronize before/after; time.perf_counter"
                if gpu else "host clock"
            ),
            **totals,
        })
    return rows


def step_rows(backend: str, nsys_filter: str | None, nsys: bool) -> list[dict]:
    """One combined device-resident step: deposit, halos, gather, restrict, sort, solve."""
    rows = []
    gpu = backend == "cupy"
    for ndim, n in ((2, 64), (3, 32)):
        xp.set_backend(backend, strict=True)
        mesh = hierarchy(ndim, n)
        mesh.allocate_field("rho", centering="node", halo=1)
        source, exact = gaussian_source(ndim, n, mesh)
        solver = NodalPoisson(
            mesh, backend=MultigridBackend(
                smoother="gauss-seidel" if gpu else "chebyshev"
            )
        )
        rng = np.random.default_rng(9)
        count = 1_000_000
        points = np.clip(
            rng.normal(0.5, 0.15, (ndim, count)), 1e-6, 1 - 1e-6
        )
        charges = np.ones(count)
        if gpu:
            import cupy as cp

            x = cp.asarray(points)
            w = cp.asarray(charges)
            rhs = cp.asarray(source)
        else:
            x, w, rhs = points, charges, source
        finest = np.array(mesh.spacing(mesh.max_level))
        cells = np.round(1 / finest).astype(np.int64)
        if gpu:
            import cupy as cp

            finest_g = cp.asarray(finest)
            cells_g = cp.asarray(cells)

        def step():
            mesh.deposit(*x, w, name="rho")
            mesh.accumulate_halos("rho")
            mesh.exchange_halos("rho")
            mesh.interpolate(*x, name="rho")
            mesh.restrict("rho")
            found = mesh.locate(*x)
            if gpu:
                index = xp.minimum(
                    (x / finest_g[:, None]).astype(xp.int64), cells_g[:, None] - 1
                )
            else:
                index = np.minimum(
                    (x / finest[:, None]).astype(np.int64), cells[:, None] - 1
                )
            key = found.astype(xp.int64)
            for axis in range(ndim):
                key = key * cells[axis] + index[axis]
            xp.algorithms.sort_by_key(key)
            out = solver.solve(rhs)
            return out

        row = measure(
            f"step_{ndim}d_n{n}_1e6_{backend}", backend, step,
            {
                "op": "step", "ndim": ndim, "n_cell": n, "count": count,
                "dtype": "fp64", "smoother": "gauss-seidel" if gpu else "chebyshev",
            },
            repeats=3, nsys_filter=nsys_filter, nsys=nsys,
        )
        if row:
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--op", choices=(
        "all", "halo", "markers", "solver", "regrid", "step"
    ), default="all")
    parser.add_argument("--filter", default=None,
                        help="measure only rows whose name contains this text")
    parser.add_argument("--nsys", action="store_true",
                        help="wrap the filtered timed loop in cudaProfilerStart/Stop")
    args = parser.parse_args()
    backends = ("numpy", "cupy") if args.backend == "both" else (
        ("numpy",) if args.backend == "cpu" else ("cupy",)
    )
    runners = {
        "halo": halo_rows,
        "markers": marker_rows,
        "solver": solver_rows,
        "regrid": regrid_rows,
        "step": step_rows,
    }
    for backend in backends:
        if backend == "cupy":
            try:
                import cupy as cp

                if not cp.is_available():
                    print(json.dumps({"skipped": "CuPy/CUDA unavailable"}))
                    continue
            except Exception as error:  # noqa: BLE001
                print(json.dumps({"skipped": f"CuPy unavailable: {error}"}))
                continue
        for op, runner in runners.items():
            if args.op not in ("all", op):
                continue
            for row in runner(backend, args.filter, args.nsys):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
