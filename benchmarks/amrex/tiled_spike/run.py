"""Prototype and benchmark for 7.2 (#1601): tiled marker buckets and fused flat-field kernels.

Scratch spike only; no patchwork API is changed. It compares the current
patchwork B6 path (flat patch field + accumulate_halos / exchange_halos +
interpolate / locate+key+sort) with a C++/CUDA prototype:

  * positions kept component-major (ndim, n), charges (n,);
  * markers bucketed by a counting sort in linear tiles, Morton tiles or finest
    cells (key pass, histogram, prefix sum, scatter; outputs sorted positions,
    charges and a permutation);
  * deposit into a single flat unique-node buffer (CompositeNodes numbering):
    on CPU per-thread private field copies, on GPU one-thread-per-marker
    atomicAdd (and an experimental one-block-per-tile shared-memory hash kernel);
  * gather from the same flat unique-node buffer, one-thread-per-marker;
  * persistent buckets: operations continue to compute geometry from the moved
    positions, so stale buckets stay correct; we measure hit rate and times
    over several steps and after markers leave/cross tiles.

GPU steady operations use preallocated device buffers: no host-device copies
and no internal host synchronisation; the timing wrapper synchronises the CUDA
default stream before and after each timed call (same as the 2026-12-24 GPU
benchmarks). Geometry and first-call workspace allocation are timed as setup.

Usage (from the worktree):
  .venv/bin/python benchmarks/amrex/tiled_spike/run.py --compile
  OMP_NUM_THREADS=1 .venv/bin/python benchmarks/amrex/tiled_spike/run.py \
      --family all --backend all --suites validation,main --out /tmp/opencode/tiled_main.jsonl
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cunumpy as xp
import numpy as np

from mpi4py import MPI
from patchwork import AMRHierarchy, CompositeNodes
from patchwork.mesh.schedules import flat_field

HERE = Path(__file__).resolve().parent
LIB_DIR = Path(os.environ.get("TILED_LIB_DIR", "/tmp/opencode"))
CPU_LIB = LIB_DIR / "libtiled_cpu.so"
CUDA_LIB = LIB_DIR / "libtiled_cuda.so"

P = ctypes.c_void_p
LL = ctypes.c_longlong
I = ctypes.c_int
DP = ctypes.c_void_p


def compile_libs() -> None:
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
         str(HERE / "tiled_cpu.cpp"), "-o", str(CPU_LIB)],
        check=True,
    )
    subprocess.run(
        ["nvcc", "-O3", "-std=c++17", "-arch=sm_120", "--shared",
         "-Xcompiler", "-fPIC", str(HERE / "tiled_cuda.cu"), "-o",
         str(CUDA_LIB), "-lcudart"],
        check=True,
    )


def load_libs():
    if not CPU_LIB.exists() or not CUDA_LIB.exists():
        compile_libs()
    cpu = ctypes.CDLL(str(CPU_LIB))
    cuda = ctypes.CDLL(str(CUDA_LIB))
    # CPU signatures
    cpu.tiled_cpu_build.argtypes = [I, P, P, P, P, P, P, P, P, P, LL, I, LL,
                                    LL, I, P, P, P]
    cpu.tiled_cpu_build.restype = I
    cpu.tiled_cpu_get_buckets.argtypes = [P, P, LL]
    cpu.tiled_cpu_get_buckets.restype = I
    cpu.tiled_cpu_deposit.argtypes = [I, P, P, P, P, P, P, P, P, P, P, LL, P,
                                      LL, I, I]
    cpu.tiled_cpu_deposit.restype = I
    cpu.tiled_cpu_gather.argtypes = [I, P, P, P, P, P, P, P, P, P, LL, P, P, I]
    cpu.tiled_cpu_gather.restype = I
    cpu.tiled_cpu_mem_usage.argtypes = [P]
    cpu.tiled_cpu_mem_usage.restype = I
    # CUDA signatures (geometry indices are long long = int64 on this platform)
    cuda.tiled_gpu_build.argtypes = [I, P, P, P, P, P, P, P, P, P, LL, I, LL,
                                     LL, P, P, P]
    cuda.tiled_gpu_build.restype = I
    cuda.tiled_gpu_get_buckets.argtypes = [P, P, LL]
    cuda.tiled_gpu_get_buckets.restype = I
    cuda.tiled_gpu_deposit.argtypes = [I, P, P, P, P, P, P, P, P, P, P, LL, P,
                                       LL, I, I, LL]
    cuda.tiled_gpu_deposit.restype = I
    cuda.tiled_gpu_gather.argtypes = [I, P, P, P, P, P, P, P, P, P, LL, P, P]
    cuda.tiled_gpu_gather.restype = I
    cuda.tiled_gpu_mem_usage.argtypes = [P]
    cuda.tiled_gpu_mem_usage.restype = I
    return cpu, cuda


CPU, CUDA = load_libs()


def ptr(a) -> ctypes.c_void_p:
    if isinstance(a, ctypes.c_void_p):
        return a
    if isinstance(a, np.ndarray):
        return P(int(a.ctypes.data))
    return P(int(a.data.ptr))


def sync(gpu: bool) -> None:
    if gpu:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()


def boxes(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(zip(edges[:-1], edges[1:], strict=True))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def b6_hierarchy(ndim: int, n: int, nlevels: int = 3, *,
                 periodic: bool = False) -> AMRHierarchy:
    """The B6 hierarchy of the AMReX/patchwork benchmark (3 nested levels)."""
    comm = MPI.COMM_WORLD
    if periodic:
        mesh = AMRHierarchy(
            base_shape=(n,) * ndim,
            bounds=((0.0, 1.0),) * ndim,
            periodic=(True,) * ndim,
            base_boxes=boxes(0, n, 64, ndim),
            placement="balanced",
            comm=comm,
        )
    else:
        mesh = AMRHierarchy(
            base_shape=(n,) * ndim,
            base_boxes=boxes(0, n, 64, ndim),
            placement="balanced",
            comm=comm,
        )
    if nlevels <= 1:
        return mesh
    lo, hi = 0, n
    for level in range(1, nlevels):
        quarter = (hi - lo) // 4
        lo, hi = 2 * (lo + quarter), 2 * (hi - quarter)
        for box in boxes(lo, hi, 64, ndim):
            mesh.add_patch(level=level, box=box)
    return mesh


def uniform_hierarchy(ndim: int, n: int, *, periodic: bool) -> AMRHierarchy:
    comm = MPI.COMM_WORLD
    return AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        periodic=(periodic,) * ndim,
        base_boxes=boxes(0, n, 64, ndim),
        placement="balanced",
        comm=comm,
    )


def make_markers(ndim: int, count: int, seed: int = 1,
                 kind: str = "gaussian") -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        x = np.clip(rng.normal(0.5, 0.15, (ndim, count)), 1e-6, 1 - 1e-6)
    elif kind == "uneven":
        # 90% in a small central blob (within a few finest cells), 10% uniform
        hot = count * 9 // 10
        x = np.empty((ndim, count), dtype=np.float64)
        x[:, :hot] = np.clip(
            rng.normal(0.5, 0.012, (ndim, hot)), 1e-6, 1 - 1e-6
        )
        x[:, hot:] = rng.random((ndim, count - hot))
    elif kind == "uniform":
        x = rng.random((ndim, count))
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(x, dtype=np.float64), np.ones(count)


def bucket_number(ndim: int, cells: np.ndarray, mode: int, tile: int) -> int:
    if mode == 2:
        return int(np.prod(cells))
    ts = max(1, int(tile))
    nt = [int(math.ceil(int(c) / ts)) for c in cells[:ndim]]
    if mode == 1:
        return int(np.prod(nt))
    bits = max(1, int(math.ceil(math.log2(max(nt)))))
    return 1 << (bits * ndim)


def bucket_stats(counts: np.ndarray, n: int) -> dict:
    counts = np.asarray(counts)
    nonempty = int(np.count_nonzero(counts))
    maximum = int(counts.max()) if counts.size else 0
    mean_all = n / max(1, counts.size)
    mean_nonempty = n / nonempty if nonempty else 0.0
    return {
        "buckets": int(counts.size),
        "nonempty_buckets": nonempty,
        "empty_buckets": int(counts.size - nonempty),
        "max_bucket": maximum,
        "max_over_mean_all": float(maximum / mean_all) if mean_all else 0.0,
        "max_over_mean_nonempty": float(maximum / mean_nonempty)
        if mean_nonempty else 0.0,
    }


def transfer_meta(counter) -> dict:
    return {
        "copies_to_device": float(counter.to_device),
        "copies_to_host": float(counter.to_host),
        "bytes_to_device": float(counter.bytes_to_device),
        "bytes_to_host": float(counter.bytes_to_host),
        "cunumpy_syncs": float(counter.syncs),
        "fallbacks": float(counter.fallbacks),
        "kernel_conversions": float(counter.kernel_conversions),
    }


def measure(name: str, backend: str, fn, meta: dict, repeats: int = 3,
            *, capture_transfers: bool = False, cold: bool = True) -> dict:
    """Time fn with one warm-up and repeated calls.

    GPU: CUDA default-stream synchronise before and after each call, wall clock.
    CPU: host clock. ``cold_ms`` times the first invocation before the warm-up.
    """
    gpu = backend == "gpu"
    from cunumpy.profiling import count_transfers

    cold_ms = None
    if cold:
        sync(gpu)
        t0 = time.perf_counter()
        fn()
        sync(gpu)
        cold_ms = 1e3 * (time.perf_counter() - t0)
    sync(gpu)
    fn()
    sync(gpu)
    times = []
    counters = []
    for _ in range(repeats):
        with count_transfers() as counter:
            sync(gpu)
            t0 = time.perf_counter()
            fn()
            sync(gpu)
            times.append(1e3 * (time.perf_counter() - t0))
        counters.append(counter)
    row = {
        "name": name,
        "backend": backend,
        "ms": float(np.median(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "repeats": repeats,
        "cold_ms": cold_ms,
        "sync_method": (
            "CUDA default-stream synchronize before/after; time.perf_counter"
            if gpu else "host clock"
        ),
        **meta,
    }
    if capture_transfers:
        n = len(counters)
        row.update(
            {
                key: float(np.mean([transfer_meta(c)[key] for c in counters]))
                for key in (
                    "copies_to_device", "copies_to_host", "bytes_to_device",
                    "bytes_to_host", "cunumpy_syncs", "fallbacks",
                    "kernel_conversions",
                )
            }
        )
    else:
        row.update(
            {
                "copies_to_device": 0.0,
                "copies_to_host": 0.0,
                "bytes_to_device": 0.0,
                "bytes_to_host": 0.0,
                "cunumpy_syncs": 0.0,
                "fallbacks": 0.0,
                "kernel_conversions": 0.0,
            }
        )
    return row


class ProtoData:
    """Geometry tables and marker buffers of one hierarchy, on CPU or GPU."""

    def __init__(self, mesh: AMRHierarchy, name: str = "rho",
                 backend: str = "cpu", n: int = 0):
        self.mesh = mesh
        self.ndim = mesh.ndim
        self.backend = backend
        self.gpu = backend == "gpu"
        if self.gpu:
            xp.set_backend("cupy", strict=True)
        else:
            xp.set_backend("numpy", strict=True)
        self.nodes = CompositeNodes(mesh)
        tables = mesh._marker_tables(name)
        origin, spacing, cells, periodic, leaf_map, _, _, _, _, _ = tables
        self.origin = np.ascontiguousarray(origin, dtype=np.float64)
        self.spacing = np.ascontiguousarray(spacing, dtype=np.float64)
        self.cells = np.ascontiguousarray(cells, dtype=np.int64)
        self.periodic = np.ascontiguousarray(periodic, dtype=np.int64)
        self.leaf_map = np.ascontiguousarray(leaf_map, dtype=np.int64)
        self.corners = np.ascontiguousarray(self.nodes.cell_corners, dtype=np.int64)
        self.lower = np.ascontiguousarray(self.nodes.cell_lower, dtype=np.int64)
        self.span = np.ascontiguousarray(self.nodes.cell_span, dtype=np.int64)
        self.nnodes = int(self.nodes.num_nodes)
        self.n = int(n)
        if self.gpu:
            import cupy as cp

            g = lambda a: cp.ascontiguousarray(cp.asarray(a))
            self.d_origin = g(self.origin)
            self.d_spacing = g(self.spacing)
            self.d_cells = g(self.cells)
            self.d_periodic = g(self.periodic)
            self.d_leaf_map = g(self.leaf_map)
            self.d_corners = g(self.corners)
            self.d_lower = g(self.lower)
            self.d_span = g(self.span)
            self.field = cp.zeros(self.nnodes, dtype=np.float64)
            self.g = g
        else:
            self.field = np.zeros(self.nnodes, dtype=np.float64)
        # workspace for sorted markers and gather output, allocated per n
        self.sorted_points = None
        self.sorted_charges = None
        self.perm = None
        self.result = None
        self.result_sorted = None
        self.points = None
        self.charges = None
        self.last_counts = None
        self.last_offsets = None

    def put_markers(self, points: np.ndarray, charges: np.ndarray,
                    allocate_sorted: bool = True) -> None:
        points = np.ascontiguousarray(points, dtype=np.float64)
        charges = np.ascontiguousarray(charges, dtype=np.float64)
        self.n = int(points.shape[1])
        if self.gpu:
            import cupy as cp
            self.points = self.g(points)
            self.charges = self.g(charges)
        else:
            self.points = points
            self.charges = charges
        if allocate_sorted:
            if self.gpu:
                import cupy as cp
                self.sorted_points = cp.empty_like(self.points)
                self.sorted_charges = cp.empty_like(self.charges)
                self.perm = cp.empty(self.n, dtype=cp.int64)
                self.result = cp.empty(self.n, dtype=cp.float64)
                self.result_sorted = cp.empty(self.n, dtype=cp.float64)
            else:
                self.sorted_points = np.empty_like(self.points)
                self.sorted_charges = np.empty_like(self.charges)
                self.perm = np.empty(self.n, dtype=np.int64)
                self.result = np.empty(self.n, dtype=np.float64)
                self.result_sorted = np.empty(self.n, dtype=np.float64)

    def _common_args(self):
        return (
            self.ndim,
            ptr(self.d_cells if self.gpu else self.cells),
            ptr(self.d_periodic if self.gpu else self.periodic),
            ptr(self.d_origin if self.gpu else self.origin),
            ptr(self.d_spacing if self.gpu else self.spacing),
            ptr(self.d_leaf_map if self.gpu else self.leaf_map),
            ptr(self.d_corners if self.gpu else self.corners),
            ptr(self.d_lower if self.gpu else self.lower),
            ptr(self.d_span if self.gpu else self.span),
        )

    def build(self, mode: int, tile: int, threads: int = 1,
              diagnose: bool = False) -> tuple[float, int]:
        B = bucket_number(self.ndim, self.cells, mode, tile)
        t0 = time.perf_counter()
        if self.gpu:
            rc = CUDA.tiled_gpu_build(
                self.ndim, ptr(self.d_cells), ptr(self.d_periodic),
                ptr(self.d_origin), ptr(self.d_spacing), ptr(self.d_leaf_map),
                ptr(self.d_lower), ptr(self.d_span), ptr(self.points),
                ptr(self.charges), self.n, int(mode), int(tile), int(B),
                ptr(self.sorted_points), ptr(self.sorted_charges),
                ptr(self.perm),
            )
            if rc != 0:
                raise RuntimeError(f"tiled_gpu_build rc={rc}")
        else:
            rc = CPU.tiled_cpu_build(
                self.ndim, ptr(self.cells), ptr(self.periodic),
                ptr(self.origin), ptr(self.spacing), ptr(self.leaf_map),
                ptr(self.lower), ptr(self.span), ptr(self.points),
                ptr(self.charges), self.n, int(mode), int(tile), int(B),
                int(threads), ptr(self.sorted_points),
                ptr(self.sorted_charges), ptr(self.perm),
            )
            if rc != 0:
                raise RuntimeError(f"tiled_cpu_build rc={rc}")
        dt = 1e3 * (time.perf_counter() - t0)
        if diagnose:
            self.read_buckets(B)
        return dt, B

    def read_buckets(self, B: int | None = None) -> None:
        """Fetch bucket counts/offsets for diagnostics (outside any timed op)."""
        if B is None:
            B = int(self.last_counts.size) if self.last_counts is not None else 0
        counts = np.empty(B, dtype=np.int64)
        offsets = np.empty(B + 1, dtype=np.int64)
        if self.gpu:
            CUDA.tiled_gpu_get_buckets(ptr(counts), ptr(offsets), int(B))
            sync(True)
        else:
            CPU.tiled_cpu_get_buckets(ptr(counts), ptr(offsets), int(B))
        self.last_counts = counts
        self.last_offsets = offsets

    def deposit(self, sorted_markers: bool = False, *, reset: bool = True,
                tiled_blocks: bool = False, nbuckets: int = 0,
                threads: int = 1) -> float:
        pts = self.sorted_points if sorted_markers else self.points
        chg = self.sorted_charges if sorted_markers else self.charges
        t0 = time.perf_counter()
        if self.gpu:
            rc = CUDA.tiled_gpu_deposit(
                *self._common_args(), ptr(pts), ptr(chg), self.n,
                ptr(self.field), self.nnodes, int(reset), int(tiled_blocks),
                int(nbuckets),
            )
            if rc != 0:
                raise RuntimeError(f"tiled_gpu_deposit rc={rc}")
        else:
            args = (*self._common_args(), ptr(pts), ptr(chg), self.n,
                    ptr(self.field), self.nnodes, int(threads), int(reset))
            rc = CPU.tiled_cpu_deposit(*args)
            if rc != 0:
                raise RuntimeError(f"tiled_cpu_deposit rc={rc}")
        return 1e3 * (time.perf_counter() - t0)

    def gather(self, sorted_markers: bool = False, *, threads: int = 1) -> float:
        pts = self.sorted_points if sorted_markers else self.points
        out = self.result_sorted if sorted_markers else self.result
        t0 = time.perf_counter()
        if self.gpu:
            rc = CUDA.tiled_gpu_gather(
                *self._common_args(), ptr(pts), self.n, ptr(self.field), ptr(out),
            )
            if rc != 0:
                raise RuntimeError(f"tiled_gpu_gather rc={rc}")
        else:
            rc = CPU.tiled_cpu_gather(
                *self._common_args(), ptr(pts), self.n, ptr(self.field), ptr(out),
                int(threads),
            )
            if rc != 0:
                raise RuntimeError(f"tiled_cpu_gather rc={rc}")
        return 1e3 * (time.perf_counter() - t0)

    def field_charge(self) -> float:
        if self.gpu:
            return float(self.field.sum().get())
        return float(self.field.sum())

    def memory_workspace_bytes(self) -> int:
        v = ctypes.c_longlong(0)
        if self.gpu:
            CUDA.tiled_gpu_mem_usage(ctypes.byref(v))
        else:
            CPU.tiled_cpu_mem_usage(ctypes.byref(v))
        return int(v.value)

    def setup_bytes(self) -> int:
        geom = sum(
            a.nbytes for a in (
                self.origin, self.spacing, self.cells, self.periodic,
                self.leaf_map, self.corners, self.lower, self.span,
            )
        )
        markers = 0 if self.points is None else int(
            self.points.nbytes + self.charges.nbytes
        )
        return int(geom + markers)


def field_charge_baseline(mesh: AMRHierarchy, name: str) -> float:
    nodes = CompositeNodes(mesh)
    total = 0.0
    for patch, (_, index) in zip(mesh.patches, nodes._patch_reads(), strict=True):
        local = patch.field(name).local
        arr = local.get() if hasattr(local, "get") else np.asarray(local)
        total += float(np.sum(arr[index]))
    return total


def baseline_case(ndim: int, count: int, backend: str, repeats: int = 3,
                  periodic: bool = False) -> list[dict]:
    """Current patchwork B6 path on the same hierarchy and markers."""
    gpu = backend == "gpu"
    xp.set_backend("cupy" if gpu else "numpy", strict=True)
    n = 64 if ndim == 2 else 32
    mesh = b6_hierarchy(ndim, n)
    mesh.allocate_field("rho", centering="node", halo=1)
    points, charges = make_markers(ndim, count, seed=1)
    if gpu:
        import cupy as cp
        x = cp.asarray(points)
        w = cp.asarray(charges)
        finest = cp.asarray(np.asarray(mesh.spacing(mesh.max_level), dtype=np.float64))
        lattice_cells = cp.asarray(
            np.round(1.0 / np.asarray(mesh.spacing(mesh.max_level))).astype(np.int64)
        )
        k_out = cp.empty(count, dtype=np.int64)
        o_out = cp.empty(count, dtype=np.int64)
        x_out = cp.empty((ndim, count), dtype=np.float64)
        w_out = cp.empty(count, dtype=np.float64)
    else:
        x, w = points, charges
        finest = np.asarray(mesh.spacing(mesh.max_level), dtype=np.float64)
        lattice_cells = np.round(1.0 / finest).astype(np.int64)
        k_out = np.empty(count, dtype=np.int64)
        o_out = np.empty(count, dtype=np.int64)
        x_out = np.empty((ndim, count), dtype=np.float64)
        w_out = np.empty(count, dtype=np.float64)
    mesh._marker_tables("rho")

    def deposit_fn():
        mesh.deposit(*x, w, name="rho")
        mesh.accumulate_halos("rho")

    def gather_fn():
        mesh.exchange_halos("rho")
        return mesh.interpolate(*x, name="rho")

    def sort_fn():
        found = mesh.locate(*x)
        index = xp.minimum(
            (x / finest[:, None]).astype(xp.int64),
            lattice_cells[:, None] - 1,
        )
        key = found.astype(xp.int64)
        for axis in range(ndim):
            key = key * lattice_cells[axis] + index[axis]
        return xp.algorithms.sort_by_key(
            key, x, w, axis=-1, out=(k_out, o_out, x_out, w_out)
        )

    meta = {
        "family": "baseline", "suite": "main", "ndim": ndim,
        "n_cell": n, "count": count, "dtype": "float64",
        "threads": int(os.environ.get("OMP_NUM_THREADS", "0") or 0),
    }
    rows = []
    row = measure(
        f"baseline_deposit_{ndim}d_{count}_{backend}", backend, deposit_fn,
        {**meta, "op": "deposit"}, repeats=repeats, capture_transfers=True,
    )
    sync(gpu)
    row["charge"] = field_charge_baseline(mesh, "rho")
    rows.append(row)
    row = measure(
        f"baseline_gather_{ndim}d_{count}_{backend}", backend, gather_fn,
        {**meta, "op": "gather"}, repeats=repeats, capture_transfers=True,
    )
    rows.append(row)
    row = measure(
        f"baseline_sort_{ndim}d_{count}_{backend}", backend, sort_fn,
        {**meta, "op": "sort"}, repeats=repeats, capture_transfers=True,
    )
    rows.append(row)
    return rows


def _tile_rows(proto: ProtoData, ndim: int, count: int, backend: str,
               mode: int, tile: int, label: str, threads: int,
               repeats: int, suites: dict, *, do_shared: bool = False,
               kind: str = "gaussian", full: bool = True) -> list[dict]:
    rows = []
    points, charges = make_markers(ndim, count, seed=1, kind=kind)
    proto.put_markers(points, charges)
    tag = f"{label}{tile}" if mode != 2 else label
    meta = {
        "family": "prototype", "ndim": ndim, "count": count,
        "dtype": "float64", "threads": threads, "mode": label,
        "tile_size": int(tile), "order_mode": int(mode), "kind": kind,
    }
    # Setup (geometry upload + first workspace allocation) is measured once.
    # Build once (warm) before timing to get stats and sorted buffers.
    t_setup0 = time.perf_counter()
    dt, B = proto.build(mode, tile, threads=threads, diagnose=True)
    sync(proto.gpu)
    meta["buckets"] = B
    meta.update(bucket_stats(proto.last_counts, count))
    meta["setup_ms"] = 1e3 * (time.perf_counter() - t_setup0)
    meta["setup_bytes_h2d"] = proto.setup_bytes() if proto.gpu else 0
    meta["workspace_bytes"] = proto.memory_workspace_bytes()

    # build row (always, for sort/bucket cost)
    def build_fn():
        proto.build(mode, tile, threads=threads)

    row = measure(
        f"prototype_build_{tag}_{ndim}d_{count}_{backend}", backend, build_fn,
        {**meta, "op": "build", "suite": "main"},
        repeats=repeats, capture_transfers=False,
    )
    row["marker_bytes"] = int(count * 8 * (2 * ndim + 3))
    row["device_copy_calls"] = 1 if proto.gpu else 0  # offsets -> cursor (D2D)
    row["charge"] = None
    rows.append(row)

    # deposit unsorted (no bucket build)
    if full:
        def dep_unsorted():
            proto.deposit(sorted_markers=False, reset=True, threads=threads)

        row = measure(
            f"prototype_deposit_unsorted_{tag}_{ndim}d_{count}_{backend}", backend,
            dep_unsorted, {**meta, "op": "deposit", "suite": "main"},
            repeats=repeats, capture_transfers=False,
        )
        sync(proto.gpu)
        row["charge"] = proto.field_charge()
        row["charge_rel_error"] = abs(row["charge"] / float(charges.sum()) - 1.0)
        row["marker_bytes"] = int(count * 8 * (ndim + 1))
        rows.append(row)

    # build+deposit fresh, and deposit on already sorted arrays (persistent)
    def dep_fresh():
        proto.build(mode, tile, threads=threads)
        proto.deposit(sorted_markers=True, reset=True, threads=threads)

    def dep_sorted():
        proto.deposit(sorted_markers=True, reset=True, threads=threads)

    # make sure sorted buffers are current before measuring persistent-only rows
    proto.build(mode, tile, threads=threads)
    sync(proto.gpu)
    row = measure(
        f"prototype_deposit_sorted_{tag}_{ndim}d_{count}_{backend}", backend,
        dep_sorted, {**meta, "op": "deposit", "suite": "main"},
        repeats=repeats, capture_transfers=False,
    )
    sync(proto.gpu)
    row["charge"] = proto.field_charge()
    row["charge_rel_error"] = abs(row["charge"] / float(charges.sum()) - 1.0)
    row["marker_bytes"] = int(count * 8 * (ndim + 1))
    row["note"] = "persistent buckets: build amortized/not included"
    rows.append(row)
    if full:
        row = measure(
            f"prototype_deposit_fresh_{tag}_{ndim}d_{count}_{backend}", backend,
            dep_fresh, {**meta, "op": "deposit_fresh", "suite": "main"},
            repeats=repeats, capture_transfers=False,
        )
        row["marker_bytes"] = int(count * 8 * (2 * ndim + 4))
        row["note"] = "bucket build + deposit in the timed region"
        rows.append(row)

    # gather unsorted / sorted / fresh
    if full:
        def gather_unsorted():
            proto.gather(sorted_markers=False, threads=threads)

        row = measure(
            f"prototype_gather_unsorted_{label}_{ndim}d_{count}_{backend}", backend,
            gather_unsorted, {**meta, "op": "gather", "suite": "main"},
            repeats=repeats, capture_transfers=False,
        )
        row["marker_bytes"] = int(count * 8 * (ndim + 1))
        rows.append(row)

    proto.build(mode, tile, threads=threads)
    sync(proto.gpu)

    def gather_sorted():
        proto.gather(sorted_markers=True, threads=threads)

    def gather_fresh():
        proto.build(mode, tile, threads=threads)
        proto.gather(sorted_markers=True, threads=threads)

    row = measure(
        f"prototype_gather_sorted_{tag}_{ndim}d_{count}_{backend}", backend,
        gather_sorted, {**meta, "op": "gather", "suite": "main"},
        repeats=repeats, capture_transfers=False,
    )
    row["marker_bytes"] = int(count * 8 * (ndim + 1))
    row["note"] = "persistent buckets: build amortized/not included"
    rows.append(row)
    if full:
        row = measure(
            f"prototype_gather_fresh_{tag}_{ndim}d_{count}_{backend}", backend,
            gather_fresh, {**meta, "op": "gather_fresh", "suite": "main"},
            repeats=repeats, capture_transfers=False,
        )
        row["marker_bytes"] = int(count * 8 * (2 * ndim + 3))
        row["note"] = "bucket build + gather in the timed region"
        rows.append(row)

    if do_shared and proto.gpu:
        # experimental one-block-per-tile shared-memory hash accumulation
        proto.build(mode, tile, threads=threads)
        sync(True)
        def dep_shared():
            proto.deposit(sorted_markers=True, reset=True, tiled_blocks=True,
                          nbuckets=B)
        row = measure(
            f"prototype_deposit_shared_{tag}_{ndim}d_{count}_{backend}",
            backend, dep_shared,
            {**meta, "op": "deposit_shared", "suite": "main"},
            repeats=repeats, capture_transfers=False,
        )
        sync(True)
        row["charge"] = proto.field_charge()
        row["charge_rel_error"] = abs(row["charge"] / float(charges.sum()) - 1.0)
        row["marker_bytes"] = int(count * 8 * (ndim + 1))
        row["note"] = "one block per tile with shared-memory node hash (HSIZE=2048)"
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# validation


def _deposit_reference_kernel(mesh: AMRHierarchy, points: np.ndarray,
                              charges: np.ndarray) -> np.ndarray:
    """Reference deposit with patchwork's compact node kernel (numpy/CPU)."""
    nodes = CompositeNodes(mesh)
    from patchwork.spaces.nodes import _deposit_kernel
    ref = np.zeros(nodes.num_nodes, dtype=np.float64)
    found = np.empty(points.shape[1], dtype=np.int64)
    tables = mesh._marker_tables("rho")
    origin, spacing, cells, periodic, leaf_map = tables[:5]
    _deposit_kernel(mesh.ndim)(
        np.ascontiguousarray(points), np.ascontiguousarray(charges),
        origin, spacing, cells, periodic, np.ascontiguousarray(leaf_map),
        np.ascontiguousarray(nodes.cell_corners),
        np.ascontiguousarray(nodes.cell_lower),
        np.ascontiguousarray(nodes.cell_span),
        np.ascontiguousarray(nodes.cell_patch), found, ref,
    )
    return ref


def validation_rows() -> list[dict]:
    rows = []
    # 1. B6 hierarchy: faces, patch boundaries, random interior, non-unit charges
    for ndim, n in ((2, 64), (3, 32)):
        xp.set_backend("numpy", strict=True)
        mesh = b6_hierarchy(ndim, n)
        mesh.allocate_field("rho", centering="node", halo=1)
        edges = np.array([0.0, 1e-12, 0.25, 0.375, 0.5, 0.625, 0.75, 1 - 1e-12, 1.0])
        combos = np.array(list(itertools.product(edges, repeat=ndim))).T
        rng = np.random.default_rng(7)
        rand = rng.random((ndim, 2000))
        pts = np.ascontiguousarray(np.concatenate([combos, rand], axis=1))
        q = rng.uniform(0.5, 1.5, pts.shape[1])
        q = np.ascontiguousarray(q)
        ref = _deposit_reference_kernel(mesh, pts, q)
        for backend in ("cpu", "gpu"):
            if backend == "gpu":
                try:
                    import cupy  # noqa: F401
                except Exception:
                    continue
            proto = ProtoData(mesh, backend=backend, n=pts.shape[1])
            proto.put_markers(pts, q)
            proto.deposit(reset=True, threads=1)
            sync(proto.gpu)
            if proto.gpu:
                field = proto.field.get()
            else:
                field = proto.field
            rel_charge = abs(float(field.sum()) / float(q.sum()) - 1.0)
            rel_field = (
                float(np.linalg.norm(field - ref))
                / max(1.0, float(np.linalg.norm(ref)))
            )
            rows.append({
                "family": "validation", "suite": "validation",
                "name": f"validation_b6_faces_{ndim}d_{backend}",
                "backend": backend, "ndim": ndim, "count": int(pts.shape[1]),
                "op": "charge_and_field", "charge_rel_error": rel_charge,
                "field_rel_error": rel_field, "tolerance": 1e-12,
                "passed": bool(rel_charge <= 1e-12 and rel_field <= 1e-12),
                "note": "faces/edges/patch boundaries + 2000 random; vs nodes.deposit",
            })
            # gather via CompositeNodes.evaluation on a small subset
            rng2 = np.random.default_rng(9)
            f = rng2.normal(size=proto.nnodes)
            if proto.gpu:
                import cupy as cp
                proto.field = cp.asarray(f)
            else:
                proto.field = f
            proto.gather(threads=1)
            sync(proto.gpu)
            got = proto.result.get() if proto.gpu else proto.result
            small = pts[:, : min(500, pts.shape[1])]
            got_small = got[: small.shape[1]]
            e = CompositeNodes(mesh).evaluation(small)
            expected = np.asarray(e.dot(f)).reshape(-1)
            rel_g = float(np.max(np.abs(got_small - expected))) / max(
                1.0, float(np.max(np.abs(expected)))
            )
            rows.append({
                "family": "validation", "suite": "validation",
                "name": f"validation_b6_gather_{ndim}d_{backend}",
                "backend": backend, "ndim": ndim, "count": int(small.shape[1]),
                "op": "gather", "max_rel_error": rel_g,
                "tolerance": 1e-12,
                "passed": bool(rel_g <= 1e-12),
                "note": "gather vs CompositeNodes.evaluation on 500 markers",
            })
    # 2. periodic uniform mesh: periodic seams (0, 1, just outside) + faces/corners
    for ndim, n in ((2, 16), (3, 8)):
        xp.set_backend("numpy", strict=True)
        mesh = uniform_hierarchy(ndim, n, periodic=True)
        mesh.allocate_field("rho", centering="node", halo=1)
        vals = np.array([0.0, 1e-12, 0.5, 1 - 1e-12, 1.0, -1e-12, 1 + 1e-12])
        combos = np.array(list(itertools.product(vals, repeat=ndim))).T
        rng = np.random.default_rng(11)
        rand = rng.random((ndim, 2000))
        pts = np.ascontiguousarray(np.concatenate([combos, rand], axis=1))
        q = np.ascontiguousarray(rng.uniform(0.5, 1.5, pts.shape[1]))
        ref = _deposit_reference_kernel(mesh, pts, q)
        for backend in ("cpu", "gpu"):
            if backend == "gpu":
                try:
                    import cupy  # noqa: F401
                except Exception:
                    continue
            proto = ProtoData(mesh, backend=backend, n=pts.shape[1])
            proto.put_markers(pts, q)
            proto.deposit(reset=True, threads=1)
            sync(proto.gpu)
            field = proto.field.get() if proto.gpu else proto.field
            rel_charge = abs(float(field.sum()) / float(q.sum()) - 1.0)
            rel_field = float(np.linalg.norm(field - ref)) / max(
                1.0, float(np.linalg.norm(ref))
            )
            rows.append({
                "family": "validation", "suite": "validation",
                "name": f"validation_periodic_seam_face_{ndim}d_{backend}",
                "backend": backend, "ndim": ndim, "count": int(pts.shape[1]),
                "op": "charge_and_field", "charge_rel_error": rel_charge,
                "field_rel_error": rel_field, "tolerance": 1e-12,
                "passed": bool(rel_charge <= 1e-12 and rel_field <= 1e-12),
                "note": "periodic: faces/corners/seams and +/-1e-12 outside",
            })
    # 3. non-periodic uniform upper face
    for ndim, n in ((2, 16), (3, 8)):
        xp.set_backend("numpy", strict=True)
        mesh = uniform_hierarchy(ndim, n, periodic=False)
        mesh.allocate_field("rho", centering="node", halo=1)
        vals = np.array([0.0, 1e-12, 0.5, 1 - 1e-12, 1.0])
        combos = np.array(list(itertools.product(vals, repeat=ndim))).T
        q = np.ones(combos.shape[1])
        pts = np.ascontiguousarray(combos)
        ref = _deposit_reference_kernel(mesh, pts, q)
        proto = ProtoData(mesh, backend="cpu", n=pts.shape[1])
        proto.put_markers(pts, q)
        proto.deposit(reset=True)
        rel_charge = abs(float(proto.field.sum()) / float(q.sum()) - 1.0)
        rel_field = float(np.linalg.norm(proto.field - ref)) / max(
            1.0, float(np.linalg.norm(ref))
        )
        rows.append({
            "family": "validation", "suite": "validation",
            "name": f"validation_nonperiodic_face_{ndim}d_cpu",
            "backend": "cpu", "ndim": ndim, "count": int(pts.shape[1]),
            "op": "charge_and_field", "charge_rel_error": rel_charge,
            "field_rel_error": rel_field, "tolerance": 1e-12,
            "passed": bool(rel_charge <= 1e-12 and rel_field <= 1e-12),
            "note": "non-periodic upper faces/edges/corners",
        })
    return rows


# ---------------------------------------------------------------------------
# tile-size / ordering sweep and thread sweep


def sweep_rows(backends: list[str], counts: list[int], repeats: int) -> list[dict]:
    rows = []
    sweep_specs = {
        2: [(1, ts, "tile") for ts in (8, 16, 32, 64)]
        + [(3, ts, "morton") for ts in (8, 16, 32, 64)]
        + [(2, 0, "cell")],
        3: [(1, ts, "tile") for ts in (4, 8, 16)]
        + [(3, ts, "morton") for ts in (4, 8, 16)]
        + [(2, 0, "cell")],
    }
    for backend in backends:
        xp.set_backend("cupy" if backend == "gpu" else "numpy", strict=True)
        for ndim, n in ((2, 64), (3, 32)):
            count = 1_000_000
            mesh = b6_hierarchy(ndim, n)
            mesh.allocate_field("rho", centering="node", halo=1)
            for mode, tile, label in sweep_specs[ndim]:
                proto = ProtoData(mesh, backend=backend, n=count)
                # build/deposit/gather rows (reuse helper with no fresh rows? it
                # records all; call with suites unused and do_shared selected)
                do_shared = (backend == "gpu" and mode == 1 and
                             ((ndim == 2 and tile in (8, 16, 32)) or
                              (ndim == 3 and tile in (4, 8))))
                rows.extend(_tile_rows(
                    proto, ndim, count, backend, mode, tile, label,
                    threads=1, repeats=repeats, suites={"main": False},
                    do_shared=do_shared, full=False,
                ))
    return rows


def thread_rows(repeats: int = 3) -> list[dict]:
    rows = []
    xp.set_backend("numpy", strict=True)
    for ndim, n in ((2, 64), (3, 32)):
        mesh = b6_hierarchy(ndim, n)
        mesh.allocate_field("rho", centering="node", halo=1)
        count = 1_000_000
        tile = 16 if ndim == 2 else 8
        for threads in (1, 2, 4, 8):
            proto = ProtoData(mesh, backend="cpu", n=count)
            points, charges = make_markers(ndim, count)
            proto.put_markers(points, charges)
            proto.build(1, tile, threads=threads)
            meta = {
                "family": "prototype", "suite": "threads", "ndim": ndim,
                "count": count, "dtype": "float64", "threads": threads,
                "mode": "tile", "tile_size": tile, "order_mode": 1,
            }
            def build_fn():
                proto.build(1, tile, threads=threads)
            rows.append(measure(
                f"thread_build_{ndim}d_{count}_t{threads}_cpu", "cpu", build_fn,
                {**meta, "op": "build"}, repeats=repeats,
            ))
            proto.build(1, tile, threads=threads)
            def dep_sorted(t=threads):
                proto.deposit(sorted_markers=True, reset=True, threads=t)
            rows.append(measure(
                f"thread_deposit_sorted_{ndim}d_{count}_t{threads}_cpu", "cpu",
                dep_sorted, {**meta, "op": "deposit"}, repeats=repeats,
            ))
            def dep_unsorted(t=threads):
                proto.deposit(sorted_markers=False, reset=True, threads=t)
            rows.append(measure(
                f"thread_deposit_unsorted_{ndim}d_{count}_t{threads}_cpu", "cpu",
                dep_unsorted, {**meta, "op": "deposit"}, repeats=repeats,
            ))
            def gath_sorted(t=threads):
                proto.gather(sorted_markers=True, threads=t)
            rows.append(measure(
                f"thread_gather_sorted_{ndim}d_{count}_t{threads}_cpu", "cpu",
                gath_sorted, {**meta, "op": "gather"}, repeats=repeats,
            ))
            def gath_unsorted(t=threads):
                proto.gather(sorted_markers=False, threads=t)
            rows.append(measure(
                f"thread_gather_unsorted_{ndim}d_{count}_t{threads}_cpu", "cpu",
                gath_unsorted, {**meta, "op": "gather"}, repeats=repeats,
            ))
    return rows


# ---------------------------------------------------------------------------
# uneven distribution


def uneven_rows(backends: list[str], repeats: int = 3) -> list[dict]:
    rows = []
    count = 1_000_000
    for backend in backends:
        xp.set_backend("cupy" if backend == "gpu" else "numpy", strict=True)
        for ndim, n in ((2, 64), (3, 32)):
            mesh = b6_hierarchy(ndim, n)
            mesh.allocate_field("rho", centering="node", halo=1)
            tile = 16 if ndim == 2 else 8
            for kind in ("gaussian", "uneven"):
                proto = ProtoData(mesh, backend=backend, n=count)
                points, charges = make_markers(ndim, count, seed=1, kind=kind)
                proto.put_markers(points, charges)
                proto.build(1, tile, diagnose=True)
                sync(proto.gpu)
                meta = {
                    "family": "prototype", "suite": "uneven", "ndim": ndim,
                    "count": count, "dtype": "float64", "threads": 1,
                    "mode": "tile", "tile_size": tile, "kind": kind,
                }
                meta.update(bucket_stats(proto.last_counts, count))
                def dep():
                    proto.deposit(sorted_markers=True, reset=True)
                row = measure(
                    f"uneven_deposit_{kind}_{ndim}d_{count}_{backend}",
                    backend, dep, {**meta, "op": "deposit"},
                    repeats=repeats,
                )
                sync(proto.gpu)
                row["charge"] = proto.field_charge()
                row["charge_rel_error"] = abs(row["charge"] / float(charges.sum()) - 1.0)
                rows.append(row)
                def gather():
                    proto.gather(sorted_markers=True)
                rows.append(measure(
                    f"uneven_gather_{kind}_{ndim}d_{count}_{backend}",
                    backend, gather, {**meta, "op": "gather"},
                    repeats=repeats,
                ))
                if backend == "gpu":
                    def shared():
                        proto.deposit(sorted_markers=True, reset=True,
                                      tiled_blocks=True, nbuckets=meta["buckets"])
                    rows.append(measure(
                        f"uneven_deposit_shared_{kind}_{ndim}d_{count}_gpu",
                        backend, shared, {**meta, "op": "deposit_shared"},
                        repeats=min(2, repeats),
                    ))
    return rows


# ---------------------------------------------------------------------------
# persistent buckets across moving steps


def marker_cells_numpy(points: np.ndarray, origin: np.ndarray,
                       spacing: np.ndarray, cells: np.ndarray,
                       periodic: np.ndarray):
    ndim, n = points.shape
    c = np.empty((ndim, n), dtype=np.int64)
    valid = np.ones(n, dtype=bool)
    for a in range(ndim):
        pos = (points[a] - origin[a]) / spacing[a]
        finite = np.isfinite(pos)
        valid &= finite
        pos_safe = np.where(finite, pos, 0.0)
        num = int(cells[a])
        if periodic[a] == 1:
            outside = ~((pos_safe >= 0.0) & (pos_safe < num))
            loc = np.where(
                outside,
                pos_safe - num * np.floor(pos_safe / num),
                pos_safe,
            )
            idx = np.floor(loc).astype(np.int64)
            idx = np.clip(idx, 0, num - 1)
        else:
            valid &= (pos_safe >= 0.0) & (pos_safe <= num)
            idx = np.floor(pos_safe).astype(np.int64)
            idx = np.clip(idx, 0, num - 1)
        c[a] = idx
    return valid, c


def tile_keys_numpy(points, origin, spacing, cells, periodic, tile):
    valid, c = marker_cells_numpy(points, origin, spacing, cells, periodic)
    ndim = points.shape[0]
    ts = max(1, int(tile))
    tx = c[0] // ts
    ty = c[1] // ts
    ntx = (int(cells[0]) + ts - 1) // ts
    nty = (int(cells[1]) + ts - 1) // ts
    if ndim == 2:
        key = tx + ntx * ty
    else:
        tz = c[2] // ts
        key = tx + ntx * (ty + nty * tz)
    return valid, key


def persistent_rows(backends: list[str], repeats: int = 3) -> list[dict]:
    """After a tile sort, move markers for several steps (including a few
    leaving the domain) and keep the old buckets; geometry is recomputed from
    positions so results stay correct, but the tile hit rate and locality fall.
    """
    rows = []
    count = 1_000_000
    steps = 5
    rng = np.random.default_rng(123)
    from cunumpy.profiling import count_transfers

    for backend in backends:
        xp.set_backend("cupy" if backend == "gpu" else "numpy", strict=True)
        for ndim, n in ((2, 64), (3, 32)):
            mesh = b6_hierarchy(ndim, n)
            mesh.allocate_field("rho", centering="node", halo=1)
            tile = 16 if ndim == 2 else 8
            proto = ProtoData(mesh, backend=backend, n=count)
            points, charges = make_markers(ndim, count)
            proto.put_markers(points, charges)
            proto.build(1, tile)
            # host copy of sorted positions for hit-rate diagnostics
            if proto.gpu:
                cur = proto.sorted_points.get().copy()
                dst = proto.sorted_points
                dq = proto.sorted_charges
            else:
                cur = proto.sorted_points.copy()
                dst = proto.sorted_points
            _, old_key = tile_keys_numpy(
                cur, proto.origin, proto.spacing, proto.cells, proto.periodic,
                tile,
            )
            meta = {
                "family": "prototype", "suite": "persistent", "ndim": ndim,
                "count": count, "dtype": "float64", "threads": 1,
                "mode": "tile", "tile_size": tile, "steps": steps,
                "jitter_width": 0.002,
            }
            for step in range(1, steps + 1):
                # small random step, the same magnitude as the B6 benchmark
                jitter = 0.002 * (rng.random(cur.shape) - 0.5)
                cur = np.clip(cur + jitter, 1e-6, 1 - 1e-6).astype(np.float64)
                if proto.gpu:
                    dst.set(cur)
                else:
                    np.copyto(dst, cur)
                _, new_key = tile_keys_numpy(
                    cur, proto.origin, proto.spacing, proto.cells,
                    proto.periodic, tile,
                )
                hit = float(np.mean(new_key == old_key))
                meta_step = {**meta, "step": step, "tile_hit_fraction": hit}
                def dep():
                    proto.deposit(sorted_markers=True, reset=True)
                row = measure(
                    f"persistent_deposit_{ndim}d_t{step}_{backend}", backend,
                    dep, {**meta_step, "op": "deposit"},
                    repeats=repeats, cold=False,
                )
                sync(proto.gpu)
                row["charge"] = proto.field_charge()
                row["charge_rel_error"] = abs(
                    row["charge"] / float(charges.sum()) - 1.0
                )
                rows.append(row)
                def gather():
                    proto.gather(sorted_markers=True)
                rows.append(measure(
                    f"persistent_gather_{ndim}d_t{step}_{backend}", backend,
                    gather, {**meta_step, "op": "gather"},
                    repeats=repeats, cold=False,
                ))
            # after five steps: 5% leave the domain, 10% jump uniformly
            leave = int(0.05 * count)
            jump = int(0.10 * count)
            cur[:, :leave] = -0.5  # outside non-periodic domain
            idx = rng.choice(
                np.arange(leave, count, dtype=np.int64), size=jump, replace=False
            )
            cur[:, idx] = rng.random((ndim, jump))
            if proto.gpu:
                dst.set(cur)
            else:
                np.copyto(dst, cur)
            valid, new_key = tile_keys_numpy(
                cur, proto.origin, proto.spacing, proto.cells, proto.periodic,
                tile,
            )
            hit = float(np.mean(new_key[valid] == old_key[valid]))
            meta_invalid = {
                **meta, "step": "leave5_jump10",
                "tile_hit_fraction_valid": hit,
                "valid_fraction": float(np.mean(valid)),
            }
            def dep2():
                proto.deposit(sorted_markers=True, reset=True)
            row = measure(
                f"persistent_deposit_leave_jump_{ndim}d_{backend}", backend,
                dep2, {**meta_invalid, "op": "deposit"},
                repeats=repeats, cold=False,
            )
            sync(proto.gpu)
            row["charge"] = proto.field_charge()
            row["charge_rel_error_vs_valid"] = abs(
                row["charge"] / float(charges.sum() * np.mean(valid)) - 1.0
            )
            rows.append(row)
            # rebuild after the movement, measure cost and restored tile hit rate
            if proto.gpu:
                proto.points = proto.g(cur)
            else:
                proto.points = cur.copy()
            t0 = time.perf_counter()
            proto.build(1, tile)
            sync(proto.gpu)
            rebuild_ms = 1e3 * (time.perf_counter() - t0)
            if proto.gpu:
                cur2 = proto.sorted_points.get()
                perm2 = proto.perm.get()
            else:
                cur2 = proto.sorted_points
                perm2 = proto.perm
            valid2, after_key_sorted = tile_keys_numpy(
                cur2, proto.origin, proto.spacing, proto.cells, proto.periodic,
                tile,
            )
            # compare each rebuilt slot's key with the key of the marker it
            # was assigned to (perm2[slot] indexes the pre-rebuild cur)
            _, cur_key = tile_keys_numpy(
                cur, proto.origin, proto.spacing, proto.cells, proto.periodic,
                tile,
            )
            pidx = perm2
            ok = valid[pidx] & valid2
            hit2 = float(np.mean(after_key_sorted[ok] == cur_key[pidx][ok]))
            rows.append({
                **meta_invalid,
                "name": f"persistent_rebuild_after_leave_jump_{ndim}d_{backend}",
                "backend": backend, "op": "rebuild", "ms": rebuild_ms,
                "tile_hit_fraction_after_rebuild": hit2,
                "note": "rebuild after movement restores tile order; invalid markers go bucket 0",
            })
    return rows


# ---------------------------------------------------------------------------
# main prototype rows for all sizes


def prototype_main_rows(backends: list[str], ndims: list[int],
                        counts: list[int], suites: dict,
                        tile2d: int, tile3d: int, repeats: int) -> list[dict]:
    rows = []
    for backend in backends:
        xp.set_backend("cupy" if backend == "gpu" else "numpy", strict=True)
        for ndim in ndims:
            n = 64 if ndim == 2 else 32
            tile = tile2d if ndim == 2 else tile3d
            mesh = b6_hierarchy(ndim, n)
            mesh.allocate_field("rho", centering="node", halo=1)
            if "sweep" in suites and "sweep" not in suites:
                pass
            for count in counts:
                proto = ProtoData(mesh, backend=backend, n=count)
                do_shared = (
                    backend == "gpu" and count == 1_000_000 and
                    ((ndim == 2 and tile in (8, 16, 32)) or
                     (ndim == 3 and tile in (4, 8)))
                )
                rows.extend(_tile_rows(
                    proto, ndim, count, backend, 1, tile, "tile", threads=1,
                    repeats=repeats, suites=suites, do_shared=do_shared,
                ))
                if count == 1_000_000:
                    # cell order comparison at mid size (and for sort metric)
                    proto_cell = ProtoData(mesh, backend=backend, n=count)
                    rows.extend(_tile_rows(
                        proto_cell, ndim, count, backend, 2, 0, "cell",
                        threads=1, repeats=repeats, suites=suites,
                        do_shared=False,
                    ))
    return rows


def dedupe(rows: list[dict]) -> list[dict]:
    """Last row per name (suites can overlap)."""
    by = {}
    for r in rows:
        by[r["name"]] = r
    return list(by.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--family", default="all",
                        choices=("all", "baseline", "prototype", "validation"))
    parser.add_argument("--backend", default="all",
                        choices=("all", "cpu", "gpu"))
    parser.add_argument("--suites", default="validation,main")
    parser.add_argument("--ndim", default="2,3")
    parser.add_argument("--counts", default="100000,1000000,10000000")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tile2d", type=int, default=8)
    parser.add_argument("--tile3d", type=int, default=8)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.compile:
        compile_libs()
    backends = ["cpu", "gpu"] if args.backend == "all" else [args.backend]
    ndims = [int(v) for v in args.ndim.split(",") if v]
    counts = [int(v) for v in args.counts.split(",") if v]
    suites = {s for s in args.suites.split(",") if s}
    rows: list[dict] = []
    if "validation" in suites and args.family in ("all", "validation"):
        rows.extend(validation_rows())
    if "main" in suites and args.family in ("all", "baseline"):
        for backend in backends:
            for ndim in ndims:
                for count in counts:
                    if backend == "gpu" and count > 1_000_000:
                        # GPU baseline at 1e7 is memory-heavy; we still run it
                        # when asked explicitly (todo heavy wraps it)
                        pass
                    rows.extend(baseline_case(ndim, count, backend,
                                              repeats=args.repeats))
    if "main" in suites and args.family in ("all", "prototype"):
        rows.extend(prototype_main_rows(
            backends, ndims, counts, suites, args.tile2d, args.tile3d,
            args.repeats,
        ))
    if "sweep" in suites:
        rows.extend(sweep_rows(backends, [1_000_000], args.repeats))
    if "threads" in suites:
        rows.extend(thread_rows(repeats=args.repeats))
    if "uneven" in suites:
        rows.extend(uneven_rows(backends, repeats=args.repeats))
    if "persistent" in suites:
        rows.extend(persistent_rows(backends, repeats=args.repeats))
    rows = dedupe(rows)
    for row in rows:
        line = json.dumps(row)
        print(line, flush=True)
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(f"# wrote {len(rows)} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
