"""Spike prototype: minimal 1D two-level subcycling with time-interpolated halos.

Uses only existing patchwork primitives (AMRHierarchy, exchange_halos,
FluxRegister) on a scratch branch: coarse step dt, ratio fine steps dt/ratio,
linear-in-time coarse state written into a ``u_between`` field for the fine
halo ``below`` input, FluxRegister update/reflux.  Tests exact time
interpolation of a field linear in space and time, conservation over many
steps, first-order convergence against an analytic advected sine, and one-rank
timing for ratio 2 and 3.

Run: ``uv run python prototypes/cutcell_subcycling/subcycling_1d.py``
"""

from __future__ import annotations

import json
import time

import numpy as np

from patchwork import AMRHierarchy, CompositeCells, FluxRegister


def build_mesh(n: int, ratio: int):
    """A periodic unit line with one middle-half fine patch."""
    mesh = AMRHierarchy((n,), periodic=(True,), refinement_ratio=ratio)
    b0, b1 = n // 4, 3 * n // 4
    mesh.add_patch(1, ((b0 * ratio, b1 * ratio),))
    mesh.allocate_field("u", halo=1)
    mesh.allocate_field("u_old", halo=1)
    mesh.allocate_field("u_between", halo=1)
    return mesh


def upwind_flux(patch):
    """First-order upwind face fluxes along the line."""
    array = patch.field("u")
    u = np.asarray(array.local_with_halos)
    h = array.layout.halo[0]
    (nb,) = array.layout.local_shape
    rows = u[h - 1 : h + nb + 1]
    return (rows[:-1],)


def snapshot(level_patches, source: str, target: str):
    """Copy the own cells of ``source`` into ``target`` on these patches."""
    for patch in level_patches:
        patch.field(target).local[...] = patch.field(source).local


def interpolate_coarse(coarse_patches, theta: float):
    """Write the coarse old/new linear-in-time state at fraction ``theta``."""
    for patch in coarse_patches:
        old = patch.field("u_old").local
        new = patch.field("u").local
        patch.field("u_between").local[...] = old + theta * (new - old)


def halo_points(mesh, level: int):
    """Yield (field array, mask of halo points inside the periodic domain)."""
    for patch in mesh.local_patches:
        if patch.level != level:
            continue
        array = patch.field("u")
        storage = array.local_with_halos
        h = array.layout.halo[0]
        own = np.zeros(storage.shape, dtype=bool)
        own[h:-h] = True
        yield array, storage, ~own


def linear(x):
    """A field linear in space."""
    return 1.0 + 2.0 * x


def test_time_interpolation():
    """Check the time-interpolated fine halos for a linear-in-time field."""
    mesh = build_mesh(16, 2)
    for patch in mesh.local_patches:
        (x,) = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = linear(x)
        patch.field("u_old").local[...] = linear(x)
    # coarse new state = old + 0.5 in time (linear field in time)
    dt = 0.5
    for patch in mesh.patches_at_level(0):
        if patch.is_local:
            patch.field("u").local[...] += dt
            patch.field("u_old").local[...] = patch.field("u").local - dt
    errors = {}
    for theta in (0.0, 0.25, 0.5, 0.75, 1.0):
        interpolate_coarse(mesh.patches_at_level(0), theta)
        mesh.exchange_halos("u", level=1, below="u_between")
        err = 0.0
        for patch in mesh.patches_at_level(1):
            if not patch.is_local:
                continue
            array = patch.field("u")
            storage = np.asarray(array.local_with_halos)
            h = array.layout.halo[0]
            # periodic halo indices: h-1 wraps from the high end, size-h from low
            (nx,) = mesh.level_shape(1)
            dx = mesh.spacing(1)[0]
            (i0, i1) = patch.box[0]
            for idx in range(storage.size):
                local = idx - h
                if 0 <= local < storage.shape[0] - 2 * h:
                    continue
                global_i = (i0 + local) % nx
                expected = linear((global_i + 0.5) * dx) + theta * dt
                err = max(err, abs(storage[idx] - expected))
        errors[str(theta)] = err
    return errors


def advance_loop(mesh, steps: int, dt: float, ratio: int, flux):
    """Run two-level subcycling with time-interpolated fill and reflux."""
    register = FluxRegister(mesh)
    coarse = [p for p in mesh.local_patches if p.level == 0]
    fine = [p for p in mesh.local_patches if p.level == 1]
    for _ in range(steps):
        snapshot(coarse, "u", "u_old")
        mesh.exchange_halos("u", level=0)
        register.update("u", flux, dt, level=0)
        for sub in range(ratio):
            theta = sub / ratio
            interpolate_coarse(coarse, theta)
            snapshot(fine, "u", "u_old")
            mesh.exchange_halos("u", level=1, below="u_between")
            register.update("u", flux, dt / ratio, level=1)
        register.reflux("u", level=0)
    return register


def main() -> int:
    """Run the interpolation, conservation, timing and convergence checks."""
    report = {"prototype": "subcycling_1d", "one_rank_cpu": True}
    report["linear_time_halo_max_error"] = test_time_interpolation()

    conservation = []
    for ratio in (2, 3):
        mesh = build_mesh(24, ratio)
        for patch in mesh.local_patches:
            (x,) = patch.local_cell_centers(mesh, "u")
            patch.field("u").local[...] = 1.0 + np.exp(-((x - 0.3) ** 2) / 0.01)
        mesh.restrict("u")
        before = mesh.integral("u")
        steps = 200 if ratio == 2 else 120
        dt = 0.2 * mesh.spacing(1)[0] / ratio  # = 0.2 * dx_fine / v
        t0 = time.perf_counter()
        advance_loop(mesh, steps, dt, ratio, upwind_flux)
        elapsed = time.perf_counter() - t0
        rel = abs(mesh.integral("u") - before) / before
        conservation.append(
            {
                "ratio": ratio,
                "steps": steps,
                "reasonably_small": rel < 1e-13,
                "relative_integral_drift": rel,
                "seconds": elapsed,
                "ms_per_coarse_step": 1e3 * elapsed / steps,
            }
        )
    report["conservation_and_timing"] = conservation

    conv = []
    for n in (16, 32, 64):
        ratio = 2
        mesh = build_mesh(n, ratio)
        # exact advected sine; periodic unit line, velocity 1, final time 0.05
        for patch in mesh.local_patches:
            (x,) = patch.local_cell_centers(mesh, "u")
            patch.field("u").local[...] = np.sin(2 * np.pi * x)
        mesh.restrict("u")
        t_end = 0.05
        dt = 0.2 * mesh.spacing(1)[0] / ratio  # coarse CFL = 0.2 on the coarse grid
        steps = int(np.ceil(t_end / dt))
        advance_loop(mesh, steps, t_end / steps, ratio, upwind_flux)
        cells = CompositeCells(mesh)
        x = cells.centers[:, 0]
        exact = np.sin(2 * np.pi * (x - t_end))
        error = float(np.sum(np.abs(cells.from_patches("u") - exact) * cells.volumes))
        conv.append({"n": n, "steps": steps, "l1_error": error})
    orders = [
        float(np.log2(conv[i]["l1_error"] / conv[i + 1]["l1_error"]))
        for i in range(len(conv) - 1)
    ]
    report["convergence"] = {"levels": conv, "orders": orders}
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
