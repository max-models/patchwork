"""The time driver's overhead against the same subcycling loop written by hand.

Both loops advance the same two-level periodic box, Gaussian blob, upwind
advection and FluxRegister refluxing for the same steps and dt, on one rank.
The hand-written loop copies the coarse old state, writes the coarse state
interpolated in time into a field of its own, calls ``exchange_halos``,
``FluxRegister.update`` and ``reflux`` exactly as ``TimeStepper`` does, and
calls the same ``advance(level, dt)`` callback through ``AmrLevel.update``.

Prints a JSON line with the median seconds per coarse step of each and the
driver's overhead (ratio - 1).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from patchwork import AMRHierarchy, FluxRegister
from patchwork.time import TimeStepper


def blob(x, y):
    """The Gaussian blob of the test, 1 + exp(-|x - c|^2 / 0.01)."""
    return 1.0 + np.exp(-((x - 0.3) ** 2 + (y - 0.35) ** 2) / 0.01)


def upwind(patch):
    """Upwind face fluxes on one patch."""
    array = patch.field("u")
    u = np.asarray(array.local_with_halos)
    h = array.layout.halo[0]
    nx, ny = array.layout.local_shape
    rows = u[h - 1 : h + nx + 1, h : h + ny]
    columns = u[h : h + nx, h - 1 : h + ny + 1]
    return rows[:-1], 0.5 * columns[:, :-1]


def make_mesh():
    """The two-level periodic mesh with the initial blob."""
    mesh = AMRHierarchy((16, 16), periodic=(True, True))
    mesh.add_patch(1, ((8, 24), (8, 24)))
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = blob(x, y)
    mesh.restrict("u")
    return mesh


def advance(level, dt):
    """The common callback: upwind advection through the flux register."""
    level.update("u", upwind, dt)


def driver_seconds(steps: int, dt: float, repeats: int) -> list[float]:
    """Median seconds per step of `TimeStepper` over ``repeats`` runs."""
    values = []
    for _ in range(repeats):
        mesh = make_mesh()
        stepper = TimeStepper(mesh, "u", advance, dt=dt)
        start = time.perf_counter()
        stepper.run(steps)
        values.append((time.perf_counter() - start) / steps)
    return values


def manual_seconds(steps: int, dt: float, repeats: int) -> list[float]:
    """Median seconds per step of the hand-written loop over ``repeats`` runs."""
    ratio = 2
    values = []
    for _ in range(repeats):
        mesh = make_mesh()
        mesh.allocate_field("u_old", halo=1)
        mesh.allocate_field("u_between", halo=1)
        register = FluxRegister(mesh)
        for patch in mesh.local_patches:
            patch.field("u_old").local[...] = patch.field("u").local
        start = time.perf_counter()
        now = 0.0
        for _ in range(steps):
            coarse = [p for p in mesh.local_patches if p.level == 0]
            fine = [p for p in mesh.local_patches if p.level == 1]
            for patch in coarse:
                patch.field("u_old").local[...] = patch.field("u").local
            mesh.exchange_halos("u", level=0)
            register.update("u", upwind, dt, level=0)
            for sub in range(ratio):
                theta = sub / ratio
                for patch in coarse:
                    before = patch.field("u_old").local
                    after = patch.field("u").local
                    patch.field("u_between").local[...] = (
                        1.0 - theta
                    ) * before + theta * after
                for patch in fine:
                    patch.field("u_old").local[...] = patch.field("u").local
                mesh.exchange_halos("u", level=1, below="u_between")
                register.update("u", upwind, dt / ratio, level=1)
            register.reflux("u", level=0)
            now += dt
        values.append((time.perf_counter() - start) / steps)
    return values


def main() -> int:
    """Time both loops and print their medians and overhead as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dt", type=float, default=0.2 / 32.0 / 1.5)
    args = parser.parse_args()
    driver = driver_seconds(args.steps, args.dt, args.repeats)
    manual = manual_seconds(args.steps, args.dt, args.repeats)
    driver_median = statistics.median(driver)
    manual_median = statistics.median(manual)
    print(
        json.dumps(
            {
                "steps": args.steps,
                "repeats": args.repeats,
                "driver_s_per_step": driver_median,
                "manual_s_per_step": manual_median,
                "overhead_ratio": driver_median / manual_median,
                "overhead_percent": 100.0 * (driver_median / manual_median - 1.0),
                "driver_samples": driver,
                "manual_samples": manual,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
