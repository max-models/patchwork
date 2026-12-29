"""Run a benchmark driver of either code, for profiling cases that put both on one page.

    python run_code.py --code patchwork --driver bench_mesh --profile-out prof.h5 --mode halo ...
    python run_code.py --code amrex --driver bench_mesh --profile-out prof.h5 --mode halo ...
    python run_code.py --merge RUN_DIR prof.h5 [options]  # afterwards, once per run

``--code patchwork`` runs ``<driver>.py`` with the options as they are. ``--code amrex`` runs
the AMReX build of the driver, ``$AMREX_BENCH_DIR/drv<ndim>/<driver>`` (the build directories
of ``cpp/``, see the README), with the options translated to its ParmParse parameters
(``--n`` to ``n_cell``, ``--box`` to ``max_grid_size``, ``--tile``, ``--nlevels``, ``--count``, ``--repeats``, ``--mode``;
patchwork's own options such as ``--backend`` are dropped) and ``--weak`` applied as the
patchwork drivers apply it. The AMReX driver profiles itself into one trace per rank beside
the profile; ``--merge`` turns them into the profile (``scope-profiler import-native``) and
writes the driver's JSON line from ``run.out``, with the scaling of the options, into
``run_metadata.json``.

Started once per rank by the launcher; it replaces itself with the driver, so MPI starts in
the driver.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: the --weak rounding of the cells per axis of each driver, as in the patchwork drivers
#: (bench_mesh: two fine tiles)
MULTIPLE = {"bench_solve": 8, "bench_particles": 16}

#: the unit of the work of the AMReX drivers' regions (the C API's work has none)
WORK_UNITS = {"b2.*": "cell", "b4.*": "cell", "b6.*": "marker"}

#: patchwork's options and AMReX's ParmParse parameters
PARAMETERS = {
    "n": "n_cell",
    "box": "max_grid_size",
    "tile": "tile",
    "nlevels": "nlevels",
    "count": "count",
    "repeats": "repeats",
    "mode": "mode",
}


def ranks() -> int:
    """The number of ranks of this launch, from the launcher's environment."""
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "MPI_LOCALNRANKS"):
        if os.environ.get(name):
            return int(os.environ[name])
    return 1


def amrex_command(driver: str, profile: str | None, options: list[str]) -> list[str]:
    """The AMReX driver and its ParmParse parameters for patchwork-style ``options``."""
    import profiled

    parser = argparse.ArgumentParser()
    parser.add_argument("--ndim", type=int, default=2)
    for option in PARAMETERS:
        parser.add_argument(f"--{option}")
    parser.add_argument("--weak", action="store_true")
    args, _ = parser.parse_known_args(options)  # patchwork's own options are dropped
    if args.weak:
        n = int(args.n or (128 if driver == "bench_mesh" else 64))
        tile = int(args.tile or 32)
        multiple = MULTIPLE.get(driver, 2 * tile)
        args.n = str(profiled.weak(n, args.ndim, multiple, ranks()))
        if args.count is not None:
            args.count = str(int(args.count) * ranks())
    base = Path(os.environ.get("AMREX_BENCH_DIR", HERE))
    binary = base / f"drv{args.ndim}" / driver
    command = [str(binary)]
    command += [
        f"{name}={value}"
        for option, name in PARAMETERS.items()
        if (value := getattr(args, option)) is not None
    ]
    if profile:
        command.append(f"profile_out={Path(profile).with_name('amrex')}")
    return command


def merge(run_dir: Path, profile: Path, options: list[str]) -> None:
    """The AMReX traces of a run as its profile, and its JSON line as ``run_metadata.json``."""
    traces = sorted(run_dir.glob("amrex_rank*.spt")) + sorted(
        run_dir.glob("amrex_rank*.h5")
    )
    if not traces:
        return  # a patchwork run: it wrote its profile itself
    subprocess.run(
        [
            str(Path(sys.executable).with_name("scope-profiler")),
            "import-native",
            *map(str, traces),
            "-o",
            str(profile),
            "--quiet",
            *(f"--work-unit={pattern}={unit}" for pattern, unit in WORK_UNITS.items()),
        ],
        check=True,
    )
    output = run_dir / "run.out"
    lines = output.read_text().splitlines() if output.is_file() else []
    found = [line for line in lines if line.startswith("{") and '"code"' in line]
    if found:
        import profiled

        row = {**json.loads(found[-1]), **profiled.launch("--weak" in options)}
        (run_dir / "run_metadata.json").write_text(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> None:
    """Replace this process with the driver, or merge a run's traces."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--merge"]:
        merge(Path(argv[1]), Path(argv[2]), argv[3:])
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code", choices=("patchwork", "amrex"), required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--profile-out", default=None)
    args, options = parser.parse_known_args(argv)
    if args.code == "patchwork":
        command = [sys.executable, str(HERE / f"{args.driver}.py"), *options]
        if args.profile_out:
            command += ["--profile-out", args.profile_out]
    else:
        command = amrex_command(args.driver, args.profile_out, options)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
