# Compiled core: C++ against Rust (a finished prototype)

A prototype for the question "would a compiled core make patchwork faster, and in which
language?": the halo and restriction schedules of a hierarchy computed in one compiled
call, written twice (C++17 and Rust) with the same algorithm and C ABI, and executed
either on patchwork's patch objects or as flat gather/scatter indices. `RESULTS.md` has
its measurements (2026-12-07): C++ and Rust were equally fast; the speed came from the
layout (one flat array per field, schedules as index arrays), not from the language.

It led to patchwork's index schedules: the C++ kernel `kernels/mesh_schedules` (with a
Pyccel version), `patchwork.mesh.schedules` and `mpiarray.IndexPlan`; their B4 timings
are in `benchmarks/amrex/RESULTS.md`. The prototype's code (`cpp/`, `rust/`, `core.py`,
`check.py`, `bench.py`) is in commit c701f25 (branch `claude/patchwork-rust-rewrite-dnam74`).
