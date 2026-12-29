"""The parallel scatter gate: a wide stencil below the node count still uses threads."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from cunumpy.kernel_testing import emulation_compiler

import patchwork

PROGRAM = """
#include <cstdint>
#include <cstdio>
#include "patchwork/kernels/grid_markers.hpp"

using namespace patchwork_grid;

// Every marker adds its value to node 0, whatever its position.
struct OneNode {
    static constexpr int size = 4;
    static void fill(double, i64, i64, i64* node, double* weight) {
        for (int a = 0; a < size; ++a) {
            node[a] = 0;
            weight[a] = a == 0 ? 1.0 : 0.0;
        }
    }
};

int main() {
    const double cell = 1.0 / 64.0;
    const double lower[3] = {0.0, 0.0, 0.0};
    const double cell_size[3] = {cell, cell, cell};
    const i64 num[3] = {64, 64, 64};
    const i64 periodic[3] = {0, 0, 0};
    const Grid<3> grid(lower, cell_size, num, periodic);
    const Layout<3> layout(num, 1);
    const i64 markers = 200000, nodes = 64 * 64 * 64;
    double* positions = new double[3 * markers];
    double* values = new double[markers];
    for (i64 m = 0; m < markers; ++m) {
        positions[m] = positions[markers + m] = positions[2 * markers + m] = 0.5;
        values[m] = 0.0;
    }
    // Chunk 0 gets 1e16 then 1, chunk 1 gets -1e16 then 1: serial gives 1, the
    // private planes summed chunk by chunk give 0.
    const i64 chunk1 = (markers + 2) / 3;
    values[0] = 1e16;
    values[1] = 1.0;
    values[chunk1] = -1e16;
    values[chunk1 + 1] = 1.0;
    double field[64 * 64 * 64] = {};
    scatter<3, OneNode>(grid, layout, positions, values, markers, field, nodes,
                        MAX_BUFFER_VALUES);
    std::printf("%.1f\\n", field[0]);
    delete[] positions;
    delete[] values;
    return 0;
}
"""


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
def test_a_wide_stencil_below_the_node_count_uses_the_threads(tmp_path):
    source, program = tmp_path / "gate.cpp", tmp_path / "gate"
    source.write_text(PROGRAM)
    include = Path(patchwork.__file__).parents[1]
    built = subprocess.run(
        [
            str(emulation_compiler()),
            *("-std=c++17", "-O2", "-fopenmp", f"-I{include}"),
            str(source),
            "-o",
            str(program),
        ],
        capture_output=True,
        text=True,
    )
    if built.returncode != 0:
        pytest.skip(f"no OpenMP compiler: {built.stderr.splitlines()[:1]}")
    result = subprocess.run(
        [str(program)],
        check=True,
        capture_output=True,
        text=True,
        env={"OMP_NUM_THREADS": "3"},
    )
    assert result.stdout.strip() == "0.0"
