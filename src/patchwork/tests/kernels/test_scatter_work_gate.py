"""The cost gate of the private-copy scatters: wide work runs on threads below the node count."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from cunumpy.kernel_testing import emulation_compiler

import patchwork

PROGRAM = """
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "patchwork/kernels/grid_paths.hpp"

using namespace patchwork_grid;

int main() {
    const i64 n = 64;
    const double cell = 1.0 / n;
    const double lower[3] = {0.0, 0.0, 0.0};
    const double cell_size[3] = {cell, cell, cell};
    const i64 num[3] = {n, n, n};
    const i64 bounded[3] = {0, 0, 0};
    const i64 periodic[3] = {1, 1, 1};
    const Grid<3> closed(lower, cell_size, num, bounded);
    const Grid<3> open(lower, cell_size, num, periodic);
    const Layout<3> nodes(num, 1);
    const Layout<3> edges(num, 3);
    const i64 markers = 20000, size = n * n * n;

    // A form scatter below the node count: serial adds 1e16 + 1 - 1e16 + 1 to 1, the
    // private copies of three threads sum their chunks to 0.
    {
        std::vector<double> positions(3 * markers, 0.0), values(markers, 0.0);
        values[0] = 1e16;
        values[1] = 1.0;
        const i64 chunk = (markers + 2) / 3;
        values[chunk] = -1e16;
        values[chunk + 1] = 1.0;
        std::vector<double> serial(size, 0.0), parallel(size, 0.0);
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        scatter_forms<3>(closed, nodes, 1, 3, positions.data(), values.data(), markers,
                         serial.data());
#ifdef _OPENMP
        omp_set_num_threads(3);
#endif
        scatter_forms<3>(closed, nodes, 1, 3, positions.data(), values.data(), markers,
                         parallel.data());
        std::printf("forms %.1f %.1f\\n", serial[0], parallel[0]);
    }

    // A second parallel call on a smaller grid reuses and shrinks the scratch buffer.
    {
        const i64 small_n = 4;
        const double small_cell = 1.0 / small_n;
        const double small_size[3] = {small_cell, small_cell, small_cell};
        const i64 small_num[3] = {small_n, small_n, small_n};
        const Grid<3> small(lower, small_size, small_num, bounded);
        const Layout<3> small_layout(small_num, 1);
        std::vector<double> positions(3 * markers, 0.0), values(markers, 1.0);
        std::vector<double> field(small_layout.size(), 0.0);
#ifdef _OPENMP
        omp_set_num_threads(3);
#endif
        scatter_forms<3>(small, small_layout, 1, 3, positions.data(), values.data(),
                         markers, field.data());
        std::printf("reuse %.1f\\n", field[0]);
    }

    // The same form on a larger grid is below the cost gate: serial, so 1 remains.
    {
        const i64 big_n = 128;
        const double big_cell = 1.0 / big_n;
        const double big_size[3] = {big_cell, big_cell, big_cell};
        const i64 big_num[3] = {big_n, big_n, big_n};
        const Grid<3> big(lower, big_size, big_num, bounded);
        const Layout<3> big_layout(big_num, 1);
        std::vector<double> positions(3 * markers, 0.0), values(markers, 0.0);
        values[0] = 1e16;
        values[1] = 1.0;
        const i64 chunk = (markers + 2) / 3;
        values[chunk] = -1e16;
        values[chunk + 1] = 1.0;
        std::vector<double> field(big_layout.size(), 0.0);
#ifdef _OPENMP
        omp_set_num_threads(3);
#endif
        scatter_forms<3>(big, big_layout, 1, 3, positions.data(), values.data(),
                         markers, field.data());
        std::printf("gate %.1f\\n", field[0]);
    }

    // Spline path deposits below the node count: the serial and thread order agree to
    // round-off but not bitwise (the old gate left both serial).
    {
        unsigned long long state = 1234567;
        auto random = [&]() {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            return (double)((state >> 11) & ((1ULL << 53) - 1)) / (double)(1ULL << 53);
        };
        std::vector<double> start(3 * markers), end(3 * markers), charges(markers);
        for (i64 i = 0; i < markers; ++i) {
            const double x = random(), y = random(), z = random();
            start[i] = x;
            start[markers + i] = y;
            start[2 * markers + i] = z;
            end[i] = x + 0.003 * (random() - 0.5);
            end[markers + i] = y + 0.003 * (random() - 0.5);
            end[2 * markers + i] = z + 0.003 * (random() - 0.5);
            charges[i] = random();
        }
        std::vector<double> serial(edges.size(), 0.0), parallel(edges.size(), 0.0);
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        deposit_paths_spline<3>(open, edges, 2, start.data(), end.data(), charges.data(),
                                markers, serial.data());
#ifdef _OPENMP
        omp_set_num_threads(3);
#endif
        deposit_paths_spline<3>(open, edges, 2, start.data(), end.data(), charges.data(),
                                markers, parallel.data());
        double difference = 0.0, scale = 0.0;
        for (i64 i = 0; i < edges.size(); ++i) {
            difference = std::max(difference, std::fabs(serial[i] - parallel[i]));
            scale = std::max(scale, std::fabs(serial[i]));
        }
        std::printf("paths %.3e %.3e\\n", difference, scale);
    }
    return 0;
}
"""


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
def test_wide_scatters_below_the_node_count_use_the_threads(tmp_path):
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
    result = subprocess.run([str(program)], check=True, capture_output=True, text=True)
    lines = dict(line.split(maxsplit=1) for line in result.stdout.strip().splitlines())
    assert lines["forms"].split() == ["1.0", "0.0"]
    assert lines["reuse"].split() == ["20000.0"]
    assert lines["gate"].split() == ["1.0"]
    difference, scale = (float(value) for value in lines["paths"].split())
    assert 0.0 < difference < 1e-9 * scale
