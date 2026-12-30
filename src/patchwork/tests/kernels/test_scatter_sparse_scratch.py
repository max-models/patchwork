"""The sparse-plane scatter reuses its scratch buffer across calls."""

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
#include <cstdlib>
#include <new>
#include <vector>

#include "patchwork/kernels/grid_markers.hpp"

static std::size_t large_allocations = 0;
static constexpr std::size_t LARGE = 1u << 20;

void* operator new(std::size_t size) {
    if (size >= LARGE) ++large_allocations;
    void* p = std::malloc(size ? size : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using namespace patchwork_grid;

int main() {
    int max = 1;
#ifdef _OPENMP
    max = omp_get_max_threads();
#endif
    const int threads = max < 3 ? max : 3;
    std::printf("threads %d\\n", threads);
    if (threads < 2) return 0;
    const i64 n = 64, markers = 100000;
    const double cell = 1.0 / n, lower[3] = {0.0, 0.0, 0.0};
    const double cell_size[3] = {cell, cell, cell};
    const i64 num[3] = {n, n, n}, periodic[3] = {1, 1, 1};
    const Grid<3> grid(lower, cell_size, num, periodic);
    const Layout<3> layout(num, 1);
    std::vector<double> positions(3 * markers), values(markers);
    unsigned long long state = 1234567;
    auto random = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (double)((state >> 11) & ((1ULL << 53) - 1)) / (double)(1ULL << 53);
    };
    for (i64 i = 0; i < 3 * markers; ++i) positions[i] = random();
    for (i64 i = 0; i < markers; ++i) values[i] = random();

    std::vector<double> reference(layout.size(), 0.0), field(layout.size(), 0.0);
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    scatter<3, Spline<2>>(grid, layout, positions.data(), values.data(), markers,
                          reference.data(), layout.size(), MAX_BUFFER_VALUES);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    large_allocations = 0;
    scatter<3, Spline<2>>(grid, layout, positions.data(), values.data(), markers,
                          field.data(), layout.size(), MAX_BUFFER_VALUES);
    const std::size_t first = large_allocations;
    large_allocations = 0;
    double difference = 0.0, scale = 0.0;
    for (i64 i = 0; i < layout.size(); ++i) {
        difference = std::max(difference, std::fabs(reference[i] - field[i]));
        scale = std::max(scale, std::fabs(reference[i]));
    }
    std::fill(field.begin(), field.end(), 0.0);
    scatter<3, Spline<2>>(grid, layout, positions.data(), values.data(), markers,
                          field.data(), layout.size(), MAX_BUFFER_VALUES);
    const std::size_t second = large_allocations;
    std::printf("allocations %zu %zu\\n", first, second);
    for (i64 i = 0; i < layout.size(); ++i) {
        difference = std::max(difference, std::fabs(reference[i] - field[i]));
        scale = std::max(scale, std::fabs(reference[i]));
    }
    std::printf("difference %.3e %.3e\\n", difference, scale);
    return 0;
}
"""


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
def test_sparse_plane_scatter_reuses_its_buffer(tmp_path):
    source, program = tmp_path / "scratch.cpp", tmp_path / "scratch"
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
    if lines["threads"] == "1":
        pytest.skip("needs more than one core")
    first, second = lines["allocations"].split()
    assert int(first) >= 1
    assert int(second) == 0
    difference, scale = (float(value) for value in lines["difference"].split())
    assert difference < 1e-12 * scale
