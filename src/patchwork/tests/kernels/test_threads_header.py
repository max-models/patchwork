"""The loops of ``threads.hpp`` built without OpenMP, as Apple clang builds them."""

import subprocess
from pathlib import Path

from cunumpy.kernel_testing import emulation_compiler

import patchwork

PROGRAM = """
#include "patchwork/kernels/threads.hpp"
#include <cstdio>
int main() {
    for (int threads : {1, 4}) {
        long rows = 0;
        patchwork_threads::split(100, threads, [&](std::int64_t a, std::int64_t b) { rows += b - a; });
        double sum = patchwork_threads::sum_rows(100, threads, [](std::int64_t) { return 1.0; });
        std::printf("%ld %g\\n", rows, sum);
    }
}
"""


def test_every_row_is_done_without_openmp(tmp_path):
    source, program = tmp_path / "split.cpp", tmp_path / "split"
    source.write_text(PROGRAM)
    include = Path(patchwork.__file__).parents[1]
    subprocess.run(
        [emulation_compiler(), "-std=c++17", f"-I{include}", source, "-o", program],
        check=True,
    )
    result = subprocess.run([program], check=True, capture_output=True, text=True)
    assert result.stdout.split("\n")[:2] == ["100 100", "100 100"]
