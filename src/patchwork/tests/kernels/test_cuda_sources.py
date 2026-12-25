"""The CUDA sources compile where they run: NVRTC, which has no system headers."""

from __future__ import annotations

import re
from pathlib import Path

import patchwork

KERNELS = Path(patchwork.__file__).parent / "kernels"
GUARDED = re.compile(r"#ifndef __CUDACC_RTC__.*?#endif", re.DOTALL)


def test_system_headers_are_hidden_from_nvrtc():
    sources = sorted([*KERNELS.glob("*.cu"), *KERNELS.glob("*.cuh")])
    assert sources
    for source in sources:
        text = GUARDED.sub("", source.read_text())
        found = re.findall(r"#include <(?!cunumpy/)[^>]*>", text)
        assert not found, f"{source.name}: {found}"
