"""Every kernel source of the wheel is listed in the package-data patterns."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
KERNELS = ROOT / "src" / "patchwork" / "kernels"


def _patterns() -> list[str]:
    text = (ROOT / "pyproject.toml").read_text()
    block = text.split("[tool.setuptools.package-data]", 1)[1].split("\n[", 1)[0]
    patterns = []
    for line in block.splitlines():
        if "=" in line:
            patterns.extend(re.findall(r'"([^"]+)"', line.split("=", 1)[1]))
    return patterns


def test_every_kernel_source_is_in_the_wheel():
    """Each header, CUDA and C/C++ source matches a package-data pattern."""
    patterns = _patterns()
    sources = sorted(
        path
        for path in KERNELS.rglob("*")
        if path.is_file()
        and (
            path.suffix in {".h", ".hpp", ".cuh", ".cu", ".c", ".cpp"}
            and path.suffix != ".py"
        )
    )
    assert sources
    missing = []
    for path in sources:
        rel = path.relative_to(KERNELS).as_posix()
        if not any(
            fnmatch.fnmatch(path.name, pattern) or fnmatch.fnmatch(rel, pattern)
            for pattern in patterns
        ):
            missing.append(rel)
    assert not missing, missing
