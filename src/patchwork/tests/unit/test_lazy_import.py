"""``import patchwork`` loads its modules on first use."""

import subprocess
import sys

import pytest

import patchwork


def _fresh(code: str) -> None:
    """Run ``code`` in a new interpreter, where nothing is imported yet."""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_loads_no_heavy_package() -> None:
    _fresh(
        "import sys, patchwork\n"
        "loaded = {'scipy', 'astropy', 'patchwork.mesh', 'patchwork.solvers'} & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )


def test_every_public_name_loads() -> None:
    """Also after all modules are imported, which sets them as attributes of the package."""
    _fresh(
        "import importlib, types, patchwork as package\n"
        "assert set(package.__all__) <= set(dir(package))\n"
        "for module in set(package._MODULES.values()):\n"
        "    importlib.import_module(module)\n"
        "for name in package.__all__:\n"
        "    value = getattr(package, name)\n"
        "    assert name in ('bsplines', '__version__') or not isinstance(value, types.ModuleType), name\n"
    )


def test_unknown_name_is_an_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        patchwork.nothing  # noqa: B018
