"""The method cards of the fields and kernels: complete, seen by the docs, and checked.

The patchwork suite in ``tests/unit/test_method_cards.py`` covers every card of the
package; this one keeps the field cards beside the code they came with, as in the suite
of the fields package before it moved here.
"""

from __future__ import annotations

import methodcard.export as mc_export
import methodcard.testing as mc_testing
from methodcard.registry import entries

mc_testing.load("patchwork")
_prefixes = ("patchwork.fields.", "patchwork.kernels.")
_found = {
    name: entry
    for name, entry in entries("patchwork").items()
    if name.startswith(_prefixes)
}
_entries = mc_testing.entries
_export = mc_export.export


def _field_entries(package: str | None = None) -> dict:
    if package == "patchwork":
        return _found
    return _entries(package)


def _field_export(package: str, paths: list) -> dict:
    cards = _export(package, paths)
    cards["cards"] = [
        card for card in cards["cards"] if card["name"].startswith(_prefixes)
    ]
    return cards


mc_testing.entries = _field_entries  # type: ignore[assignment]
mc_export.export = _field_export  # type: ignore[assignment]

TestMethodCards = mc_testing.method_suite("patchwork")
