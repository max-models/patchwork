"""The drawing behind ``CoordinateMap.show`` and ``AMRHierarchy.show``, by plasma-plots."""

from __future__ import annotations

from typing import Any


def show(domain: Any, field: str | None = None, **options: Any) -> Any:
    """Draw a map or a hierarchy, show the figure and return its ``PlotResult``."""
    try:
        from plasma_plots.mapped_domains import plot_mapped_domain
    except ImportError as error:
        raise ImportError(
            'show() needs a recent plasma-plots: uv add "patchwork-amr[plot]"'
        ) from error
    return plot_mapped_domain(domain, field, **options).show()
