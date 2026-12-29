"""Evaluate a ``Field`` as a labelled ``xarray.DataArray``, and plot it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
from maybempi import MPI
from methodcard import method

from patchwork.fields import _method_checks
from patchwork.fields.uniform import UniformMesh

if TYPE_CHECKING:
    import xarray as xr

    from patchwork.fields.field import Field

AXES = ("x", "y", "z")
#: The names an axis can have: those of an r–z hierarchy too.
SPATIAL = ("r", *AXES)

#: How many points a hierarchy interpolates at once.
CHUNK = 2**20

# Relative tolerance on the domain bounds, so that coordinates computed in
# floating point (e.g. ``np.linspace(lower, upper, n)``) are not rejected.
BOUNDS_RTOL = 1e-12


def _check_coordinate(
    axis: str, value: Any, lower: float, upper: float
) -> float | np.ndarray | xr.DataArray:
    """Validate one axis selection and return it as ``float`` data."""
    import xarray as xr

    if isinstance(value, xr.DataArray):
        values = value.astype(float)
    else:
        values = np.asarray(value, dtype=float)
        if values.ndim > 1:
            raise ValueError(
                f"{axis} must be a scalar or a one-dimensional coordinate sequence; "
                "pass xarray.DataArray coordinates sharing a dimension for scattered points"
            )
        if values.ndim == 1 and not values.size:
            raise ValueError(f"{axis} must contain at least one coordinate")

    data = np.asarray(values)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{axis} values must be finite")
    tol = BOUNDS_RTOL * max(abs(lower), abs(upper), upper - lower)
    if np.any((data < lower - tol) | (data > upper + tol)):
        raise ValueError(
            f"{axis} values must lie in the domain [{lower}, {upper}], "
            f"got values in [{data.min()}, {data.max()}]"
        )
    values = values.clip(lower, upper)
    return float(values) if np.ndim(values) == 0 else values


def _on_patches(
    field: Field,
    axes: tuple[str, ...],
    coordinates: dict[str, Any],
    component: int | None,
    name: str | None,
    units: str | None,
) -> xr.DataArray:
    """`evaluate_field` on a hierarchy: the points are gathered as markers. Collective."""
    import xarray as xr

    mesh = field.mesh
    chosen = {}
    for dim, axis in enumerate(axes):
        value = coordinates[axis]
        if value is None:
            nodes = np.array(mesh.node_positions(mesh.max_level, dim))
            value = nodes[:-1] if mesh.periodic[dim] else nodes  # the seam once
        else:
            value = _check_coordinate(axis, value, *map(float, mesh.bounds[dim]))
        if not isinstance(value, xr.DataArray):
            value = xr.DataArray(value, dims=(axis,) if np.ndim(value) else ())
        chosen[axis] = value
    grids = xr.broadcast(*chosen.values())
    size = grids[0].size
    values = np.empty((field.num_components, size))
    comm = mesh.comm
    for start in range(0, size, CHUNK):
        points = np.stack([g.data.flat[start : start + CHUNK] for g in grids])
        owner = np.asarray(mesh.owner(*points, name=field.storage))
        mine = owner == comm.Get_rank()
        found = np.zeros((field.num_components, points.shape[1]))
        found[:, mine] = xp.to_numpy(field.gather(points[:, mine]))
        if comm.Get_size() > 1:
            found = comm.allreduce(found, op=MPI.SUM)
        found[:, owner < 0] = np.nan  # no patch there
        values[:, start : start + CHUNK] = found
    dims = grids[0].dims
    coords: dict[Any, Any] = {}
    for axis, value in chosen.items():
        coords.update(value.coords)
        coords[axis] = value.variable
    shape = grids[0].shape
    if component is None and field.num_components > 1:
        data = values.T.reshape(*shape, field.num_components)
        dims = (*dims, "component")
        coords["component"] = np.arange(field.num_components)
    else:
        data = values[component or 0].reshape(shape)
        if component is not None:
            coords["component"] = component
    attrs = {"units": units} if units is not None else {}
    return xr.DataArray(data, dims=dims, coords=coords, name=name, attrs=attrs)


@method(
    equations={
        r"linear": r"G(x) = (1 - t)\, G_k + t\, G_{k+1}, \qquad t = \frac{x - x_k}{h}, \quad x_k \le x \le x_{k+1}, \qquad \text{multilinear in several axes}",
        r"seam": r"G(x^{\mathrm{hi}}) = G_0 \text{ on a periodic axis}",
        r"bounds": r"x \leftarrow \mathrm{clamp}(x, x^{\mathrm{lo}}, x^{\mathrm{hi}}) \text{ if } x^{\mathrm{lo}} - \epsilon \le x \le x^{\mathrm{hi}} + \epsilon, \qquad \epsilon = 10^{-12} \max\left(|x^{\mathrm{lo}}|, |x^{\mathrm{hi}}|, x^{\mathrm{hi}} - x^{\mathrm{lo}}\right)",
    },
    assumptions=(
        "xarray's linear `interp` on the gathered field, whatever weighting the field is used with",
        "coordinates farther outside the domain, or not finite, raise `ValueError`",
    ),
    symbolic=_method_checks.evaluation_rules,
)
def evaluate_field(
    field: Field,
    coordinates: dict[str, Any],
    component: int | None = None,
    name: str | None = None,
    units: str | None = None,
) -> xr.DataArray:
    """Evaluate ``field`` on the requested coordinates; see ``Field.evaluate``."""
    import xarray as xr

    uniform = isinstance(field.mesh, UniformMesh)
    if not uniform and field.mesh.mapped:
        raise NotImplementedError(
            "a field on a mapped hierarchy has no axes x and y to evaluate it along: use "
            "field.gather for points, or mesh.to_xarray for the patches of a level"
        )
    cylindrical = not uniform and field.mesh.cylindrical
    axes = ("r", "z") if cylindrical else AXES[: field.ndim]
    for axis, value in coordinates.items():
        if value is not None and axis not in axes:
            raise ValueError(
                f"{axis!r} is not an axis of a {field.ndim}D field; its axes are {axes}"
            )
    if component is not None and not 0 <= component < field.num_components:
        raise IndexError(
            f"component {component} is out of range for a field with "
            f"{field.num_components} components"
        )

    if not uniform:
        return _on_patches(field, axes, coordinates, component, name, units)

    # Collective under MPI: every rank gathers the global field.
    data = np.asarray(field.to_numpy())
    grid_points = [
        np.asarray(xp.to_numpy(points), dtype=float)
        for points in field.mesh.get_grid_points()
    ]
    lower = [float(bound) for bound in field.mesh.lower_bound]
    upper = [float(bound) for bound in field.mesh.upper_bound]

    if component is not None:
        data = data[..., component]
    elif field.num_components == 1:
        data = data[..., 0]
    dims = axes + (("component",) if data.ndim > field.ndim else ())
    coords: dict[str, Any] = dict(zip(axes, grid_points, strict=True))
    if "component" in dims:
        coords["component"] = np.arange(field.num_components)
    elif component is not None:
        coords["component"] = component
    attrs = {"units": units} if units is not None else {}
    nodes = xr.DataArray(data, dims=dims, coords=coords, name=name, attrs=attrs)

    selection = {
        axis: _check_coordinate(axis, value, lower[dim], upper[dim])
        for dim, (axis, value) in enumerate(
            zip(axes, (coordinates.get(a) for a in axes), strict=True)
        )
        if value is not None
    }
    if not selection:
        return nodes

    # A periodic axis stores n nodes over its length; repeat the first node at
    # the upper bound so that interpolation across the seam wraps around.
    for dim, axis in enumerate(axes):
        if field.mesh.periodic[dim] and axis in selection:
            seam = nodes.isel({axis: [0]}).assign_coords({axis: [upper[dim]]})
            nodes = xr.concat([nodes, seam], dim=axis)

    return nodes.interp(selection, method="linear", assume_sorted=True)


def export_field(field: Field, path: Any) -> None:
    """Write a field on a uniform grid to a NetCDF file; see ``Field.export``."""
    mesh = field.mesh
    array = evaluate_field(field, {}, name="field")
    array.attrs.update(
        lower_bound=[float(v) for v in mesh.lower_bound],
        upper_bound=[float(v) for v in mesh.upper_bound],
        periodic=[int(flag) for flag in mesh.periodic],
        num_components=field.num_components,
    )
    if mesh.mpi_rank == 0:
        array.to_netcdf(path)
    if mesh.mpi_size > 1:
        mesh.comm.Barrier()


def _title(array: xr.DataArray) -> str | None:
    """Name the plot after the array and the coordinates fixed by the selection."""
    fixed = [
        f"{dim} = {float(array.coords[dim]):.4g}"
        for dim in SPATIAL
        if dim in array.coords and dim not in array.dims
    ]
    parts = ([array.name] if array.name else []) + fixed
    return ", ".join(str(part) for part in parts) or None


def _shared(value: Any) -> bool:
    """Whether a coordinate has a dimension of its own name, as scattered points have."""
    return bool(set(getattr(value, "dims", ())) - set(SPATIAL))


def plot_field(
    field: Field,
    coordinates: dict[str, Any],
    component: int | None = None,
    name: str | None = None,
    units: str | None = None,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """Plot ``field`` with plasma-plots; see ``Field.plot``."""
    import matplotlib.pyplot as plt
    import plasma_plots  # noqa: F401  (registers the ``.plasma`` accessor)

    # Resolve the pyplot backend before plasma-plots draws inside
    # ``plt.rc_context``: if the first figure of a Jupyter kernel is created in
    # there, leaving the context resets the interactive flag that IPython just
    # set, and later figures are no longer shown inline.
    # TODO: remove once patchwork requires a plasma-plots release that keeps the
    # interactive state itself (fixed after 0.1.1).
    plt.switch_backend(plt.get_backend())

    if component is None and field.num_components > 1:
        raise ValueError(
            f"the field has {field.num_components} components; choose one with "
            "component=, or plot field.magnitude()"
        )

    if field.ndim == 3 and all(
        np.ndim(v) for v in coordinates.values() if v is not None
    ):
        # no axis is fixed: the midplane of the domain in z
        lower, upper = field.mesh.lower_bound[2], field.mesh.upper_bound[2]
        if not any(_shared(value) for value in coordinates.values()):
            coordinates = {**coordinates, "z": 0.5 * float(lower + upper)}
    array = evaluate_field(
        field, coordinates, component=component, name=name, units=units
    )

    spatial = [dim for dim in array.dims if dim in SPATIAL]
    if len(spatial) != array.ndim:
        raise ValueError(
            f"cannot plot an evaluation with dimensions {array.dims}; "
            "plot() needs a line or a plane of x, y, z coordinates"
        )
    kwargs.setdefault("title", _title(array))
    if array.ndim == 1:
        return array.plasma.plot.lineout(x=spatial[0], ax=ax, **kwargs)
    if array.ndim == 2:
        return array.plasma.plot.slice(x=spatial[0], y=spatial[1], ax=ax, **kwargs)
    raise ValueError(
        "cannot plot a single point; select at most one coordinate per axis"
    )
