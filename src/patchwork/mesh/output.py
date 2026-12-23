"""Hierarchies in HDF5 files (output and restart), and their fields as xarray datasets.

`save` writes the patches of a hierarchy, its geometry and its fields into one file, and
`load` builds the hierarchy again, on any number of ranks; `to_xarray` labels the fields of
one patch or of one level. They are the methods `AMRHierarchy.save`, `AMRHierarchy.load` and
`AMRHierarchy.to_xarray`.

The file::

    /                       attributes "format" and "format_version"
    /hierarchy              JSON: shape, bounds, geometry, map, placement, fields
    /levels, /boxes         level and box (cells of the level) of every patch
    /rank_groups            index of each patch's group of ranks in the JSON's "rank_groups"
    /axis_nodes/<axis>      base nodes of a graded axis
    /patches/<number>/<field>   the values of a field on a patch, without halos
    /attributes             attributes: those of the hierarchy (`AMRHierarchy.attrs`)
"""

from __future__ import annotations

import inspect
import json
import os
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp

from patchwork._profiling import PROFILE_TAGS
from patchwork.mesh.hierarchy import AMRHierarchy, IndexBox, Patch, staggering
from patchwork.mesh.mapping import MAPS

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import xarray as xr

FORMAT = "patchwork hierarchy"
#: The version of the layout of the file; a file of another version is refused.
FORMAT_VERSION = 1


def _h5py() -> Any:
    """Import h5py, with a hint if it is missing."""
    try:
        import h5py
    except ImportError as error:
        raise ImportError(
            'saving and loading a hierarchy needs h5py: uv add "patchwork-amr[hdf5]"'
        ) from error
    return h5py


def _dataset_name(field: str) -> str:
    """The name of a field's datasets: ``/`` and a name of dots mean groups in HDF5."""
    name = field.replace("%", "%25").replace("/", "%2F")
    return name.replace(".", "%2E") if set(name) == {"."} else name


def _tuples(value: Any) -> Any:
    """JSON lists as the tuples they were."""
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def _raise_together(comm: Any, error: Exception | None, action: str) -> None:
    """Raise on every rank if one of them has an ``error``, so that none waits for it."""
    if comm.Get_size() > 1:
        texts = comm.allgather(
            None if error is None else f"{type(error).__name__}: {error}"
        )
        failed = [(rank, text) for rank, text in enumerate(texts) if text is not None]
        if error is None and failed:
            raise RuntimeError(
                f"{action} failed on rank {failed[0][0]}: {failed[0][1]}"
            )
    if error is not None:
        raise error


def _map_entry(mapping: Any) -> dict[str, Any] | None:
    """What the file keeps of a coordinate map: its name and parameters, if it is ours."""
    if mapping is None:
        return None
    for name, cls in MAPS.items():
        if type(mapping) is cls:
            parameters = inspect.signature(cls).parameters
            return {
                "name": name,
                "parameters": {key: getattr(mapping, key) for key in parameters},
            }
    return {"name": None, "class": type(mapping).__qualname__}


def _dtype(spec: dict[str, Any]) -> np.dtype:
    """The type a field's arrays have (which the precision of cunumpy may narrow)."""
    return np.dtype(str(xp.zeros((0,), dtype=spec["dtype"]).dtype))


def _header(hierarchy: AMRHierarchy, groups: list[tuple[int, ...]]) -> str:
    """The JSON text of everything but the arrays."""
    placement = hierarchy.placement
    fields = [
        {**spec, "name": name, "dtype": _dtype(spec).str}
        for name, spec in hierarchy._field_specs.items()
    ]
    return json.dumps(
        {
            "base_shape": hierarchy.base_shape,
            "bounds": hierarchy.bounds,
            "refinement_ratio": hierarchy.refinement_ratio,
            "periodic": hierarchy.periodic,
            "geometry": hierarchy.geometry,
            "map": _map_entry(hierarchy.map),
            # a function cannot be kept
            "placement": None if callable(placement) else placement,
            "max_cells_per_rank": hierarchy.max_cells_per_rank,
            "size": hierarchy.comm.Get_size(),
            "rank_groups": groups,
            "fields": fields,
        },
        default=int,  # NumPy integers of a halo or a split
    )


def _write_mesh(handle: Any, hierarchy: AMRHierarchy, attrs: dict[str, Any]) -> None:
    """Write everything but the fields."""
    handle.attrs["format"] = FORMAT
    handle.attrs["format_version"] = FORMAT_VERSION
    patches = hierarchy._patches
    groups = {ranks: i for i, ranks in enumerate({p.ranks: None for p in patches})}
    # as bytes: an MPI-enabled h5py does not write strings of variable length
    header = np.frombuffer(_header(hierarchy, list(groups)).encode(), dtype=np.uint8)
    handle["hierarchy"] = header
    handle["levels"] = np.array([p.level for p in patches], dtype=np.int64)
    handle["boxes"] = np.array([p.box for p in patches], dtype=np.int64)
    handle["rank_groups"] = np.array([groups[p.ranks] for p in patches], dtype=np.int64)
    for axis, nodes in enumerate(hierarchy.axis_nodes):
        if nodes is not None:
            handle[f"axis_nodes/{axis}"] = nodes
    group = handle.create_group("attributes")
    for key, value in attrs.items():
        try:
            group.attrs[key] = value
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"attrs[{key!r}] = {value!r} is not a number, a string or an array "
                "of them, which is what the file can keep"
            ) from error


def _dataset_path(number: int, name: str) -> str:
    """Where the file keeps field ``name`` of the patch with this ``number``."""
    return f"patches/{number:06d}/{_dataset_name(name)}"


def _save_parallel(h5py: Any, path: str, hierarchy: AMRHierarchy) -> None:
    """Every rank writes its own blocks into the file (an MPI-enabled h5py)."""
    comm = hierarchy.comm
    attrs = comm.bcast(hierarchy.attrs, root=0)
    with h5py.File(path, "w", driver="mpio", comm=comm) as handle:
        _write_mesh(handle, hierarchy, attrs)
        for number, patch in enumerate(hierarchy._patches):
            for name, spec in hierarchy._field_specs.items():
                nodal = staggering(spec["centering"], hierarchy.ndim)
                shape = tuple(n + on for n, on in zip(patch.shape, nodal, strict=True))
                # creating a dataset is collective, writing a block is not
                dataset = handle.create_dataset(
                    _dataset_path(number, name), shape=shape, dtype=_dtype(spec)
                )
                if not patch.is_local:
                    continue
                array = patch.field(name)
                split = array.layout.distributed
                if split or comm.Get_rank() == patch.ranks[0]:
                    block = xp.to_numpy(array.local)
                    if block.size:
                        dataset[array.layout.global_slices()] = block


def _save_gathered(h5py: Any, path: str, hierarchy: AMRHierarchy) -> None:
    """Rank 0 writes the file and receives one field of one patch at a time."""
    root = hierarchy.comm.Get_rank() == 0
    handle, error = None, None
    try:
        if root:
            try:
                handle = h5py.File(path, "w")
                _write_mesh(handle, hierarchy, hierarchy.attrs)
            except Exception as problem:  # raised on every rank, together
                error = problem
        _raise_together(hierarchy.comm, error, "saving the hierarchy")
        for number, patch in enumerate(hierarchy._patches):
            for name in hierarchy.field_names:
                data = hierarchy.gather(patch, name, root=0)
                if handle is not None and error is None:
                    try:
                        handle[_dataset_path(number, name)] = data
                    except Exception as problem:  # the gathers go on: no rank waits
                        error = problem
    finally:
        if handle is not None:
            try:
                handle.close()
            except Exception as problem:  # a full disk shows when the file is flushed
                error = error or problem
    _raise_together(hierarchy.comm, error, "saving the hierarchy")


@sp.profile("patchwork.mesh.save", tags=PROFILE_TAGS)
def save(hierarchy: AMRHierarchy, path: str | os.PathLike[str]) -> None:
    """Write ``hierarchy`` to an HDF5 file: see `AMRHierarchy.save`."""
    h5py = _h5py()
    comm = hierarchy.comm
    root = comm.Get_rank() == 0
    path = os.fspath(path)
    # an older file of this name stays until the new one is complete
    partial = f"{path}.partial"
    parallel = comm.Get_size() > 1 and bool(h5py.get_config().mpi)
    error = None
    try:
        (_save_parallel if parallel else _save_gathered)(h5py, partial, hierarchy)
        if parallel:
            comm.Barrier()
        if root:
            os.replace(partial, path)
    except Exception as problem:
        error = problem
        if root and os.path.exists(partial):
            os.remove(partial)
    _raise_together(comm, error, "saving the hierarchy")


def _read_header(handle: Any, path: str) -> dict[str, Any]:
    """The JSON part of the file, once its format is checked."""
    if handle.attrs.get("format") != FORMAT:
        raise ValueError(f"{path} is not a file written by AMRHierarchy.save")
    version = int(handle.attrs.get("format_version", 0))
    if version != FORMAT_VERSION:
        raise ValueError(
            f"{path} has version {version} of the file format, and this patchwork "
            f"reads version {FORMAT_VERSION}"
        )
    return json.loads(handle["hierarchy"][()].tobytes().decode())


def _parameters(entry: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a map's constructor."""
    return {key: _tuples(value) for key, value in entry["parameters"].items()}


def _loaded_map(entry: dict[str, Any] | None, given: Any) -> Any:
    """The coordinate map of the file, or the one ``given`` for a map it cannot keep."""
    if entry is None or entry["name"] is not None:
        if given is not None:
            raise ValueError(
                "the file holds its own coordinate map (or none): map is only for a "
                "hierarchy saved with a CoordinateMap of your own"
            )
        if entry is None:
            return None
        return MAPS[entry["name"]](**_parameters(entry))
    if given is None:
        raise ValueError(
            f"the hierarchy was saved with the coordinate map {entry['class']}, which "
            "the file cannot hold: pass it as map"
        )
    if type(given).__qualname__ != entry["class"]:
        raise ValueError(
            f"the hierarchy was saved with the coordinate map {entry['class']}, not "
            f"{type(given).__qualname__}"
        )
    return given


def _plain(value: Any) -> Any:
    """An HDF5 attribute, as a Python value where it is a scalar."""
    return value.item() if isinstance(value, np.generic) else value


def _read_field(handle: Any, number: int, patch: Patch, name: str) -> None:
    """Read this rank's block of a field of one patch."""
    where = f"field {name!r} on the level-{patch.level} patch {patch.box}"
    dataset = handle.get(_dataset_path(number, name))
    if dataset is None:
        raise KeyError(f"{handle.filename} has no values of {where}")
    array = patch.field(name)
    if dataset.shape != tuple(array.shape):
        raise ValueError(
            f"{handle.filename} has {dataset.shape} values of {where}, not "
            f"{tuple(array.shape)}"
        )
    if array.local.size:
        array.local[...] = xp.asarray(dataset[array.layout.global_slices()])


@sp.profile("patchwork.mesh.load", tags=PROFILE_TAGS)
def load(
    cls: type[AMRHierarchy],
    path: str | os.PathLike[str],
    *,
    comm: Any = None,
    placement: str | Callable[[int, IndexBox], Any] | None = None,
    map: Any = None,
    fields: Sequence[str] | None = None,
    fill_halos: bool = False,
) -> AMRHierarchy:
    """Read a hierarchy from an HDF5 file: see `AMRHierarchy.load`."""
    import mpiarray as mpa

    h5py = _h5py()
    path = os.fspath(path)
    comm = mpa.default_comm() if comm is None else comm
    size = comm.Get_size()
    with h5py.File(path, "r", locking=False) as handle:
        header = _read_header(handle, path)
        specs = {
            spec.pop("name"): {**spec, "halo": _tuples(spec["halo"])}
            for spec in header["fields"]
        }
        for spec in specs.values():
            spec["split"] = _tuples(spec["split"])
        names = list(specs) if fields is None else list(fields)
        for name in names:
            if name not in specs:
                raise KeyError(f"{path} has no field {name!r}, it has {list(specs)}")
        # the ranks of the file are those of the patches on as many ranks again
        keep = placement is None and size == header["size"]
        if placement is None:
            placement = header["placement"]
        if placement is None:
            if size > 1:
                raise ValueError(
                    "the hierarchy was saved with a function as placement, which the "
                    "file cannot hold: pass placement"
                )
            placement = "all"
        levels = handle["levels"][()].tolist()
        boxes = [_tuples(box) for box in handle["boxes"][()].tolist()]
        groups = [tuple(ranks) for ranks in header["rank_groups"]]
        ranks = [groups[i] for i in handle["rank_groups"][()].tolist()]
        base = [i for i, level in enumerate(levels) if level == 0]
        graded = [
            handle[f"axis_nodes/{axis}"][()] if f"axis_nodes/{axis}" in handle else None
            for axis in range(len(header["base_shape"]))
        ]
        hierarchy = cls(
            tuple(header["base_shape"]),
            header["bounds"],
            refinement_ratio=header["refinement_ratio"],
            periodic=header["periodic"],
            base_boxes=[boxes[i] for i in base],
            base_ranks=[ranks[i] for i in base] if keep else None,
            placement=placement,
            max_cells_per_rank=header["max_cells_per_rank"],
            comm=comm,
            geometry=header["geometry"],
            axis_nodes=graded,
            map=_loaded_map(header["map"], map),
        )
        refined: dict[int, list[IndexBox]] = {}
        for level, box, held in zip(levels, boxes, ranks, strict=True):
            if level == 0:
                continue
            refined.setdefault(level, []).append(box)
            if keep:
                hierarchy.add_patch(level, box, ranks=held)
        if not keep:
            hierarchy._add_patches(refined)
        for name in names:
            hierarchy.allocate_field(name, **specs[name])
        stored = handle["attributes"].attrs
        hierarchy.attrs = {key: _plain(value) for key, value in stored.items()}
        numbers = {key: i for i, key in enumerate(zip(levels, boxes, strict=True))}
        error = None
        try:
            for patch in hierarchy.local_patches:
                for name in names:
                    _read_field(handle, numbers[patch.level, patch.box], patch, name)
        except Exception as problem:  # raised on every rank, together
            error = problem
    _raise_together(comm, error, "loading the hierarchy")
    if fill_halos:
        for name in names:
            hierarchy.exchange_halos(name)
    return hierarchy


#: The names of the axes, by geometry; those of a mapped hierarchy are logical.
_AXES = {"cartesian": ("x", "y", "z"), "cylindrical": ("r", "z")}
_LOGICAL_AXES = {"xi": r"$\xi$", "eta": r"$\eta$", "zeta": r"$\zeta$"}


def _coordinates(
    hierarchy: AMRHierarchy,
    level: int,
    box: IndexBox,
    centering: str,
    length_units: str | None,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """The dimensions of a field on the cells ``box`` of ``level``, and its coordinates."""
    unit = {} if length_units is None else {"units": length_units}
    axes = (tuple(_LOGICAL_AXES) if hierarchy.mapped else _AXES[hierarchy.geometry])[
        : hierarchy.ndim
    ]
    dims, coords, points = [], {}, []
    for axis, (label, (lo, hi), on_nodes) in enumerate(
        zip(axes, box, staggering(centering, hierarchy.ndim), strict=True)
    ):
        nodes = np.array(hierarchy.node_positions(level, axis)[lo : hi + 1])
        dim = f"{label}_node" if on_nodes else label
        values = nodes if on_nodes else 0.5 * (nodes[:-1] + nodes[1:])
        attrs = (
            {"long_name": _LOGICAL_AXES[label]}
            if hierarchy.mapped
            else {"long_name": label, **unit}
        )
        dims.append(dim)
        points.append(values)
        coords[dim] = (dim, values, attrs)
    if hierarchy.mapped:  # the physical position of every point
        suffix = "" if centering == "cell" else "_" + centering.replace("-", "_")
        physical = hierarchy.physical_points(np.meshgrid(*points, indexing="ij"))
        for label, values in zip("xyz", physical, strict=False):
            attrs = {"long_name": label, **unit}
            coords[label + suffix] = (tuple(dims), np.asarray(values), attrs)
    return tuple(dims), coords


def _joined(
    blocks: Sequence[np.ndarray], patches: Sequence[Patch], box: IndexBox
) -> np.ndarray:
    """The values of several patches in one array over ``box``, NaN where no patch is."""
    # one more point than cells along a node axis
    extra = tuple(n - m for n, m in zip(blocks[0].shape, patches[0].shape, strict=True))
    shape = tuple(hi - lo + e for (lo, hi), e in zip(box, extra, strict=True))
    places = [
        tuple(
            slice(b0 - lo, b1 - lo + e)
            for (b0, b1), (lo, _), e in zip(patch.box, box, extra, strict=True)
        )
        for patch in patches
    ]
    covered = np.zeros(shape, dtype=bool)
    for place in places:
        covered[place] = True
    dtype = blocks[0].dtype
    if not covered.all() and dtype.kind not in "fc":
        dtype = np.dtype(float)  # integers have no NaN
    joined = np.zeros(shape, dtype=dtype)
    # patches that touch share nodes: the value is that of the first of them
    for place, block in reversed(list(zip(places, blocks, strict=True))):
        joined[place] = block
    if not covered.all():
        joined[~covered] = np.nan
    return joined


def to_xarray(
    hierarchy: AMRHierarchy,
    *,
    level: int | None = None,
    patch: Patch | None = None,
    fields: Sequence[str] | None = None,
    length_units: str | None = None,
    root: int | None = None,
) -> xr.Dataset | None:
    """The fields of one level or patch, labelled: see `AMRHierarchy.to_xarray`."""
    try:
        import xarray as xr
    except ImportError as error:
        raise ImportError(
            'to_xarray needs xarray: uv add "patchwork-amr[xarray]"'
        ) from error
    if (level is None) == (patch is None):
        raise ValueError("give either a level or a patch")
    if patch is not None:
        patches: tuple[Patch, ...] = (patch,)
        level = patch.level
    else:
        assert level is not None
        patches = hierarchy.patches_at_level(level)
        if not patches:
            raise ValueError(f"the hierarchy has no level {level}")
    box = tuple(
        (min(p.box[axis][0] for p in patches), max(p.box[axis][1] for p in patches))
        for axis in range(hierarchy.ndim)
    )
    wanted = root is None or hierarchy.comm.Get_rank() == root
    variables, coords = {}, {}
    for name in hierarchy.field_names if fields is None else fields:
        spec_centering = hierarchy.centering(name)
        blocks = [hierarchy.gather(p, name, root=root) for p in patches]
        if not wanted:
            continue
        dims, points = _coordinates(hierarchy, level, box, spec_centering, length_units)
        coords.update(points)
        spec = hierarchy._field_specs[name]
        attrs = {"long_name": spec["long_name"] or name, "centering": spec_centering}
        if spec["units"] is not None:
            attrs["units"] = spec["units"]
        values = _joined(blocks, patches, box) if len(patches) > 1 else blocks[0]
        variables[name] = (dims, np.array(values), attrs)
    if not wanted:
        return None
    return xr.Dataset(
        variables,
        coords,
        {
            **hierarchy.attrs,
            "level": level,
            "box": np.array(box).ravel(),
            "geometry": "mapped" if hierarchy.mapped else hierarchy.geometry,
        },
    )
