"""Hierarchies in HDF5 files (output and restart), and their fields as xarray datasets.

`save` writes the patches of a hierarchy, its geometry and its fields into one file, and
`load` builds the hierarchy again, on any number of ranks; `to_xarray` labels the fields of
one patch or of one level. They are the methods `AMRHierarchy.save`, `AMRHierarchy.load` and
`AMRHierarchy.to_xarray`. (`mpiarray.save_hdf5` keeps arrays of one communicator and one
layout each; the patches of a hierarchy are on communicators of their own.)

The file::

    /                       attributes "format" and "format_version"
    /hierarchy              JSON: shape, bounds, geometry, map, placement, fields
    /levels, /boxes         level and box (cells of the level) of every patch
    /rank_groups            index of each patch's group of ranks in the JSON's "rank_groups"
    /axis_nodes/<axis>      base nodes of a graded axis
    /map/<parameter>        arrays among the parameters of the coordinate map
    /fields/<field>         the values of a field on all patches, without halos, one patch
                            after another (each in C order)
    /offsets/<field>        where the values of every patch start in it
    /attributes             attributes: those of the hierarchy (`AMRHierarchy.attrs`)

The patches of one rank follow each other in ``/fields/<field>``, so a rank writes and reads
long runs of values and not one dataset per patch, of which HDF5 handles some 20,000 in a
second.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import sys
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, TypeAlias

import cunumpy as xp
import numpy as np
import scope_profiler as sp

from patchwork._profiling import PROFILE_TAGS
from patchwork.maps.mapping import MAPS, CoordinateMap
from patchwork.mesh.hierarchy import (
    _GATHER_TAG,
    AMRHierarchy,
    IndexBox,
    Patch,
    staggering,
)
from patchwork.mesh.ratios import stored_ratio

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    import xarray as xr

    from patchwork.mesh.schedules import FieldLike

    #: Fields of a hierarchy, by the names they have in a file.
    Sources: TypeAlias = Mapping[str, FieldLike]

FORMAT = "patchwork hierarchy"
#: The version of the layout of the file; a file of another version is refused.
FORMAT_VERSION = 2


#: How much of a field is copied, sent, written or read at once, in bytes.
_RUN_BYTES = 4 * 2**20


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


#: The largest array as an attribute, in bytes: HDF5 keeps it in a header of 64 kB (a string
#: is kept elsewhere, at any length).
_ATTRIBUTE_BYTES = 60_000


def _checked_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    """The attributes as HDF5 takes them, or an error that names the one it does not."""
    checked = {}
    for key, value in attrs.items():
        try:
            array = np.asarray(value)
        except ValueError:  # a ragged list
            array = np.asarray(None)
        if not isinstance(key, str) or not key or array.dtype.kind not in "biufcU":
            raise TypeError(
                f"attrs[{key!r}] = {value!r} is not a number, a string or an array "
                "of them, which is what the file can keep"
            )
        if array.dtype.kind != "U" and array.nbytes > _ATTRIBUTE_BYTES:
            raise ValueError(
                f"attrs[{key!r}] has {array.nbytes} bytes, and an attribute of an HDF5 "
                f"file at most {_ATTRIBUTE_BYTES}: allocate a field or write a file of "
                "your own for it"
            )
        checked[key] = array.tolist() if array.dtype.kind == "U" else array[()]
    return checked


def _names(fields: str | Sequence[str]) -> list[str]:
    """Field names given as a sequence, or one as a string."""
    return [fields] if isinstance(fields, str) else list(fields)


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


def _parameter_entry(value: Any, key: str, arrays: dict[str, np.ndarray]) -> Any:
    """A map's parameter as JSON; arrays go into ``arrays`` under ``key``."""
    if isinstance(value, np.ndarray) and value.ndim:
        if value.dtype.kind not in "biufc":
            raise TypeError(f"the array {key!r} of the map has the type {value.dtype}")
        arrays[key] = value
        return {"array": key}
    if isinstance(value, np.ndarray | np.generic):
        return value.item()
    if isinstance(value, CoordinateMap):
        entry = _map_entry(value, arrays, f"{key}/")
        if entry is not None and entry["name"] is None:
            raise TypeError(
                f"the map {entry['class']} inside another one is not registered: "
                "register it with patchwork.maps.register_map"
            )
        return {"map": entry}
    if isinstance(value, tuple | list):
        return [
            _parameter_entry(item, f"{key}/{number}", arrays)
            for number, item in enumerate(value)
        ]
    return value


def _map_entry(
    mapping: Any, arrays: dict[str, np.ndarray], prefix: str = ""
) -> dict[str, Any] | None:
    """What the file keeps of a coordinate map: its name and parameters if registered.

    Arrays among the parameters are added to ``arrays``, by the names of their datasets.
    """
    if mapping is None:
        return None
    entry: dict[str, Any] = {"name": None, "class": type(mapping).__qualname__}
    for name, cls in MAPS.items():
        if type(mapping) is cls:
            entry["name"] = name
            entry["parameters"] = {
                key: _parameter_entry(value, prefix + key, arrays)
                for key, value in mapping.parameters().items()
            }
            break
    return entry


def _specs(hierarchy: AMRHierarchy, sources: Sources) -> dict[str, dict[str, Any]]:
    """The options of the fields to write, by their names in the file."""
    return {name: hierarchy._spec(source) for name, source in sources.items()}


def _dtype(spec: dict[str, Any]) -> np.dtype:
    """The type a field's arrays have (which the precision of cunumpy may narrow)."""
    return np.dtype(str(xp.zeros((0,), dtype=spec["dtype"]).dtype))


def _header(
    hierarchy: AMRHierarchy,
    groups: list[tuple[int, ...]],
    sources: Sources,
    map_entry: dict[str, Any] | None,
) -> str:
    """The JSON text of everything but the arrays."""
    placement = hierarchy.placement
    fields = [
        {**spec, "name": name, "dtype": _dtype(spec).str}
        for name, spec in _specs(hierarchy, sources).items()
    ]
    return json.dumps(
        {
            "base_shape": hierarchy.base_shape,
            "bounds": hierarchy.bounds,
            "refinement_ratio": hierarchy.refinement_ratio,
            "periodic": hierarchy.periodic,
            "geometry": hierarchy.geometry,
            "map": map_entry,
            # a function cannot be kept
            "placement": None if callable(placement) else placement,
            "max_cells_per_rank": hierarchy.max_cells_per_rank,
            "size": hierarchy.comm.Get_size(),
            "rank_groups": groups,
            "fields": fields,
        },
        default=int,  # NumPy integers of a halo or a split
    )


def _size(patch: Patch, spec: dict[str, Any]) -> int:
    """The number of values of a field on a patch."""
    nodal = staggering(spec["centering"], len(patch.shape))
    points = math.prod(n + on for n, on in zip(patch.shape, nodal, strict=True))
    return points * (spec["num_components"] or 1)


class _Description(NamedTuple):
    """The patches of a hierarchy as arrays, in the order of their numbers.

    Every rank has the same.
    """

    levels: np.ndarray
    boxes: np.ndarray  # (patch, axis, begin and end)
    #: the first rank of every patch
    owners: np.ndarray
    #: the groups of ranks, and that of every patch
    groups: list[tuple[int, ...]]
    rank_groups: np.ndarray


def _describe(patches: Sequence[Patch], ndim: int) -> _Description:
    """The description of the ``patches``."""
    count = len(patches)
    ends = itertools.chain.from_iterable(
        itertools.chain.from_iterable(patch.box for patch in patches)
    )
    groups: dict[tuple[int, ...], int] = {}
    numbers = [groups.setdefault(patch.ranks, len(groups)) for patch in patches]
    rank_groups = np.array(numbers, dtype=np.int64)
    return _Description(
        levels=np.fromiter((p.level for p in patches), np.int64, count),
        boxes=np.fromiter(ends, np.int64, 2 * ndim * count).reshape(count, ndim, 2),
        owners=np.array([ranks[0] for ranks in groups], dtype=np.int64)[rank_groups],
        groups=list(groups),
        rank_groups=rank_groups,
    )


def _starts(described: _Description, spec: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Where the values of every patch start in a field's dataset, and its length.

    The patches are in the order of the first rank that holds them, then of their numbers.
    """
    boxes = described.boxes
    nodal = np.array(staggering(spec["centering"], boxes.shape[1]), dtype=np.int64)
    points = np.prod(boxes[:, :, 1] - boxes[:, :, 0] + nodal, axis=1)
    sizes = points * (spec["num_components"] or 1)
    order = np.argsort(described.owners, kind="stable")
    starts = np.empty_like(sizes)
    starts[order] = np.cumsum(sizes[order]) - sizes[order]
    return starts, int(sizes.sum())


def _write_description(
    handle: Any,
    hierarchy: AMRHierarchy,
    described: _Description,
    attrs: dict[str, Any],
    sources: Sources,
) -> None:
    """Write everything but the fields."""
    handle.attrs["format"] = FORMAT
    handle.attrs["format_version"] = FORMAT_VERSION
    arrays: dict[str, np.ndarray] = {}
    map_entry = _map_entry(hierarchy.map, arrays)
    header = _header(hierarchy, described.groups, sources, map_entry).encode()
    handle["hierarchy"] = np.frombuffer(header, dtype=np.uint8)
    for name, values in arrays.items():
        handle[f"map/{name}"] = values
    handle["levels"] = described.levels
    handle["boxes"] = described.boxes
    handle["rank_groups"] = described.rank_groups
    for axis, nodes in enumerate(hierarchy.axis_nodes):
        if nodes is not None:
            handle[f"axis_nodes/{axis}"] = nodes
    for name, spec in _specs(hierarchy, sources).items():
        starts, _ = _starts(described, spec)
        handle[f"offsets/{_dataset_name(name)}"] = starts
    group = handle.create_group("attributes")
    for key, value in attrs.items():
        group.attrs[key] = value


def _in_columns(hierarchy: AMRHierarchy, spec: dict[str, Any]) -> list[int]:
    """The patches where the block of a rank is not one piece of the file.

    Those that several ranks split along another axis than the first.
    """
    if spec["split"] in (None, 0, (0,), [0]):
        return []
    return [i for i, p in enumerate(hierarchy._patches) if len(p.ranks) > 1]


def _own_blocks(
    hierarchy: AMRHierarchy, source: FieldLike, starts: np.ndarray
) -> Iterator[tuple[int, np.ndarray]]:
    """The blocks of a field that this rank writes, and where each starts in the file."""
    rank = hierarchy.comm.Get_rank()
    patches = hierarchy._patches
    others = set(_in_columns(hierarchy, hierarchy._spec(source)))
    mine = [i for i, p in enumerate(patches) if p.is_local and i not in others]
    mine = np.array(mine, dtype=np.int64)
    mine = mine[np.argsort(starts[mine])]
    for number, start in zip(mine.tolist(), starts[mine].tolist(), strict=True):
        array = hierarchy._array(patches[number], source)
        if array.layout.distributed:
            start += array.layout.index_bounds[0][0] * math.prod(array.shape[1:])
        elif rank != patches[number].ranks[0]:
            continue  # a copy
        yield start, xp.to_numpy(array.local)


def _runs(
    blocks: Iterable[tuple[int, np.ndarray]], dtype: np.dtype
) -> Iterator[tuple[int, np.ndarray]]:
    """The ``blocks`` in runs of values that follow each other in the file.

    A run has about `_RUN_BYTES` at most. It is valid until the next one is taken.
    """
    limit = max(1, _RUN_BYTES // dtype.itemsize)
    buffer = np.empty(0, dtype)
    begin = size = 0
    for start, block in blocks:
        row = math.prod(block.shape[1:])
        step = max(1, limit // max(1, row))
        for first in range(0, len(block), step):
            part = block[first : first + step]
            if size and (start != begin + size or size + part.size > len(buffer)):
                yield begin, buffer[:size]
                size = 0
            if not size:
                begin = start
                if part.size > len(buffer) or not len(buffer):
                    buffer = np.empty(max(limit, part.size), dtype)
            buffer[size : size + part.size].reshape(part.shape)[...] = part
            size += part.size
            start += part.size
    if size:
        yield begin, buffer[:size]


def _abort(comm: Any, error: Exception, path: str) -> NoReturn:
    """End the job on all ranks, with the ``error`` of this one.

    HDF5's collective calls, its close too, and a gather do not return on the other ranks
    once one of them has failed, so there is no way to raise the error there.
    """
    print(
        f"[rank {comm.Get_rank()}] saving the hierarchy to {path} failed, and the other "
        f"ranks cannot go on: {type(error).__name__}: {error}",
        file=sys.stderr,
        flush=True,
    )
    with contextlib.suppress(OSError):
        os.remove(path)
    comm.Abort(1)
    raise error  # not reached: Abort does not return


def _save_parallel(
    h5py: Any,
    path: str,
    hierarchy: AMRHierarchy,
    described: _Description,
    attrs: dict[str, Any],
    sources: Sources,
) -> None:
    """Every rank writes its own blocks into the file (an MPI-enabled h5py).

    Rank 0 writes the description before that, so a value that HDF5 refuses, a missing
    folder or a full disk raises on every rank there. An error on one rank while all have
    the file open ends the job: see `_abort`.
    """
    comm = hierarchy.comm
    error = None
    try:
        if comm.Get_rank() == 0:
            # in memory first: HDF5 2.0 can crash after a write to the disk has failed
            with h5py.File(path, "w", driver="core", backing_store=False) as handle:
                _write_description(handle, hierarchy, described, attrs, sources)
                handle.flush()
                image = handle.id.get_file_image()
            with open(path, "wb") as file:
                file.write(image)
    except Exception as problem:
        error = problem
    _raise_together(comm, error, "saving the hierarchy")
    try:
        with open(path, "r+b"):
            pass
    except OSError as problem:  # another rank's folder or rights, say
        error = problem
    _raise_together(comm, error, "saving the hierarchy")
    try:
        # no `with`: after an error it would close the file, and wait for the other ranks
        handle = h5py.File(path, "r+", driver="mpio", comm=comm)
        for name, spec in _specs(hierarchy, sources).items():
            starts, length = _starts(described, spec)
            # creating a dataset is collective, writing a run is not
            dataset = handle.create_dataset(
                f"fields/{_dataset_name(name)}", shape=(length,), dtype=_dtype(spec)
            )
            blocks = _own_blocks(hierarchy, sources[name], starts)
            for start, run in _runs(blocks, _dtype(spec)):
                dataset[start : start + len(run)] = run
            for number in _in_columns(hierarchy, spec):
                patch = hierarchy._patches[number]
                if patch.is_local:
                    # collective over its ranks
                    whole = hierarchy._array(patch, sources[name]).to_numpy()
                    if comm.Get_rank() == patch.ranks[0]:
                        start = starts[number]
                        dataset[start : start + whole.size] = whole.ravel()
        handle.close()
    except Exception as problem:
        _abort(comm, problem, path)


def _received_runs(
    hierarchy: AMRHierarchy, source: FieldLike, starts: np.ndarray
) -> Iterator[tuple[int, np.ndarray]]:
    """On rank 0 the runs of a field of every rank; the other ranks send theirs.

    Rank 0 has to take all of them.
    """
    comm = hierarchy.comm
    spec = hierarchy._spec(source)
    dtype = _dtype(spec)
    root = comm.Get_rank() == 0
    for start, run in _runs(_own_blocks(hierarchy, source, starts), dtype):
        if root:
            yield start, run
        else:
            comm.Send(np.array([start, len(run)]), dest=0, tag=_GATHER_TAG)
            comm.Send(run.view(np.uint8), dest=0, tag=_GATHER_TAG)
    if root:
        head, buffer = np.empty(2, dtype=np.int64), np.empty(0, dtype)
        for sender in range(1, comm.Get_size()):
            while True:
                comm.Recv(head, source=sender, tag=_GATHER_TAG)
                start, length = head.tolist()
                if not length:
                    break
                if length > len(buffer):
                    buffer = np.empty(length, dtype)
                run = buffer[:length]
                comm.Recv(run.view(np.uint8), source=sender, tag=_GATHER_TAG)
                yield start, run
    else:
        comm.Send(np.zeros(2, dtype=np.int64), dest=0, tag=_GATHER_TAG)
    for number in _in_columns(hierarchy, spec):
        whole = hierarchy.gather(hierarchy._patches[number], source, root=0)
        if root:
            yield int(starts[number]), whole.ravel()


def _save_gathered(
    h5py: Any,
    path: str,
    hierarchy: AMRHierarchy,
    described: _Description,
    attrs: dict[str, Any],
    sources: Sources,
) -> None:
    """Rank 0 writes the file and receives a few MB of the fields at a time.

    An error of the file raises on every rank, one inside a gather ends the job.
    """
    root = hierarchy.comm.Get_rank() == 0
    handle: Any = None
    error = None
    try:
        if root:
            try:
                handle = h5py.File(path, "w")
                _write_description(handle, hierarchy, described, attrs, sources)
            except Exception as problem:  # raised on every rank, together
                error = problem
        _raise_together(hierarchy.comm, error, "saving the hierarchy")
        for name, spec in _specs(hierarchy, sources).items():
            source = sources[name]
            dataset = None
            try:
                starts, length = _starts(described, spec)
                for start, run in _received_runs(hierarchy, source, starts):
                    if error is not None:
                        continue  # the ranks go on sending: none waits
                    try:
                        if dataset is None:
                            dataset = handle.create_dataset(
                                f"fields/{_dataset_name(name)}",
                                shape=(length,),
                                dtype=_dtype(spec),
                            )
                        dataset[start : start + len(run)] = run
                    except Exception as problem:
                        error = problem
            except Exception as problem:  # no memory, say: the others wait in it
                if hierarchy.comm.Get_size() > 1:
                    _abort(hierarchy.comm, problem, path)
                raise
    finally:
        if handle is not None:
            try:
                handle.close()
            except Exception as problem:  # a full disk shows when the file is flushed
                error = error or problem
    _raise_together(hierarchy.comm, error, "saving the hierarchy")


@sp.profile("patchwork.mesh.save", tags=PROFILE_TAGS)
def save(
    hierarchy: AMRHierarchy,
    path: str | os.PathLike[str],
    fields: Sources | None = None,
) -> None:
    """Write ``hierarchy`` to an HDF5 file: see `AMRHierarchy.save`.

    ``fields`` are the fields to write by the names they get in the file, each as its name
    on the hierarchy or its storage; by default all registered ones.
    """
    h5py = _h5py()
    sources = {n: n for n in hierarchy.field_names} if fields is None else dict(fields)
    comm = hierarchy.comm
    root = comm.Get_rank() == 0
    # a link stays a link: the file it names is replaced
    path = os.path.realpath(os.fsdecode(path))
    # an older file of this name stays until the new one is complete
    partial = f"{path}.partial"
    parallel = comm.Get_size() > 1 and bool(h5py.get_config().mpi)
    attrs, described, error = {}, None, None
    try:
        attrs = _checked_attrs(hierarchy.attrs)
        described = _describe(hierarchy._patches, hierarchy.ndim)
    except Exception as problem:
        error = problem
    _raise_together(comm, error, "saving the hierarchy")
    assert described is not None
    try:
        (_save_parallel if parallel else _save_gathered)(
            h5py, partial, hierarchy, described, attrs, sources
        )
        if parallel:
            comm.Barrier()
        if root:
            os.replace(partial, path)
    except Exception as problem:
        error = problem
        if root:
            # it may be gone, or not ours: the ranks wait for the first error, not this one
            with contextlib.suppress(OSError):
                os.remove(partial)
    _raise_together(comm, error, "saving the hierarchy")


def _open(h5py: Any, path: str) -> Any:
    """The file, open for reading."""
    try:
        return h5py.File(path, "r", locking=False)
    except (FileNotFoundError, PermissionError):
        raise
    except OSError as error:  # HDF5 does not name the file
        raise OSError(
            f"{path} is not an HDF5 file, or it is damaged: {error}"
        ) from error


def is_hierarchy(path: str | os.PathLike[str]) -> bool:
    """Whether the file is one that `save` wrote, of any version."""
    path = os.fsdecode(path)
    with open(path, "rb") as file:
        if file.read(8) != b"\x89HDF\r\n\x1a\n":
            return False
    try:
        h5py = _h5py()
    except ImportError:  # a NetCDF file is HDF5 too, and may have its own reader
        return False
    with _open(h5py, path) as handle:
        return handle.attrs.get("format") == FORMAT


def _read_header(handle: Any, path: str) -> dict[str, Any]:
    """The JSON part of the file, once its format is checked."""
    if handle.attrs.get("format") != FORMAT:
        raise ValueError(f"{path} is not a file written by AMRHierarchy.save")
    version = handle.attrs.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"{path} has version {version} of the file format, and this patchwork "
            f"reads version {FORMAT_VERSION}"
        )
    try:
        return json.loads(handle["hierarchy"][()].tobytes().decode())
    except (KeyError, ValueError) as error:
        raise ValueError(f"the header of {path} is damaged: {error}") from error


def _parameter(value: Any, handle: Any) -> Any:
    """A map's parameter of the file (see `_parameter_entry`)."""
    if isinstance(value, dict):
        if "array" in value:
            return handle[f"map/{value['array']}"][()]
        return _registered_map(value["map"], handle)
    if isinstance(value, list):
        return tuple(_parameter(item, handle) for item in value)
    return value


def _registered_map(entry: dict[str, Any], handle: Any) -> Any:
    """The map of an entry, built again from its parameters."""
    if entry["name"] not in MAPS:
        raise ValueError(
            f"the file holds the coordinate map {entry['name']!r} ({entry['class']}), "
            "which is not registered here: import the module that registers it"
        )
    return MAPS[entry["name"]].from_parameters(
        {key: _parameter(value, handle) for key, value in entry["parameters"].items()}
    )


def _loaded_map(entry: dict[str, Any] | None, given: Any, handle: Any) -> Any:
    """The coordinate map of the file, or the one ``given`` for a map it cannot keep."""
    if entry is None or entry["name"] is not None:
        if given is not None:
            raise ValueError(
                "the file holds its own coordinate map (or none): map is only for a "
                "hierarchy saved with a CoordinateMap that is not registered"
            )
        return None if entry is None else _registered_map(entry, handle)
    if given is None:
        raise ValueError(
            f"the hierarchy was saved with the coordinate map {entry['class']}, which "
            "was not registered (patchwork.maps.register_map), so the file does not hold "
            "it: pass it as map"
        )
    if type(given).__qualname__ != entry["class"]:
        raise ValueError(
            f"the hierarchy was saved with the coordinate map {entry['class']}, not "
            f"{type(given).__qualname__}"
        )
    return given


def _read_specs(
    header: dict[str, Any], path: str, fields: str | Sequence[str] | None
) -> dict[str, dict[str, Any]]:
    """The options of `AMRHierarchy.allocate_field` for the ``fields`` to read, by name."""
    specs = {spec.pop("name"): spec for spec in header["fields"]}
    for spec in specs.values():
        spec.update(halo=_tuples(spec["halo"]), split=_tuples(spec["split"]))
    names = list(specs) if fields is None else _names(fields)
    for name in names:
        if name not in specs:
            raise KeyError(f"{path} has no field {name!r}, it has {list(specs)}")
    return {name: specs[name] for name in names}


def _loaded_placement(header: dict[str, Any], given: Any, size: int) -> Any:
    """The rule that places the patches: the one ``given``, or that of the file."""
    if given is not None:
        return given
    if header["placement"] is None and size > 1:
        raise ValueError(
            "the hierarchy was saved with a function as placement, which the "
            "file cannot hold: pass placement"
        )
    return header["placement"] or "all"


def _read_axis_nodes(handle: Any, ndim: int) -> list[Any]:
    """The base nodes of the graded axes, ``None`` for the uniform ones."""
    paths = [f"axis_nodes/{axis}" for axis in range(ndim)]
    return [handle[path][()] if path in handle else None for path in paths]


def _read_patches(
    handle: Any, header: dict[str, Any]
) -> list[tuple[int, IndexBox, tuple[int, ...]]]:
    """Level, box and ranks of every patch, in the order of the file's numbers."""
    groups = [tuple(ranks) for ranks in header["rank_groups"]]
    return [
        (level, _tuples(box), groups[group])
        for level, box, group in zip(
            handle["levels"][()].tolist(),
            handle["boxes"][()].tolist(),
            handle["rank_groups"][()].tolist(),
            strict=True,
        )
    ]


def _plain(value: Any) -> Any:
    """An HDF5 attribute, as a Python value where it is a scalar."""
    return value.item() if isinstance(value, np.generic) else value


def _read_field(
    handle: Any, hierarchy: AMRHierarchy, name: str, numbers: dict[Any, int]
) -> None:
    """Read this rank's blocks of a field; ``numbers`` are those of the patches in the file."""
    dataset = handle.get(f"fields/{_dataset_name(name)}")
    starts = handle.get(f"offsets/{_dataset_name(name)}")
    if dataset is None or starts is None:
        raise KeyError(f"{handle.filename} has no values of field {name!r}")
    starts = starts[()]
    spec = hierarchy._field_specs[name]
    length = sum(_size(patch, spec) for patch in hierarchy._patches)
    if dataset.shape != (length,) or starts.shape != (len(numbers),):
        raise ValueError(
            f"{handle.filename} has {dataset.shape} values of field {name!r} and "
            f"{starts.shape} offsets, not ({length},) and ({len(numbers)},)"
        )
    # rows of the patches: where they start in the file, where they go, the part of a row
    # that this rank holds, and the shape of a whole row
    limit = max(1, _RUN_BYTES // dataset.dtype.itemsize)
    pieces = []
    for patch in hierarchy.local_patches:
        array = patch.field(name)
        (first, last), *_ = array.layout.index_bounds
        part = array.layout.global_slices()[1:]
        shape = array.shape[1:]
        row = math.prod(shape)
        start = int(starts[numbers[patch.level, patch.box]])
        if start < 0 or start + row * array.shape[0] > length:
            raise ValueError(
                f"{handle.filename} has a wrong offset of field {name!r} on the "
                f"level-{patch.level} patch {patch.box}"
            )
        step = max(1, limit // max(1, row))
        for begin in range(first, last, step):
            rows = min(step, last - begin)
            target = array.local[begin - first : begin - first + rows]
            pieces.append((start + begin * row, target, part, (rows, *shape)))
    pieces.sort(key=lambda piece: piece[0])
    buffer = np.empty(0, dataset.dtype)
    done = 0
    while done < len(pieces):
        begin = end = pieces[done][0]
        run = []
        while done < len(pieces):
            start, target, part, shape = pieces[done]
            size = math.prod(shape)
            if run and (start != end or end + size - begin > limit):
                break
            run.append((start - begin, size, target, part, shape))
            end += size
            done += 1
        if end - begin > len(buffer):
            buffer = np.empty(max(limit, end - begin), dataset.dtype)
        dataset.read_direct(buffer, np.s_[begin:end], np.s_[: end - begin])
        for start, size, target, part, shape in run:
            values = buffer[start : start + size].reshape(shape)
            target[...] = xp.asarray(values[(slice(None), *part)])


@sp.profile("patchwork.mesh.load", tags=PROFILE_TAGS)
def load(
    cls: type[AMRHierarchy],
    path: str | os.PathLike[str],
    *,
    comm: Any = None,
    placement: str | Callable[[int, IndexBox], Any] | None = None,
    map: Any = None,
    fields: str | Sequence[str] | None = None,
    fill_halos: bool = False,
) -> AMRHierarchy:
    """Read a hierarchy from an HDF5 file: see `AMRHierarchy.load`."""
    import mpiarray as mpa

    h5py = _h5py()
    path = os.fsdecode(path)
    comm = mpa.default_comm() if comm is None else comm
    size = comm.Get_size()
    handle, error = None, None
    header, options, specs, attrs, patches = {}, {}, {}, {}, []
    try:
        try:
            handle = _open(h5py, path)
            header = _read_header(handle, path)
            specs = _read_specs(header, path, fields)
            options = {
                "refinement_ratio": stored_ratio(header["refinement_ratio"]),
                "periodic": header["periodic"],
                "placement": _loaded_placement(header, placement, size),
                "max_cells_per_rank": header["max_cells_per_rank"],
                "geometry": header["geometry"],
                "axis_nodes": _read_axis_nodes(handle, len(header["base_shape"])),
                "map": _loaded_map(header["map"], map, handle),
            }
            patches = _read_patches(handle, header)
            stored = handle["attributes"].attrs
            attrs = {key: _plain(value) for key, value in stored.items()}
        except Exception as problem:  # raised on every rank, together
            error = problem
        _raise_together(comm, error, "loading the hierarchy")
        # the ranks of the file are those of the patches on as many ranks again
        keep = placement is None and size == header["size"]
        base = [patch for patch in patches if patch[0] == 0]
        hierarchy = cls(
            tuple(header["base_shape"]),
            header["bounds"],
            base_boxes=[box for _, box, _ in base],
            base_ranks=[ranks for _, _, ranks in base] if keep else None,
            comm=comm,
            **options,
        )
        refined: dict[int, list[IndexBox]] = {}
        for level, box, ranks in patches:
            if level > 0 and keep:
                hierarchy.add_patch(level, box, ranks=ranks)
            elif level > 0:
                refined.setdefault(level, []).append(box)
        hierarchy._add_patches(refined)
        for name, spec in specs.items():
            hierarchy.allocate_field(name, **spec)
        hierarchy.attrs = attrs
        numbers = {patch[:2]: number for number, patch in enumerate(patches)}
        try:
            for name in specs:
                _read_field(handle, hierarchy, name, numbers)
                hierarchy.storage(name).stale_halos = True
        except Exception as problem:
            error = problem
        _raise_together(comm, error, "loading the hierarchy")
    finally:
        if handle is not None:
            handle.close()
    if fill_halos:
        for name in specs:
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
        nodes = np.array(hierarchy._nodes_between(level, axis, lo, hi))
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
    # one more point than cells along a node axis; a component axis follows
    points, components = blocks[0].shape[: len(box)], blocks[0].shape[len(box) :]
    extra = tuple(n - m for n, m in zip(points, patches[0].shape, strict=True))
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
    joined = np.zeros(shape + components, dtype=dtype)
    # patches that touch share nodes: the value is that of the first of them
    for place, block in reversed(list(zip(places, blocks, strict=True))):
        joined[place] = block
    if not covered.all():
        joined[~covered] = np.nan
    return joined


def _composite(
    blocks: Sequence[np.ndarray],
    patches: Sequence[Patch],
    shape: tuple[int, ...],
    ratios: Sequence[tuple[int, ...]],
) -> np.ndarray:
    """The cells of patches of several levels, coarse to fine, on one grid of ``shape``.

    ``ratios`` are the cells of that grid along one cell of each patch, per axis. NaN
    where no patch is.
    """
    places = [
        tuple(
            slice(lo * r, hi * r) for (lo, hi), r in zip(patch.box, ratio, strict=True)
        )
        for patch, ratio in zip(patches, ratios, strict=True)
    ]
    covered = np.zeros(shape, dtype=bool)
    for place in places:
        covered[place] = True
    dtype = blocks[0].dtype
    if not covered.all() and dtype.kind not in "fc":
        dtype = np.dtype(float)  # integers have no NaN
    joined = np.zeros(shape + blocks[0].shape[len(shape) :], dtype=dtype)
    for place, block, ratio in zip(places, blocks, ratios, strict=True):
        for axis in range(len(shape)):
            block = np.repeat(block, ratio[axis], axis=axis)
        joined[place] = block
    if not covered.all():
        joined[~covered] = np.nan
    return joined


def to_xarray(
    hierarchy: AMRHierarchy,
    *,
    level: int | None = None,
    patch: Patch | None = None,
    fields: str | Sequence[str] | None = None,
    length_units: str | None = None,
    composite: bool = False,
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
    names = hierarchy.field_names if fields is None else _names(fields)
    if composite:
        if level is None:
            raise ValueError("a composite needs a level, not a patch")
        for name in names:
            if hierarchy.centering(name) != "cell":
                raise ValueError(
                    f"a composite is for cell-centred fields, and {name!r} has the "
                    f"centering {hierarchy.centering(name)!r}"
                )
    if patch is not None:
        patches: tuple[Patch, ...] = (patch,)
        level = patch.level
    elif composite:
        assert level is not None
        patches = tuple(
            sorted(
                (p for p in hierarchy.patches if p.level <= level),
                key=lambda p: p.level,
            )
        )
    else:
        assert level is not None
        patches = hierarchy.patches_at_level(level)
        if not patches:
            raise ValueError(f"the hierarchy has no level {level}")
    if composite:
        box = tuple((0, n) for n in hierarchy.level_shape(level))
    else:
        box = tuple(
            (min(p.box[axis][0] for p in patches), max(p.box[axis][1] for p in patches))
            for axis in range(hierarchy.ndim)
        )
    wanted = root is None or hierarchy.comm.Get_rank() == root
    variables, coords = {}, {}
    counts = {hierarchy.num_components(name) for name in names} - {None}
    for name in names:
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
        if composite:
            ratios = [hierarchy.level_scale(level, p.level) for p in patches]
            values = _composite(blocks, patches, hierarchy.level_shape(level), ratios)
        else:
            values = _joined(blocks, patches, box) if len(patches) > 1 else blocks[0]
        count = spec["num_components"]
        if count is not None:
            # by its length: fields with different numbers of components share a dataset
            dims = (*dims, "component" if len(counts) == 1 else f"component_{count}")
        variables[name] = (dims, np.array(values), attrs)
    if not wanted:
        return None
    # the corners of the cells, also without a nodal field: what draws or writes the grid needs them
    coords.update(_coordinates(hierarchy, level, box, "node", length_units)[1])
    taken = [name for name in variables if name in coords]
    if taken:
        raise ValueError(
            f"field {taken[0]!r} has the name of a coordinate of the dataset, one of "
            f"{list(coords)}: give it another name"
        )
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
