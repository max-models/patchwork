r"""The AMR time-stepping driver: levels, subcycling and time-interpolated halos.

This module holds no physics. A `TimeStepper` advances the fields of an
`AMRHierarchy` level by level with the callbacks a user supplies, and does what
every block-structured AMR code would otherwise repeat:

1. before a level takes a step, its halos are filled at the level's time:
   from the patches of the same level, and where a patch of the level below is
   there, from the level below interpolated in space (bilinear by default, as
   `AMRHierarchy.exchange_halos`) **and in time** between that level's values at
   the beginning and the end of its step;
2. level 0 advances from ``t`` by ``dt``; then level 1 takes ``ratio`` steps of
   ``dt / ratio`` (recursively), each with its own ``fill_patch``; then level 0
   is refluxed with its `~patchwork.mesh.reflux.FluxRegister` (with ``level``
   granularity, each level is refluxed after the finer levels below it have
   caught up with it);
3. a regrid hook may replace the hierarchy at the start of a level-0 step (when
   all levels are synchronized); the fields, the internal time snapshots and
   the flux register follow it.

The order is that of AMReX's ``Amr::timeStep`` and ``AmrLevel::advance``:
coarse advance, fine subcycles in time order, reflux, then the next coarse step.
The time interpolation is AMReX's ``FillPatchSingleLevel``: the values at
``t0`` (the level's old state) and ``t1`` (its new state) give, at any time
``t``,

$$
u(t) = u(t_0) + \\frac{t - t_0}{t_1 - t_0}\\bigl(u(t_1) - u(t_0)\\bigr),
$$

with the snapshots themselves at ``t == t0`` and ``t == t1``, and the old state
when ``t0 == t1``. Outside ``[t0, t1]`` the same formula extrapolates linearly
(AMReX does too); it is usually only the numerical round-off of a substep time
that lies there. The difference form keeps a constant field exact for finite
extrapolation factors and raises `ValueError` when the factor itself overflows
double precision.

Fields
------

A callback receives an `AmrLevel` (a view of one level of the stepper) and the
time step ``dt``. ``level.fields`` names the fields the stepper owns,
``level.patches`` the local patches of the level, ``level.time`` and
``level.dt`` the step's start time and length, and ``level.register`` the
`FluxRegister`. Two conveniences cover the usual cell-centered conservative
update:

```
def advance(level, dt):
    def fluxes(patch):
        u, h, layout = ...  # read patch.field("u") around the faces
        return fx, fy

    level.update("u", fluxes, dt)
```

`AmrLevel.update` calls `FluxRegister.update` (so the fluxes at coarse–fine
faces are recorded for refluxing), and the driver calls ``reflux`` on the
cell-centered fields it was asked to reflux after the finer levels catch up.
``AmrLevel.fill_patch`` fills the halos at the level's current time (or at
another time inside the coarse step's interval).

The driver needs two internal fields per user field on the hierarchy: its old
state at the start of the level's step and the coarse state interpolated
between the old and new times for the fine halos. They are named
``__time_old__<field>`` and ``__time_between__<field>`` and are visible in
`AMRHierarchy.field_names` while the stepper exists (they are removed while a
regrid rebuilds the hierarchy and re-attached afterwards).

Edges
-----

- ``dt <= 0``, non-finite ``dt`` or time, and a non-integer ``ratio < 1`` raise
  `ValueError`; ``run(0)`` and a `fill_patch` on a level with no patches are
  no-ops.
- A field listed in ``fields`` must already be allocated on the hierarchy (all
  levels); a listed field is advanced and filled on every level. Fields of the
  hierarchy not listed are left alone.
- ``reflux`` defaults to all listed fields and requires them to be
  cell-centered (the centering `FluxRegister.update` supports). Pass a list of
  field names or ``False`` for node/face fields or for a non-conservative
  update.
- Halos outside a non-periodic domain are left for the boundary conditions,
  as `exchange_halos` leaves them; periodic axes are filled.
- A regrid hook may return a tagging mapping only at level 0 (all levels
  synchronized); returning one at a finer level, or calling `TimeStepper.regrid`
  during a step, raises `RuntimeError` on every rank after agreeing on the
  error. An exception from a callback or hook is agreed over the hierarchy's
  communicator: every rank raises (the original exception on the rank that had
  it, `RuntimeError` naming the rank on the others) instead of leaving the
  others in a collective.
- In a cylindrical or mapped hierarchy the time fill goes through
  `exchange_halos` and restriction/reflux through `FluxRegister`, so volumes
  and face areas follow the hierarchy geometry as everywhere else. A field
  with several components is a set of fields passed together; ``level.update``
  takes the field names as a list and the flux callback returns one flux tuple
  per field.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
from maybempi import MPI

from patchwork.mesh.hierarchy import AMRHierarchy
from patchwork.mesh.reflux import FluxRegister

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import Patch
    from patchwork.mesh.reflux import Fluxes

#: Prefixes of the internal time-level fields of a `TimeStepper`.
_OLD_PREFIX = "__time_old__"
_BETWEEN_PREFIX = "__time_between__"

_INTERPOLATIONS = ("bilinear", "quadratic")


def _is_integer(value: Any) -> bool:
    """Whether ``value`` is an integer (not a bool)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _finite(value: Any, what: str) -> float:
    """``value`` as a finite float, or `ValueError`."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{what} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return result


def _positive(value: Any, what: str) -> float:
    """``value`` as a finite positive float, or `ValueError`."""
    result = _finite(value, what)
    if result <= 0.0:
        raise ValueError(f"{what} must be positive, got {value!r}")
    return result


def _level_number(level: Any) -> int:
    """``level`` as a non-negative int, or `ValueError`."""
    if not _is_integer(level) or int(level) < 0:
        raise ValueError(f"level must be a non-negative integer, got {level!r}")
    return int(level)


class AmrLevel:
    """One level of a `TimeStepper`, passed to the advance callback.

    It is a view on the stepper: ``hierarchy``, ``fields``, ``time`` and
    ``register`` are read through it, so a level object stays valid across a
    regrid. ``time`` and ``dt`` are those of the step being taken while the
    callback runs; outside a step ``time`` is the level's current time and
    ``dt`` its last step.

    Attributes:
        stepper: The `TimeStepper` this level belongs to.
        level: The level number, from 0 (coarsest) up.
    """

    def __init__(self, stepper: TimeStepper, level: int) -> None:
        """Make the view of ``level`` on ``stepper``."""
        self.stepper = stepper
        self.level = level

    @property
    def hierarchy(self) -> AMRHierarchy:
        """The hierarchy the stepper currently works on."""
        return self.stepper.hierarchy

    @property
    def fields(self) -> tuple[str, ...]:
        """Names of the fields the stepper owns."""
        return self.stepper.fields

    @property
    def time(self) -> float:
        """This level's current time (the step's start time in a callback)."""
        return self.stepper._times.get(self.level, self.stepper.time)

    @property
    def dt(self) -> float:
        """Length of the step this level is taking (its last step outside one)."""
        return self.stepper._dts.get(self.level, 0.0)

    @property
    def new_time(self) -> float:
        """Time this level reaches at the end of the step being taken."""
        return self.time + self.dt

    @property
    def step_count(self) -> int:
        """Number of steps this level has taken."""
        return self.stepper._counts.get(self.level, 0)

    @property
    def patches(self) -> tuple[Patch, ...]:
        """The local patches of this level."""
        return tuple(
            patch for patch in self.hierarchy.local_patches if patch.level == self.level
        )

    @property
    def register(self) -> FluxRegister:
        """The stepper's flux register."""
        return self.stepper.register

    def update(
        self,
        name: str | Sequence[str],
        fluxes: Fluxes,
        dt: float | None = None,
        *,
        scale: float | None = None,
    ) -> None:
        """Advance field(s) ``name`` by their face fluxes, as `FluxRegister.update`.

        ``name`` is one field or several (the flux callback then returns one
        tuple per field). The fields must be listed on the stepper and
        cell-centered. ``dt`` defaults to this level's current step; ``scale``
        is the weight for the flux-register records (``dt / 2`` for each stage
        of a two-stage method, as in `FluxRegister.update`).

        Records of fields the stepper was not asked to reflux are cleared at
        once: their fields are advanced by the same divergence update, but no
        coarse–fine correction is kept for them.
        """
        names = [name] if isinstance(name, str) else list(name)
        for field in names:
            if field not in self.stepper.fields:
                raise KeyError(
                    f"field {field!r} is not one of the stepper's fields "
                    f"{self.stepper.fields}"
                )
        step = self.dt if dt is None else dt
        if dt is None and step == 0.0:
            raise ValueError("level.update needs dt outside an advance callback")
        self.register.update(name, fluxes, step, level=self.level, scale=scale)
        for field in names:
            if field not in self.stepper._reflux_fields:
                self.register.reset(field)

    def fill_patch(
        self,
        name: str | Sequence[str] | None = None,
        *,
        time: float | None = None,
        interpolation: str | None = None,
    ) -> None:
        """Fill the halos of this level's field(s) at ``time``.

        Uses the stepper's `TimeStepper.fill_patch`; without ``time`` it is
        this level's current time (the start of the step inside a callback).
        """
        self.stepper.fill_patch(
            self.level, name, time=time, interpolation=interpolation
        )

    def __repr__(self) -> str:
        """A short description of the level and its time."""
        return f"AmrLevel(level={self.level}, time={self.time!r}, dt={self.dt!r})"


class TimeStepper:
    """Advances fields of an `AMRHierarchy` level by level with subcycling.

    The stepper owns a list of fields and the time of every level. Call
    `advance` for one coarse step or `run` for several; the fields on the
    hierarchy are the current state and are updated in place. See the module
    docstring for the ordering, the time interpolation and the internal fields.

    Args:
        hierarchy: The hierarchy whose fields are advanced. Its patches,
            levels and ranks may change through a regrid hook.
        fields: Name, or sequence of names, of the fields to advance. They
            must already be allocated on ``hierarchy`` and are filled and
            advanced on every level.
        advance: The callback ``advance(level, dt)`` called for every step of
            every level, or a mapping (or sequence) from level number to such
            a callback. It advances the level's fields in place, usually with
            `AmrLevel.update`.
        dt: Default coarse time step; `advance` and `run` use it when no
            ``dt`` is given. Positive and finite.
        time: Initial time of every level (default 0).
        ratio: Number of steps a finer level takes for one of the level below
            when ``subcycle`` is true, a positive integer. By default the refinement
            ratio between the two levels, the largest of the axes where it differs.
        subcycle: Whether finer levels take ``ratio`` steps of ``dt / ratio``
            (default true). With false every level takes one step of the same
            ``dt``.
        reflux: Whether the stepper calls `FluxRegister.reflux` for the listed
            fields after the finer levels catch up: true (default: all fields,
            which must then be cell-centered), false, or a sequence of field
            names (or one name). See `AmrLevel.update`.
        interpolation: Spatial interpolation from the level below:
            ``"bilinear"`` (default) or ``"quadratic"``.
        regrid: Optional hook ``regrid(level, time)`` called at the start of
            every level step. At level 0 it may return a tagging mapping for
            `AMRHierarchy.regrid` (``None`` for no regrid); at a finer level
            returning one is a `RuntimeError`.
        regrid_options: Keyword arguments passed to `AMRHierarchy.regrid`
            (their ``fields`` are extended with the stepper's fields so its
            state always moves).

    Attributes:
        hierarchy: The hierarchy currently advanced.
        fields: Tuple of field names.
        dt: Default coarse time step (``None`` until `advance` gives one).
        ratio: The subcycling ratio.
        subcycle: Whether finer levels subcycle.
        interpolation: The spatial interpolation of the fine halos.
        register: The `FluxRegister` of the current hierarchy.
    """

    # ------------------------------------------------------------------ #
    # Setup and validation

    @staticmethod
    def _check_fields(
        hierarchy: AMRHierarchy, fields: str | Sequence[str]
    ) -> tuple[str, ...]:
        names = [fields] if isinstance(fields, str) else list(fields)
        if not names:
            raise ValueError("fields must name at least one field")
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError(f"field names must be non-empty strings, got {name!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"a field is named twice in {names}")
        missing = [name for name in names if name not in hierarchy.field_names]
        if missing:
            raise KeyError(
                f"hierarchy has no field {missing[0]!r}; allocate it before "
                "constructing the TimeStepper"
            )
        return tuple(names)

    def _resolve_advance(
        self,
        advance: Callable[[AmrLevel, float], None]
        | Mapping[int, Callable[[AmrLevel, float], None]]
        | Sequence[Callable[[AmrLevel, float], None]],
    ) -> None:
        if callable(advance):
            self._advance_single: Callable[[AmrLevel, float], None] | None = advance
            self._advance_by_level: (
                dict[int, Callable[[AmrLevel, float], None]] | None
            ) = None
            return
        if isinstance(advance, Mapping):
            items = dict(advance)
        elif isinstance(advance, Sequence) and not isinstance(advance, (str, bytes)):
            items = dict(enumerate(advance))
        else:
            raise TypeError(
                "advance must be a callback or a mapping/sequence of callbacks"
            )
        checked: dict[int, Callable[[AmrLevel, float], None]] = {}
        for level, callback in items.items():
            if not _is_integer(level) or int(level) < 0:
                raise ValueError(
                    f"advance callback keys must be non-negative integers, "
                    f"got {level!r}"
                )
            if not callable(callback):
                raise TypeError(
                    f"the advance callback of level {level} is not callable"
                )
            checked[int(level)] = callback
        if not checked:
            raise ValueError("advance must name at least one level callback")
        self._advance_single = None
        self._advance_by_level = checked

    def _check_reflux(
        self, hierarchy: AMRHierarchy, reflux: bool | str | Sequence[str]
    ) -> tuple[str, ...]:
        if isinstance(reflux, bool):
            selected = list(self.fields) if reflux else []
        elif isinstance(reflux, str):
            selected = [reflux]
        else:
            selected = list(reflux)
        for name in selected:
            if name not in self.fields:
                raise KeyError(
                    f"reflux names field {name!r}, which is not one of {self.fields}"
                )
        if len(set(selected)) != len(selected):
            raise ValueError(f"a field is named twice in reflux {selected}")
        for name in selected:
            if hierarchy.centering(name) != "cell":
                raise ValueError(
                    f"cannot reflux field {name!r}: it is "
                    f"{hierarchy.centering(name)}-centered, FluxRegister "
                    "needs a cell-centered field; pass reflux=[] or a list "
                    "of cell-centered fields"
                )
        return tuple(selected)

    def _allocate_hidden(self, hierarchy: AMRHierarchy) -> None:
        """Allocate the old and between-time fields next to every user field."""
        for name in self.fields:
            spec = hierarchy._field_specs[name]
            options: dict[str, Any] = {
                "dtype": spec["dtype"],
                "halo": int(spec["halo"]),
                "split": spec["split"],
                "centering": spec["centering"],
                "conservative": bool(spec["conservative"]),
                "num_components": spec["num_components"],
            }
            for hidden in (self._old_names[name], self._between_names[name]):
                hierarchy.allocate_field(hidden, **options)

    def _set_initial_times(self, initial_time: float) -> None:
        levels = range(self.hierarchy.max_level + 1)
        self._times = {level: initial_time for level in levels}
        self._old_times = {level: initial_time for level in levels}
        self._dts = {level: 0.0 for level in levels}
        self._counts = {level: 0 for level in levels}

    def _copy_current_to_old(self) -> None:
        """Make the old snapshot of every level the current state."""
        for patch in self.hierarchy.patches:
            if not patch.is_local:
                continue
            for name in self.fields:
                patch.field(self._old_names[name]).local[...] = patch.field(name).local
        fallback = self.hierarchy.attrs.get("time", 0.0)
        for level in self._old_times:
            self._old_times[level] = self._times.get(
                level, 0.0 if fallback is None else float(fallback)
            )

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        fields: str | Sequence[str],
        advance: Callable[[AmrLevel, float], None]
        | Mapping[int, Callable[[AmrLevel, float], None]]
        | Sequence[Callable[[AmrLevel, float], None]],
        *,
        dt: float | None = None,
        time: float = 0.0,
        ratio: int | None = None,
        subcycle: bool = True,
        reflux: bool | str | Sequence[str] = True,
        interpolation: str = "bilinear",
        regrid: Callable[[int, float], Mapping[int, Any] | None] | None = None,
        regrid_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Build the driver, allocate its time-level fields and check the options."""
        self.hierarchy = hierarchy
        self._comm = hierarchy.comm
        self.fields = self._check_fields(hierarchy, fields)
        self._resolve_advance(advance)
        self.dt = None if dt is None else _positive(dt, "dt")
        initial_time = _finite(time, "time")
        if ratio is None:
            chosen_ratio = None
        elif _is_integer(ratio) and int(ratio) >= 1:
            chosen_ratio = int(ratio)
        else:
            raise ValueError(f"ratio must be a positive integer, got {ratio!r}")
        #: The steps of a finer level for one below; ``None``: the largest refinement
        #: ratio of the axes between the two levels.
        self.ratio: int | None = chosen_ratio
        self.subcycle = bool(subcycle)
        if interpolation not in _INTERPOLATIONS:
            raise ValueError(
                f"interpolation must be one of {_INTERPOLATIONS}, got {interpolation!r}"
            )
        self.interpolation = interpolation
        self._reflux_fields = self._check_reflux(hierarchy, reflux)
        if regrid is not None and not callable(regrid):
            raise TypeError("regrid must be a callback or None")
        self._regrid_hook = regrid
        if regrid_options is not None and not isinstance(regrid_options, Mapping):
            raise TypeError("regrid_options must be a mapping or None")
        self._regrid_options = dict(regrid_options or {})

        # internal time snapshots, named after the fields
        self._old_names = {name: _OLD_PREFIX + name for name in self.fields}
        self._between_names = {name: _BETWEEN_PREFIX + name for name in self.fields}
        self._hidden_names = tuple(
            [*self._old_names.values(), *self._between_names.values()]
        )
        clash = sorted(set(self._hidden_names) & set(hierarchy.field_names))
        if clash:
            raise ValueError(
                f"hierarchy already has the internal field name {clash[0]!r} "
                "of a TimeStepper; use a fresh hierarchy or reuse its stepper"
            )
        self._allocate_hidden(hierarchy)

        self._times: dict[int, float] = {}
        self._old_times: dict[int, float] = {}
        self._dts: dict[int, float] = {}
        self._counts: dict[int, int] = {}
        self._set_initial_times(initial_time)
        self._copy_current_to_old()
        self.register = FluxRegister(hierarchy)
        self._levels: dict[int, AmrLevel] = {}
        self._in_step = False
        hierarchy.attrs["time"] = initial_time

    def _remove_hidden(self, hierarchy: AMRHierarchy) -> None:
        """Take the internal fields off ``hierarchy`` (before a regrid)."""
        names = set(self._hidden_names)
        for patch in hierarchy.patches:
            for name in names:
                patch._fields.pop(name, None)
        for name in names:
            hierarchy._field_specs.pop(name, None)
        hierarchy._flats.clear()
        hierarchy._schedules.clear()

    # ------------------------------------------------------------------ #
    # Properties and level views

    @property
    def time(self) -> float:
        """Current time of the coarsest level."""
        return self._times[0]

    @property
    def max_level(self) -> int:
        """Finest level currently present in the hierarchy."""
        return self.hierarchy.max_level

    @property
    def reflux_fields(self) -> tuple[str, ...]:
        """Fields for which the stepper calls `FluxRegister.reflux`."""
        return self._reflux_fields

    def level(self, level: int) -> AmrLevel:
        """The `AmrLevel` view of ``level`` (created on first request)."""
        number = _level_number(level)
        if number not in self._levels:
            self._levels[number] = AmrLevel(self, number)
        return self._levels[number]

    @property
    def levels(self) -> tuple[AmrLevel, ...]:
        """The `AmrLevel` views of levels 0 to ``max_level``."""
        return tuple(self.level(level) for level in range(self.max_level + 1))

    def level_time(self, level: int) -> float:
        """Current time of ``level``."""
        number = _level_number(level)
        if number not in self._times:
            raise ValueError(
                f"hierarchy has no level {number} (it has 0 to {self.max_level})"
            )
        return self._times[number]

    def _synchronized(self) -> bool:
        """Whether every existing level is at the time of level 0."""
        now = self.time
        for level in range(self.max_level + 1):
            later = self._times.get(level, now)
            scale = max(1.0, abs(now), abs(later))
            if abs(later - now) > 1e-12 * scale:
                return False
        return True

    # ------------------------------------------------------------------ #
    # Time-interpolated fill_patch

    def _select_names(self, name: str | Sequence[str] | None) -> tuple[str, ...]:
        if name is None:
            return self.fields
        names = (name,) if isinstance(name, str) else tuple(name)
        for field in names:
            if field not in self.fields:
                raise KeyError(
                    f"field {field!r} is not one of the stepper's fields {self.fields}"
                )
        return names

    def _interpolate_coarse(self, level: int, name: str, time: float) -> None:
        """Write field ``name`` of ``level`` interpolated in time to ``time``."""
        old_name = self._old_names[name]
        between_name = self._between_names[name]
        t0 = self._old_times[level]
        t1 = self._times[level]
        if t0 == t1 or time == t0:
            mode, theta = "old", 0.0
        elif time == t1:
            mode, theta = "current", 1.0
        else:
            span = t1 - t0
            offset = time - t0
            if not (math.isfinite(span) and math.isfinite(offset)):
                raise ValueError(
                    "the time extrapolation factor overflows double precision "
                    f"(t0={t0!r}, t1={t1!r}, time={time!r})"
                )
            theta = offset / span
            if not math.isfinite(theta):
                raise ValueError(
                    "the time extrapolation factor overflows double precision "
                    f"(t0={t0!r}, t1={t1!r}, time={time!r})"
                )
            mode = "blend"
        for patch in self.hierarchy.local_patches:
            if patch.level != level:
                continue
            current = patch.field(name).local
            old = patch.field(old_name).local
            between = patch.field(between_name).local
            if mode == "old":
                between[...] = old
            elif mode == "current":
                between[...] = current
            else:
                # old + theta * (current - old) keeps a constant field exact
                # even when theta is far outside [0, 1]
                between[...] = old + theta * (current - old)

    def fill_patch(
        self,
        level: int | None,
        name: str | Sequence[str] | None = None,
        *,
        time: float | None = None,
        interpolation: str | None = None,
    ) -> None:
        """Fill the halos of ``name`` on ``level`` (all levels if ``None``).

        ``name`` defaults to every field of the stepper; ``time`` defaults to
        the level's current time; ``interpolation`` to the stepper's spatial
        interpolation. On a finer level the halo points no patch of the same
        level covers are interpolated from the level below at ``time``:
        bilinear (or biquadratic) in space, and linear between the level
        below's old and new states in time. On level 0 they come from the same
        level and the periodic faces; points outside a non-periodic domain are
        left untouched for the boundary conditions. Collective over the
        hierarchy's communicator; a level with no patches is a collective
        no-op. See `AMRHierarchy.exchange_halos`.
        """
        names = self._select_names(name)
        interp = self.interpolation if interpolation is None else interpolation
        if interp not in _INTERPOLATIONS:
            raise ValueError(
                f"interpolation must be one of {_INTERPOLATIONS}, got {interp!r}"
            )
        at = None if time is None else _finite(time, "time")
        if level is None:
            levels = list(range(self.max_level + 1))
        else:
            number = _level_number(level)
            levels = [number] if number <= self.max_level else []
        for number in levels:
            if not self.hierarchy.patches_at_level(number):
                continue
            at_level = self._times[number] if at is None else at
            if number > 0:
                for field in names:
                    self._interpolate_coarse(number - 1, field, at_level)
                for field in names:
                    self.hierarchy.exchange_halos(
                        field,
                        level=number,
                        below=self._between_names[field],
                        interpolation=interp,
                    )
            else:
                for field in names:
                    self.hierarchy.exchange_halos(field, level=0, interpolation=interp)

    def _agree(self, error: BaseException | None) -> BaseException | None:
        """Agree over the communicator whether any rank failed."""
        failed = int(self._comm.allreduce(int(error is not None), op=MPI.LOR))
        if not failed:
            return None
        messages = self._comm.allgather(
            ""
            if error is None
            else f"rank {self._comm.Get_rank()}: {type(error).__name__}: {error}"
        )
        if error is not None:
            return error
        details = "; ".join(message for message in messages if message)
        return RuntimeError(f"a callback failed on another rank ({details})")

    # ------------------------------------------------------------------ #
    # Error agreement and callbacks

    def _call_with_agreement(self, function: Callable[[], Any]) -> Any:
        """Run ``function``; if any rank raises, every rank raises."""
        result: Any = None
        error: BaseException | None = None
        try:
            result = function()
        except BaseException as exc:  # noqa: BLE001 - re-raised on every rank
            error = exc
        agreed = self._agree(error)
        if agreed is not None:
            raise agreed
        return result

    def _callback_for(self, level: int) -> Callable[[AmrLevel, float], None]:
        if self._advance_single is not None:
            return self._advance_single
        assert self._advance_by_level is not None
        if level not in self._advance_by_level:
            raise KeyError(
                f"no advance callback for level {level}; supply one for every "
                "level that can appear"
            )
        return self._advance_by_level[level]

    # ------------------------------------------------------------------ #
    # Regridding

    def _apply_regrid(
        self,
        tags: Mapping[int, Any],
        time: float,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        """Rebuild the hierarchy with ``tags``, keeping fields and times."""
        old_hierarchy = self.hierarchy
        old_levels = set(range(old_hierarchy.max_level + 1))
        merged = dict(self._regrid_options)
        if options:
            merged.update(options)
        if merged.get("fields") is not None:
            given = merged["fields"]
            if isinstance(given, str):
                given = [given]
            hidden = set(self._hidden_names)
            chosen = [name for name in given if name not in hidden]
            merged["fields"] = list(dict.fromkeys([*chosen, *self.fields]))
        self._remove_hidden(old_hierarchy)
        try:
            new_hierarchy = old_hierarchy.regrid(tags, **merged)
        except BaseException:
            # leave the old hierarchy usable: put the snapshots back
            self._allocate_hidden(old_hierarchy)
            self._copy_current_to_old()
            raise
        self.hierarchy = new_hierarchy
        self._comm = new_hierarchy.comm
        self._allocate_hidden(new_hierarchy)
        new_levels = set(range(new_hierarchy.max_level + 1))
        for level in list(self._times):
            if level not in new_levels:
                for store in (
                    self._times,
                    self._old_times,
                    self._dts,
                    self._counts,
                ):
                    store.pop(level, None)
        for level in new_levels:
            if level not in old_levels:
                self._counts[level] = 0
                self._dts[level] = 0.0
            self._times[level] = time
            self._old_times[level] = time
        self.register = FluxRegister(new_hierarchy)
        self._copy_current_to_old()
        new_hierarchy.attrs["time"] = time

    def _collect_hook_tags(self, result: Mapping[int, Any] | None) -> dict[int, Any]:
        """Validate a hook's tags locally and agree on the same levels everywhere.

        A hook may return tags only on the ranks that have data there (or only
        on some ranks); levels missing on a rank get all-false tags of the
        level's shape. Invalid tags raise on every rank before the regrid's
        collectives start.
        """
        local: dict[int, Any] = {}
        error: BaseException | None = None
        try:
            if result is not None:
                if not isinstance(result, Mapping):
                    raise TypeError("a regrid hook must return a mapping or None")
                for key, values in result.items():
                    if not _is_integer(key) or int(key) < 0:
                        raise ValueError(
                            f"a tag level must be a non-negative integer, got {key!r}"
                        )
                    level = int(key)
                    array = np.asarray(values, dtype=bool)
                    shape = self.hierarchy.level_shape(level)
                    if array.shape != shape:
                        raise ValueError(
                            f"tags of level {level} have the shape {array.shape}, "
                            f"not {shape}"
                        )
                    local[level] = array
        except BaseException as exc:  # noqa: BLE001 - agreed over the communicator
            error = exc
        agreed = self._agree(error)
        if agreed is not None:
            raise agreed
        everyone = self._comm.allgather(sorted(local))
        levels = sorted({level for keys in everyone for level in keys})
        return {
            level: local.get(
                level,
                np.zeros(self.hierarchy.level_shape(level), dtype=bool),
            )
            for level in levels
        }

    def regrid(
        self,
        tags: Mapping[int, Any],
        **options: Any,
    ) -> None:
        """Regrid the hierarchy between steps, as the regrid hook would.

        Every level must be synchronized (all at level 0's time) and no step
        may be under way. ``tags`` is the mapping `AMRHierarchy.regrid` takes;
        ``options`` are passed to it (on top of the stepper's
        ``regrid_options``). The fields, the internal time snapshots and the
        flux register are rebuilt for the new hierarchy. Collective over the
        hierarchy's communicator.
        """
        if self._in_step:
            raise RuntimeError(
                "TimeStepper.regrid cannot be called during a step; use the "
                "regrid hook at level 0 or call regrid between steps"
            )
        if not self._synchronized():
            raise RuntimeError(
                "TimeStepper.regrid needs every level at the same time; the "
                "levels are not synchronized"
            )
        now = self.time
        self._apply_regrid(self._collect_hook_tags(tags), now, options)

    # ------------------------------------------------------------------ #
    # Stepping

    def _snapshot_level(self, level: int, time: float) -> None:
        """Copy the level's current fields into its old-time snapshot."""
        self._old_times[level] = time
        self._times[level] = time
        for patch in self.hierarchy.patches:
            if patch.level != level or not patch.is_local:
                continue
            for name in self.fields:
                patch.field(self._old_names[name]).local[...] = patch.field(name).local

    def _step_level(self, level: int, time: float, dt: float) -> None:
        """Advance ``level`` from ``time`` by ``dt`` and subcycle finer ones."""
        if self._regrid_hook is not None:
            hook = self._regrid_hook
            result = self._call_with_agreement(lambda: hook(level, time))
            any_result = int(self._comm.allreduce(int(result is not None), op=MPI.LOR))
            if any_result:
                if level != 0:
                    raise RuntimeError(
                        "a regrid hook may return tags only at level 0, "
                        f"not at level {level}: the levels are not synchronized"
                    )
                self._apply_regrid(self._collect_hook_tags(result), time)
        if not self.hierarchy.patches_at_level(level):
            return
        self._snapshot_level(level, time)
        self.fill_patch(level, time=time)
        self._dts[level] = dt
        view = self.level(level)

        def advance() -> None:
            self._callback_for(level)(view, dt)

        self._call_with_agreement(advance)
        new_time = time + dt
        self._times[level] = new_time
        self._counts[level] = self._counts.get(level, 0) + 1
        for name in self.fields:
            if name not in self._reflux_fields:
                self.register.reset(name)
        if level >= self.hierarchy.max_level:
            return
        if self.subcycle:
            steps = self.ratio or max(self.hierarchy.level_ratio(level + 1))
            fine_dt = dt / steps
            for substep in range(steps):
                fine_time = time + substep * fine_dt
                self._step_level(level + 1, fine_time, fine_dt)
        else:
            self._step_level(level + 1, time, dt)
        # the finer levels have caught up with this level: snap their labels
        # to its new time and reflux conservative fields onto it
        for deeper in range(level + 1, self.hierarchy.max_level + 1):
            if deeper in self._times:
                self._times[deeper] = new_time
        for name in self._reflux_fields:
            self.register.reflux(name, level=level)

    def advance(self, dt: float | None = None) -> float:
        """Take one coarse-level step and return the new time.

        ``dt`` defaults to the stepper's default ``dt``; it must be finite
        and positive. Every level must be synchronized before the step.
        Collective over the hierarchy's communicator.
        """
        step = self.dt if dt is None else dt
        if step is None:
            raise ValueError("advance needs dt: pass it or set the stepper's dt")
        step = _positive(step, "dt")
        if self._in_step:
            raise RuntimeError("TimeStepper.advance is already running")
        if not self._synchronized():
            raise RuntimeError(
                "TimeStepper.advance needs every level at the same time; the "
                "levels are not synchronized"
            )
        self._in_step = True
        try:
            start = self.time
            self._step_level(0, start, step)
            now = self._times[0]
            for level in range(self.max_level + 1):
                if level in self._times:
                    self._times[level] = now
            self.hierarchy.attrs["time"] = now
            return now
        finally:
            self._in_step = False

    def run(self, steps: int, dt: float | None = None) -> float:
        """Take ``steps`` coarse steps and return the new time.

        ``steps`` must be a non-negative integer; ``steps=0`` changes nothing.
        ``dt`` is passed to every `advance` call.
        """
        if not _is_integer(steps) or int(steps) < 0:
            raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
        for _ in range(int(steps)):
            self.advance(dt)
        return self.time
