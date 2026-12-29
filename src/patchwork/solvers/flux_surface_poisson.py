r"""The field equation of a poloidal plane whose reaction acts on $\phi$ less its surface average.

$$-\nabla\cdot(\varepsilon\nabla\phi) + \kappa\,(\phi - \langle\phi\rangle) = \rho$$

on a mesh whose lines of constant first logical coordinate are the flux surfaces
(`patchwork.mesh.flux_surface_map.FluxSurfaceMap`). It is the gyrokinetic field equation of long
waves with adiabatic electrons for $\varepsilon = n_0 m_i / B^2$, the polarization of the ions, and
$\kappa = e^2 n_0 / T_e$, the answer of electrons that even out only along the magnetic field. With
$\lambda = e^2 n_0 / T_i$ (``saturation``) the polarization is that of all waves in the Padé form
$1 - \Gamma_0 \approx k_\perp^2\rho_i^2 / (1 + k_\perp^2\rho_i^2)$, which goes with charges averaged over
the Larmor circles.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cached_property
from typing import TYPE_CHECKING, Any, TypeAlias

import cunumpy as xp
import numpy as np
from methodcard import method
from scipy import sparse

from patchwork.mesh.polar_map import real_values
from patchwork.solvers.backends import (
    Backend,
    DeviceOperators,
    LinearSystem,
    _superlu,
)
from patchwork.solvers.nodal_poisson import NodalPoisson
from patchwork.spaces.boundaries import Dirichlet, Neumann
from patchwork.spaces.nodes import CompositeNodes

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

__all__ = ["FluxSurfacePoisson"]

#: A coefficient: a number, a function of the physical point, or a value per node.
Coefficient: TypeAlias = float | np.ndarray | Callable[..., Any]


class _SurfaceBlocks:
    r"""Direct solves on the device: a block LU with one dense block per flux surface.

    The stencil joins a surface only to its neighbours, and the averages are eliminated within
    their surface, so the operator is block tridiagonal. The inverses of the pivots are kept,
    already multiplied into the blocks beside them: a solve is two sweeps of matrix products
    over the surfaces, for any number of right-hand sides at once. Three blocks per surface are
    kept, ``24 surfaces angles^2`` bytes: 100 MB for 64 x 256 cells, 0.8 GB for 128 x 512.
    """

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        surface: np.ndarray,
        coupling: tuple[sparse.csr_matrix, sparse.csr_matrix],
        total: np.ndarray,
    ) -> None:
        """Factorize on the host the part ``matrix`` of the unknowns.

        ``coupling`` are the columns and the rows of the averages, with the diagonal ``total``.
        """
        count = total.size
        around = surface.size // count
        # the unknowns, surface by surface
        order = np.argsort(surface, kind="stable")
        ordered = sparse.csr_matrix(matrix[order][:, order])
        columns = coupling[0][order].toarray().reshape(count, around, count)
        rows = coupling[1][:, order].toarray().reshape(count, count, around)

        def block(i: int, j: int) -> np.ndarray:
            part = ordered[i * around : (i + 1) * around, j * around : (j + 1) * around]
            return part.toarray() - np.outer(columns[i, :, j] / total[j], rows[j, j])

        inverse, below, above = np.zeros((3, count, around, around))
        for i in range(count):
            pivot = block(i, i)
            before = block(i, i - 1) if i else None
            if before is not None:
                pivot -= before @ above[i - 1]
            inverse[i] = np.linalg.inv(pivot)
            if before is not None:
                below[i] = inverse[i] @ before
            if i + 1 < count:
                above[i] = inverse[i] @ block(i, i + 1)
        self._factors = order, inverse, below, above
        self._device = DeviceOperators()

    def solve(self, right_hand_side: Any) -> Any:
        """The potential at the unknowns, ``(n,)`` or ``(n, count)``."""
        module = xp.get_array_module(right_hand_side)
        factors = self._factors
        if xp.is_gpu(right_hand_side):
            factors = self._device.array("factors", factors)
        order, inverse, below, above = factors
        count, around = inverse.shape[:2]
        parts = module.matmul(
            inverse, right_hand_side[order].reshape(count, around, -1)
        )
        for i in range(1, count):
            parts[i] -= below[i] @ parts[i - 1]
        for i in range(count - 2, -1, -1):
            parts[i] -= above[i] @ parts[i + 1]
        found = module.empty_like(right_hand_side)
        found[order] = parts.reshape(right_hand_side.shape)
        return found


class _AveragedLU:
    """The LU of the operator with the average of every surface as one more unknown.

    SuperLU on the host; CuPy arrays are solved on the device by `_SurfaceBlocks`, which the
    first of them factorizes.
    """

    #: `NodalPoisson` leaves CuPy arrays on the device
    device = True

    def _join(
        self,
        matrix: sparse.csr_matrix,
        surface: np.ndarray,
        columns: sparse.csr_matrix,
        rows: sparse.csr_matrix,
        total: np.ndarray,
    ) -> None:
        """Keep the parts of the joint matrix; the averages have the diagonal ``total``."""
        self._size = surface.size
        self._zeros = np.zeros(total.size)
        self._parts = sparse.csr_matrix(matrix), surface, (columns, rows), total

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        surface: np.ndarray,
        weight: np.ndarray,
        averaged: bool,
    ) -> None:
        """Set up: ``surface`` and ``weight`` are the surface and reaction of every unknown.

        Unless ``averaged`` the averages are not coupled to the potential.
        """
        _, surface = np.unique(surface, return_inverse=True)
        total = np.bincount(surface, weight)
        coupling = sparse.csr_matrix(
            (-weight * averaged, (np.arange(surface.size), surface)),
            (surface.size, total.size),
        )
        self._join(matrix, surface, coupling, coupling.T.tocsr(), total)

    @cached_property
    def _factor(self) -> Any:
        """The LU on the host."""
        matrix, _, (columns, rows), total = self._parts
        joint = sparse.bmat([[matrix, columns], [rows, sparse.diags(total)]])
        return _superlu(sparse.csc_matrix(joint))

    @cached_property
    def _blocks(self) -> _SurfaceBlocks:
        """The factors for the device."""
        return _SurfaceBlocks(*self._parts)

    def solve(self, right_hand_side: Any) -> Any:
        """The potential at the unknowns, for ``(n,)`` or ``(n, count)`` values."""
        if xp.is_gpu(right_hand_side):
            return self._blocks.solve(right_hand_side)
        zeros = np.zeros((self._zeros.size, *right_hand_side.shape[1:]))
        return self._factor.solve(np.concatenate([right_hand_side, zeros]))[
            : self._size
        ]


class _SaturatedLU(_AveragedLU):
    """The LU of the operator whose polarization is ``K (1 + C K)^-1``, times ``1 + K C``.

    ``C`` is the inverse of the diagonal ``limit``, what the polarization tends to at short
    waves. The product with ``1 + K C`` leaves the stencil of ``K``.
    """

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        surface: np.ndarray,
        weight: np.ndarray,
        averaged: bool,
        limit: np.ndarray,
    ) -> None:
        """Set up: ``limit`` is the integrated saturation of every unknown."""
        _, surface = np.unique(surface, return_inverse=True)
        total = np.bincount(surface, weight)
        reaction = sparse.diags(weight)
        stiffness = sparse.csr_matrix(matrix - reaction)
        self._spread = sparse.csr_matrix(
            sparse.identity(surface.size) + stiffness @ sparse.diags(1.0 / limit)
        )
        shares = sparse.csr_matrix(
            (weight * averaged, (np.arange(surface.size), surface)),
            (surface.size, total.size),
        )
        self._join(
            sparse.csr_matrix(stiffness + self._spread @ reaction),
            surface,
            sparse.csr_matrix(-self._spread @ shares),
            sparse.csr_matrix(-shares.T),
            total,
        )
        self._device = DeviceOperators()

    @cached_property
    def _padded(self) -> tuple[np.ndarray, np.ndarray]:
        """The entries of ``1 + K C`` and their columns, as many in every row."""
        spread = self._spread
        filled = np.diff(spread.indptr)
        place = np.arange(filled.max()) < filled[:, None]
        values, columns = np.zeros(place.shape), np.zeros(place.shape, dtype=np.int64)
        values[place], columns[place] = spread.data, spread.indices
        return values, columns

    def solve(self, right_hand_side: Any) -> Any:
        """The potential at the unknowns, for ``(n,)`` or ``(n, count)`` values."""
        if xp.is_gpu(right_hand_side):
            values, columns = self._device.array("spread", self._padded)
            taken = right_hand_side[columns]
            given = (
                values.reshape(*values.shape, *[1] * (taken.ndim - 2)) * taken
            ).sum(axis=1)
        else:
            given = self._spread @ right_hand_side
        return super().solve(given)


class _AveragedBackend(Backend):
    """`_AveragedLU` or `_SaturatedLU` for `NodalPoisson`.

    ``weight`` is the integrated reaction of every node, ``limit`` the integrated saturation.
    Without ``averaged`` the reaction acts on the whole potential.
    """

    name = "surface-averaged lu"

    def __init__(
        self,
        surface: np.ndarray,
        weight: np.ndarray,
        limit: np.ndarray | None = None,
        averaged: bool = True,
    ) -> None:
        self._surface, self._weight, self._limit = surface, weight, limit
        self._averaged = averaged

    def setup(self, system: LinearSystem) -> _AveragedLU | _SaturatedLU:
        """Factorize the operator of ``system`` with the averages."""
        rows = system.unknowns
        given = system.matrix, self._surface[rows], self._weight[rows], self._averaged
        if self._limit is None:
            return _AveragedLU(*given)
        return _SaturatedLU(*given, self._limit[rows])


@method(
    equations={
        "problem": r"-\nabla\cdot(\varepsilon\nabla\phi) + \kappa\,(\phi - \langle\phi\rangle) = \rho",
        "average": r"\langle\phi\rangle(s) = \frac{\oint \kappa\,\phi\, R\,\det DF\, d\theta}{\oint \kappa\, R\,\det DF\, d\theta} \approx \frac{\sum_{p \in s} d_p \phi_p}{\sum_{p \in s} d_p}, \qquad d_p = 2\pi R_p V_p \kappa_p",
        "matrix": r"\begin{pmatrix} K + D & -D P \\ -P^\top D & P^\top D P \end{pmatrix} \begin{pmatrix} \phi \\ a \end{pmatrix} = \begin{pmatrix} q \\ 0 \end{pmatrix}, \qquad D = \mathrm{diag}(d_p), \quad P_{ps} = 1 \text{ if } p \in s, \quad q_p = 2\pi R_p V_p \rho_p",
        "saturation": r"K \to K\,(1 + \Lambda^{-1} K)^{-1}, \qquad \Lambda = \mathrm{diag}(2\pi R_p V_p \lambda_p) \quad \text{(Padé: } \varepsilon k^2 \to \lambda\, \tfrac{b}{1 + b}, \; b = \varepsilon k^2 / \lambda = k^2\rho_i^2\text{)}",
        "energy": r"\phi^\top K \phi + \sum_p d_p (\phi_p - a_{s(p)})^2 > 0",
    },
    order=2,
    assumptions=(
        r"the first logical axis labels the flux surfaces and the second, periodic, runs along them; without the weight $R$ (`toroidal=False`) the plane is the cross-section of a straight column or a slab",
        r"$\varepsilon$ is a number at every point: $\nabla_\perp$ is taken as the gradient in the plane, an error of $O(B_\mathrm{pol}^2 / B^2)$",
        r"where $\kappa$ is constant on a surface, as $n_0$ and $T_e$ are, $\langle\phi\rangle$ is the usual average over the volume between two surfaces; else $\kappa$ weights it, so that the reaction has no net charge on any surface and the operator stays symmetric",
        r"$K$ is the stiffness of the bilinear elements with $2\pi R\,\varepsilon$ at the cell centres, the other terms are lumped on the nodes",
        r"with `saturation` the matrix is multiplied by $1 + K\Lambda^{-1}$, which keeps its stencil but not its symmetry, and the end surfaces are grounded or without flux; the Padé form is within 7 % of $1 - \Gamma_0$ at any wavelength",
        "one level: the average over a surface does not cross refined patches",
        "at least one of the two end surfaces has a prescribed potential",
        "every rank solves the whole plane, on the host by a sparse LU, on a device by a block LU over the surfaces",
    ),
    references=(
        "[Dorland and Hammett, Phys. Fluids B 5, 812 (1993)](https://doi.org/10.1063/1.860934): the electrons do not answer the average over a flux surface",
        "[Lee, J. Comput. Phys. 72, 243 (1987)](https://doi.org/10.1016/0021-9991(87)90080-5): the polarization density",
    ),
    components=(NodalPoisson,),
)
class FluxSurfacePoisson:
    r"""Solve $-\nabla\cdot(\varepsilon\nabla\phi) + \kappa(\phi - \langle\phi\rangle) = \rho$ on a plane.

        mapping = FluxSurfaceMap(s, radius, height)
        mesh = AMRHierarchy((64, 256), mapping.bounds, periodic=mapping.periodic, map=mapping)
        solver = FluxSurfacePoisson(mesh, coefficient=polarization, reaction=electrons)
        potential = solver.solve(charge_density)

    ``coefficient`` $\varepsilon$ and ``reaction`` $\kappa$ are positive: numbers, functions of the
    physical point $(R, Z)$ or arrays over `nodes`. ``faces`` are the conditions on the
    first and the last surface, ``"x_lower"`` and ``"x_upper"``: a `Dirichlet` potential
    (grounded by default) or ``Neumann()``, no flux, on one of them.

    ``saturation`` $\lambda$, given as ``reaction`` is, bounds the polarization at short waves: with
    $\lambda = e^2 n_0 / T_i$ it is that of ions with Larmor circles in the Padé form,
    $\lambda b / (1 + b)$ with $b = \varepsilon k^2/\lambda$. ``None`` leaves that of long waves.

    With ``toroidal`` (the default) the plane is the cross-section of a torus about the axis
    $R = 0$, the first physical coordinate, and integrals go over the whole rings: `volumes` are
    $2\pi R V$, and a charge is that of the ring through its node. For a wedge or one of $n$ planes
    scale the charge by the number of them that fill the torus.

    In a torus the average goes around both angles, so it is that of the mean over the planes. With
    ``averaged=False`` the reaction is $\kappa\phi$, for a wave that has no such average: solve the
    mean over the planes with the average, and what every plane differs from it without. A
    plane solved by itself with the average takes a wave $m = 0, n \neq 0$ for a zonal flow.

    The first `solve` factorizes the operator, every other one costs two triangular solves. CuPy
    charges have factors of their own on the device, with a dense block per surface
    (``24 surfaces angles^2`` bytes); give all planes in one call there.

    Attributes:
        nodes: The `CompositeNodes` of the hierarchy.
        volumes: The volume that belongs to every node, over the ring with ``toroidal``.
        surface: The number of the flux surface of every node, from the inside.
        poisson: The `NodalPoisson` underneath.
    """

    def _values(self, name: str, given: Coefficient) -> tuple[np.ndarray, np.ndarray]:
        """A coefficient on the nodes and at the cell centres, checked."""
        nodes = self.nodes
        corners = nodes.cell_corners
        if callable(given):
            found = []
            for points in (nodes.coordinates.T, nodes.cell_centers.T):
                value = real_values(np, given(*points))
                found.append(np.broadcast_to(value, points[0].shape))
            on_nodes, on_cells = found
        else:
            value = real_values(np, given)
            if value.shape not in ((), (nodes.num_nodes,)):
                raise ValueError(
                    f"the {name} is a number, a function of the point or an array over the "
                    f"{nodes.num_nodes} nodes, got the shape {value.shape}"
                )
            on_nodes = np.broadcast_to(value, (nodes.num_nodes,))
            on_cells = on_nodes[corners].mean(axis=1)
        for value in (on_nodes, on_cells):
            if not (np.isfinite(value).all() and (value > 0.0).all()):
                raise ValueError(f"the {name} must be positive and finite everywhere")
        return on_nodes, on_cells

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        coefficient: Coefficient,
        reaction: Coefficient,
        saturation: Coefficient | None = None,
        faces: Mapping[str, Dirichlet | Neumann] | None = None,
        toroidal: bool = True,
        averaged: bool = True,
    ) -> None:
        """Assemble the operator of the plane and factorize it."""
        if hierarchy.ndim != 2 or tuple(hierarchy.periodic) != (False, True):
            raise ValueError(
                "the field equation is that of a 2D plane with the flux surfaces along its "
                f"second, periodic axis; got {hierarchy.ndim} axes, periodic "
                f"{tuple(hierarchy.periodic)}"
            )
        if hierarchy.max_level > 0:
            raise NotImplementedError(
                "the average over a flux surface takes one level, not a refined mesh"
            )
        conditions = {
            face: (faces or {}).get(face, Dirichlet(0.0))
            for face in ("x_lower", "x_upper")
        }
        unknown = set(faces or ()) - set(conditions)
        if unknown:
            raise ValueError(
                f"unknown faces {sorted(unknown)}; expected {[*conditions]}"
            )
        for face, condition in conditions.items():
            if isinstance(condition, Neumann) and (
                callable(condition.gradient) or condition.gradient != 0
            ):
                raise NotImplementedError(
                    f"{face} takes a potential or the natural condition, Neumann(0)"
                )
        if all(isinstance(condition, Neumann) for condition in conditions.values()):
            raise ValueError(
                "a potential constant on every surface gets no reaction: without a Dirichlet "
                "condition on x_lower or x_upper it is known up to a constant only"
            )
        if saturation is not None:
            for face, condition in conditions.items():
                if isinstance(condition, Dirichlet) and (
                    callable(condition.value) or condition.value != 0
                ):
                    raise NotImplementedError(
                        f"{face}: with a saturation the end surfaces are grounded or "
                        "without flux"
                    )
        self.nodes = nodes = CompositeNodes(hierarchy)
        self.surface = nodes.lattice[:, 0].astype(np.int64)
        surfaces, around = (int(n) for n in hierarchy.base_shape)
        if nodes.num_nodes != (surfaces + 1) * around:
            raise ValueError("the mesh must be the whole rectangle of its two axes")
        self.toroidal, self.averaged = bool(toroidal), bool(averaged)
        rings, cell_rings = np.ones(nodes.num_nodes), np.ones(len(nodes.cell_corners))
        if self.toroidal:
            if not nodes.coordinates[:, 0].min() > 0.0:
                raise ValueError(
                    "the torus needs R > 0 on the whole plane (toroidal=False for a "
                    "straight column or a slab)"
                )
            rings = 2.0 * np.pi * nodes.coordinates[:, 0]
            cell_rings = 2.0 * np.pi * nodes.cell_centers[:, 0]
        self.volumes = nodes.volumes * rings
        _, across = self._values("coefficient", coefficient)
        self.reaction, _ = self._values("reaction", reaction)
        self._weight = self.volumes * self.reaction
        self._device = DeviceOperators()
        limit = None
        if saturation is not None:
            limit = self.volumes * self._values("saturation", saturation)[0]
        self._surface_weight = np.bincount(self.surface, self._weight)
        self.poisson = NodalPoisson(
            hierarchy,
            nodes=nodes,
            mass="centered",
            faces=conditions,
            coefficient=across * cell_rings,
            reaction=self.reaction * rings,
            backend=_AveragedBackend(self.surface, self._weight, limit, self.averaged),
        )

    def surface_average(self, values: np.ndarray) -> np.ndarray:
        r"""$\langle\cdot\rangle$ of values on the nodes, one number per surface from the inside."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.nodes.num_nodes,):
            raise ValueError(
                f"expected values on the {self.nodes.num_nodes} nodes, got {values.shape}"
            )
        total = np.bincount(self.surface, self._weight * values)
        return total / self._surface_weight

    def response(self, potential: np.ndarray) -> np.ndarray:
        r"""The reaction $\kappa(\phi - \langle\phi\rangle)$ to a potential on the nodes.

        Its integral over every surface is zero, unless the solver is not ``averaged``.
        """
        if not self.averaged:
            return self.reaction * np.asarray(potential)
        average = self.surface_average(potential)
        return self.reaction * (np.asarray(potential) - average[self.surface])

    def _solve_planes(self, charge: Any) -> Any:
        """`solve` for charges ``(planes, nodes)``."""
        module = xp.get_array_module(charge)
        charge = module.asarray(charge, dtype=float)
        if charge.shape[1] != self.nodes.num_nodes:
            raise ValueError(
                f"expected charges on the {self.nodes.num_nodes} nodes, got {charge.shape}"
            )
        fixed, lift, free = (
            self._device.array(name, host) if xp.is_gpu(charge) else host
            for name, host in (
                ("fixed", self.poisson._values),
                ("lift", self.poisson._constant),
                ("free", self.poisson.free),
            )
        )
        found = module.tile(fixed, (charge.shape[0], 1))
        solver = self.poisson.solver
        if charge.shape[0] and solver is not None:
            found[:, free] = solver.solve((charge[:, free] + lift).T).T
        return found

    def solve(
        self,
        source: Any = None,
        potential: str | None = None,
        *,
        charge: Any = None,
    ) -> Any:
        r"""The potential on all nodes for a density or a charge.

        ``source`` is $\rho$ on the nodes, an array or the name of a node-centered field, and
        ``charge`` its integral over `volumes`, as `CompositeNodes.deposit` gives it for
        markers whose charges are those of the whole torus: the sum over all ranks. An array
        ``(planes, nodes)`` is solved for every plane at once. With
        ``potential`` the result is also written to the node field of that name. CuPy arrays
        are solved on the device and give a CuPy potential (`_SurfaceBlocks`).
        """
        if (source is None) == (charge is None):
            raise ValueError("give either a source or a charge")
        if charge is None:
            if isinstance(source, str):
                source = self.nodes.from_patches(source)
            module = xp.get_array_module(source)
            source = module.asarray(source, dtype=float)
            if source.shape[-1:] != (self.nodes.num_nodes,):
                raise ValueError(
                    f"expected a source on the {self.nodes.num_nodes} nodes, got {source.shape}"
                )
            charge = source * module.asarray(self.volumes)
        if np.ndim(charge) == 2:
            if potential is not None:
                raise ValueError("a node field takes the potential of one plane")
            return self._solve_planes(charge)
        return self.poisson.solve(charge=charge, potential=potential)

    def __repr__(self) -> str:
        """The mesh of the plane."""
        return f"FluxSurfacePoisson({self.poisson.nodes.hierarchy!r}, toroidal={self.toroidal})"
