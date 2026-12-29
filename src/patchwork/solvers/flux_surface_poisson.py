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
from typing import TYPE_CHECKING, Any, TypeAlias

import cunumpy as xp
import numpy as np
from methodcard import method
from scipy import sparse

from patchwork.mesh.polar_map import real_values
from patchwork.solvers.backends import Backend, LinearSystem, _superlu
from patchwork.solvers.nodal_poisson import NodalPoisson
from patchwork.spaces.boundaries import Dirichlet, Neumann
from patchwork.spaces.nodes import CompositeNodes

if TYPE_CHECKING:
    from patchwork.mesh.hierarchy import AMRHierarchy

__all__ = ["FluxSurfacePoisson"]

#: A coefficient: a number, a function of the physical point, or a value per node.
Coefficient: TypeAlias = float | np.ndarray | Callable[..., Any]


class _AveragedLU:
    """The LU of the operator with the average of every surface as one more unknown."""

    def __init__(
        self,
        matrix: sparse.csr_matrix,
        surface: np.ndarray,
        weight: np.ndarray,
        averaged: bool,
    ) -> None:
        """Factorize: ``surface`` and ``weight`` are the surface and reaction of every unknown.

        Unless ``averaged`` the averages are not coupled to the potential.
        """
        self._size = surface.size
        _, surface = np.unique(surface, return_inverse=True)
        total = np.bincount(surface, weight)
        coupling = sparse.csr_matrix(
            (-weight * averaged, (np.arange(surface.size), surface)),
            (surface.size, total.size),
        )
        joint = sparse.bmat([[matrix, coupling], [coupling.T, sparse.diags(total)]])
        self._factor = _superlu(sparse.csc_matrix(joint))
        self._zeros = np.zeros(total.size)

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The potential at the unknowns."""
        both = np.concatenate([right_hand_side, self._zeros])
        return self._factor.solve(both)[: self._size]


class _SaturatedLU:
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
        """Factorize: ``limit`` is the integrated saturation of every unknown."""
        self._size = surface.size
        _, surface = np.unique(surface, return_inverse=True)
        total = np.bincount(surface, weight)
        reaction = sparse.diags(weight)
        stiffness = sparse.csr_matrix(matrix - reaction)
        self._spread = sparse.csr_matrix(
            sparse.identity(self._size) + stiffness @ sparse.diags(1.0 / limit)
        )
        shares = sparse.csr_matrix(
            (weight * averaged, (np.arange(surface.size), surface)),
            (surface.size, total.size),
        )
        joint = sparse.bmat(
            [
                [stiffness + self._spread @ reaction, -self._spread @ shares],
                [-shares.T, sparse.diags(total)],
            ]
        )
        self._factor = _superlu(sparse.csc_matrix(joint))
        self._zeros = np.zeros(total.size)

    def solve(self, right_hand_side: np.ndarray) -> np.ndarray:
        """The potential at the unknowns."""
        both = np.concatenate([self._spread @ right_hand_side, self._zeros])
        return self._factor.solve(both)[: self._size]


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
        "every rank solves the whole plane on the host",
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

    The operator is factorized once; every `solve` costs two triangular solves.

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
        markers whose charges are those of the whole torus: the sum over all ranks. With
        ``potential`` the result is also written to the node field of that name. CuPy arrays
        give a CuPy potential; the solve runs on the host.
        """
        if (source is None) == (charge is None):
            raise ValueError("give either a source or a charge")
        if charge is None:
            if isinstance(source, str):
                source = self.nodes.from_patches(source)
            module = xp.get_array_module(source)
            source = module.asarray(source, dtype=float)
            if source.shape != (self.nodes.num_nodes,):
                raise ValueError(
                    f"expected a source on the {self.nodes.num_nodes} nodes, got {source.shape}"
                )
            charge = source * module.asarray(self.volumes)
        return self.poisson.solve(charge=charge, potential=potential)

    def __repr__(self) -> str:
        """The mesh of the plane."""
        return f"FluxSurfacePoisson({self.poisson.nodes.hierarchy!r}, toroidal={self.toroidal})"
