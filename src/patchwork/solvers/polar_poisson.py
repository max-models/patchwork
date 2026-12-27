r"""Poisson's equation on polar splines: a direct solve, one toroidal mode after the other.

The map of a `PolarSplines` space does not depend on its third axis. Along it the matrices are
circulant, a Fourier transform decouples them, and every mode is a sparse system on the
cross-section that is factorized once.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method
from scipy import sparse

from patchwork.mesh.polar_map import real_values
from patchwork.solvers.backends import _superlu
from patchwork.spaces.boundaries import Dirichlet, Neumann
from patchwork.spaces.polar import PolarSplines
from patchwork.spaces.polar_integrals import Function, PolarIntegrals

__all__ = ["PolarPoisson"]

#: The largest net charge a natural wall takes, as a share of the sum of the absolute load:
#: the round-off of a deposit in single precision.
NEUTRAL = 1e-6

#: A source function may have this many times the distance of the wall to the circle more:
#: a neutral density is integrated over a domain that is off by that much.
WALL_ERRORS = 10.0


@method(
    equations={
        "problem": r"-\nabla \cdot (\varepsilon \nabla \phi) = \rho",
        "weak": r"K \phi = \rho, \qquad K = G^\top M_1^{\varepsilon} G, \qquad \rho_a = \int \rho\, \Lambda^0_a\, dV \ \text{ or } \ \sum_m q_m \Lambda^0_a(\mathbf x_m)",
        "modes": r"K_n = \hat m_0(n)\, G_\perp^\top M_1^\perp G_\perp + \hat s(n)\, M_{0, g^{zz}}^\perp, \qquad n = 0, \dots, \lfloor k / 2 \rfloor",
        "wall": r"\phi_{n-1, j} \text{ given by spline interpolation of the wall's values, or } \varepsilon\,\partial_n \phi = 0",
    },
    assumptions=(
        "an axisymmetric (or straight) map and a coefficient of the cross-section only",
        "a natural wall takes a neutral charge and gives the potential of zero mean; a net charge up to $10^{-6}$ of the absolute one, and for a source function 10 times the relative distance of the wall to the circle more, is spread as a uniform background",
        "every rank solves the whole system on the host, from the summed load: the result is the same on every rank",
    ),
    references=(
        "[Remmerswaal, High-order FEEC discretization on 2D and 3D domains with a disk-like coordinate singularity, arXiv:2611.09292 (2026)](https://arxiv.org/abs/2611.09292)",
        "[Holderied and Possanner, J. Comput. Phys. 464, 111329 (2022)](https://doi.org/10.1016/j.jcp.2022.111329)",
    ),
    components=("patchwork.spaces.polar_integrals.PolarIntegrals",),
)
class PolarPoisson:
    r"""The solver of $-\nabla\cdot(\varepsilon\nabla\phi) = \rho$ on `PolarSplines`.

    ``coefficient`` is $\varepsilon$, a positive number or a function of the point $(R, Z)$
    of the cross-section. ``wall`` is a `Dirichlet` value, a number or a function of
    the physical point, or ``Neumann()``, the natural condition. In 2D the measure is
    $dR\,dZ$.

    The factorizations are kept, so further solves with other sources are cheap. There is no
    solver for maps that vary along the third axis.
    """

    def __init__(
        self,
        splines: PolarSplines,
        coefficient: Function = 1.0,
        wall: Dirichlet | Neumann | None = None,
        order: int | None = None,
    ) -> None:
        """Assemble the matrices of the cross-section and factorize every mode."""
        if not splines.map.axisymmetric:
            raise NotImplementedError(
                "the solve goes mode by mode along the third axis: it needs a map that "
                "does not vary along it"
            )
        wall = Dirichlet(0.0) if wall is None else wall
        if not isinstance(wall, Dirichlet | Neumann):
            raise TypeError(
                f"the wall takes a Dirichlet or Neumann condition, got {wall}"
            )
        if isinstance(wall, Neumann) and (
            callable(wall.gradient) or wall.gradient != 0
        ):
            raise NotImplementedError(
                "the wall takes the natural condition, Neumann(0)"
            )
        self.splines = splines
        self.wall = wall
        self.coefficient = coefficient
        self.integrals = PolarIntegrals(splines, order)
        given = self.integrals.at_points(coefficient)
        if not (np.isfinite(given).all() and (given > 0.0).all()):
            raise ValueError("the coefficient must be positive and finite everywhere")
        gradient = self.integrals.plane.gradient()
        stiffness = gradient.T @ self.integrals.plane_edge_mass(coefficient) @ gradient
        self._axial = splines.num_cells[2] if splines.ndim == 3 else 1
        masses, slopes = np.ones(1), np.zeros(1)
        across: Any = 0.0 * stiffness
        if splines.ndim == 3:
            nodes, edges = self.integrals.axial_masses()
            turn = np.roll(np.eye(self._axial), 1, axis=1) - np.eye(self._axial)
            # circulant and symmetric: the first column's transform is the spectrum
            masses = np.fft.rfft(nodes[:, 0]).real
            slopes = np.fft.rfft((turn.T @ edges @ turn)[:, 0]).real
            slopes[0] = 0.0  # the constants, to round-off
            across = self.integrals.plane_mass(coefficient, axial=True)
        size = stiffness.shape[0]
        self._held = isinstance(wall, Dirichlet)
        around = splines.num_cells[1]
        self._modes = []
        for mode, (mass, slope) in enumerate(zip(masses, slopes, strict=True)):
            matrix = sparse.csr_matrix(mass * stiffness + slope * across)
            # with a natural wall one value of the constant mode is held at 0
            free = size
            if self._held:
                free = size - around
            elif mode == 0:
                free = size - 1
            self._modes.append(
                (free, _superlu(matrix[:free, :free]), matrix[:free, free:])
            )

    def _wall_values(self) -> np.ndarray:
        """The coefficients of the last ring, ``(num_angle, axial)``."""
        splines = self.splines
        value = getattr(self.wall, "value", 0.0)
        shape = (splines.num_cells[1], self._axial)
        if not callable(value):
            if not np.isfinite(value):
                raise ValueError(f"the wall's potential must be finite, got {value}")
            return np.full(shape, float(value))
        axes = [
            splines.cell_size[a] * np.arange(shape[a - 1])
            for a in range(1, splines.ndim)
        ]
        angles = [a.ravel() for a in np.meshgrid(*axes, indexing="ij")]
        points = splines.physical_points(np.ones(angles[0].size), *angles)
        given = real_values(np, value(*points))
        given = np.broadcast_to(given, points[0].shape).reshape(shape).copy()
        if not np.isfinite(given).all():
            raise ValueError("the wall's potential must be finite everywhere")
        for axis, nodes in enumerate(axes):
            at, weights = splines._stencil(axis + 1, nodes, False)
            matrix = np.zeros((nodes.size, nodes.size))
            np.add.at(matrix, (np.arange(nodes.size)[:, None], at), weights)
            moved = np.moveaxis(given, axis, 0)
            given = np.moveaxis(np.linalg.solve(matrix, moved), 0, axis)
        return given

    def _balanced(self, load: np.ndarray, sampled: bool) -> np.ndarray:
        """A neutral load for a natural wall, or an error for a charged one.

        ``sampled``: the load is the integral of a source function, off by the mesh's error.
        """
        total = load.sum()
        limit = NEUTRAL
        if sampled:
            angles = np.linspace(0.0, 2.0 * np.pi, 16 * self.splines.num_cells[1])
            vc, vs, _, _ = self.splines.map._circle(angles)
            limit += WALL_ERRORS * np.abs(np.hypot(vc, vs) - 1.0).max()
        if abs(total) > limit * np.abs(load).sum():
            raise ValueError(
                f"a natural wall takes a neutral charge, got a net charge of {total:.6g}: "
                "add a background, or hold the wall at a potential"
            )
        volumes = self.integrals.volumes()
        return load - total * volumes / volumes.sum()

    def solve(self, source: Function | None = None, *, charge: Any = None) -> Any:
        r"""The coefficients of $\phi$ for a source density or a charge on the functions.

        ``source`` is $\rho$, a number or a function of the physical point. ``charge`` is
        the load vector, as `PolarSplines.deposit` gives it (on every rank the whole
        one). A CuPy ``charge`` gives a CuPy potential; the solve runs on the host.
        """
        if (source is None) == (charge is None):
            raise ValueError("give either a source or a charge")
        if source is not None:
            load = self.integrals.load(source)
        else:
            load = np.array(xp.to_numpy(self.splines._checked(charge, 0)))
        if not np.isfinite(load).all():
            raise ValueError("the source or charge is not finite")
        if not self._held:
            load = self._balanced(load, sampled=source is not None)
        rows = np.fft.rfft(load.reshape(-1, self._axial), axis=1)
        potential = np.zeros_like(rows)
        if self._held:
            potential[-self.splines.num_cells[1] :] = np.fft.rfft(
                self._wall_values(), axis=1
            )
        for mode, (free, factor, coupling) in enumerate(self._modes):
            right = rows[:free, mode] - coupling @ potential[free:, mode]
            both = factor.solve(np.stack([right.real, right.imag], axis=1))
            potential[:free, mode] = both[:, 0] + 1j * both[:, 1]
        values = np.fft.irfft(potential, n=self._axial, axis=1).ravel()
        if not self._held:
            volumes = self.integrals.volumes()
            values -= (volumes @ values) / volumes.sum()
        return values if charge is None else xp.get_array_module(charge).asarray(values)

    def __repr__(self) -> str:
        """The space and the condition at the wall."""
        return f"PolarPoisson({self.splines!r}, wall={self.wall!r})"
