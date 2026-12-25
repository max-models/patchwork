"""A field on faces

Put a magnetic field on the faces of a graded grid without divergence, from its vector potential.

`FaceField.from_vector_potential` takes the vector potential $\\mathbf A$ as a function and the
nodes of every axis. The circulation of $\\mathbf A$ around a face is the flux through it, and
the fluxes out of a cell cancel edge by edge, so the discrete divergence is round-off. The same
field tabulated on the nodes and interpolated linearly between them has a divergence, which
acts on the markers of a particle code like magnetic charges. The field here is that of two
small magnets below the grid, a north and a south pole up, as two magnetic dipoles.
"""

import matplotlib.pyplot as plt
import numpy as np
import plasma_plots  # noqa: F401  (registers the .plasma accessor)
import xarray as xr

from patchwork import FaceField

magnets = [((-0.5, 0.0, -0.4), 1.0), ((0.5, 0.0, -0.4), -1.0)]  # place, moment along z


def vector_potential(points):
    """A of the dipoles, m x r / r^3."""
    total = np.zeros_like(points)
    for place, moment in magnets:
        x, y, z = points - np.array(place)[:, None]
        total += moment * np.stack([-y, x, 0.0 * z]) / (x**2 + y**2 + z**2) ** 1.5
    return total


def magnetic_field(points):
    """B of the dipoles, 3 (m . r) r / r^5 - m / r^3."""
    total = np.zeros_like(points)
    for place, moment in magnets:
        r = points - np.array(place)[:, None]
        distance = np.sqrt((r**2).sum(axis=0))
        total += moment * 3.0 * r[2] * r / distance**5
        total[2] -= moment / distance**3
    return total


# cells that grow away from the magnets
x = np.linspace(-1.0, 1.0, 41)
y = np.linspace(-0.8, 0.8, 33)
z = np.concatenate([[0.0], np.cumsum(0.02 * 1.08 ** np.arange(20))])
field = FaceField.from_vector_potential(vector_potential, (x, y, z))

# the flux of the interpolated table through a face is the mean of its four corners
corners = np.stack([c.ravel() for c in np.meshgrid(x, y, z, indexing="ij")])
table = np.moveaxis(magnetic_field(corners).reshape(3, x.size, y.size, z.size), 0, -1)
means = np.zeros_like(table)
means[:, :-1, :-1, 0] = 0.25 * sum(
    table[:, j : j + y.size - 1, k : k + z.size - 1, 0] for j in (0, 1) for k in (0, 1)
)
means[:-1, :, :-1, 1] = 0.25 * sum(
    table[i : i + x.size - 1, :, k : k + z.size - 1, 1] for i in (0, 1) for k in (0, 1)
)
means[:-1, :-1, :, 2] = 0.25 * sum(
    table[i : i + x.size - 1, j : j + y.size - 1, :, 2] for i in (0, 1) for j in (0, 1)
)
interpolated = FaceField(means, field.lines)
for name, b in [("interpolated table", interpolated), ("faces", field)]:
    print(f"largest divergence, {name}: {np.abs(b.divergence()).max():.1e}")

height = 0.5 * (z[:-1] + z[1:])
fig, ax = plt.subplots()
for b, name in [(interpolated, "interpolated table"), (field, "faces from A")]:
    xr.DataArray(
        np.abs(b.divergence()).max(axis=(0, 1)),
        dims="z",
        coords={"z": height},
        name="divergence",
        attrs={"long_name": name},
    ).plasma.plot.lineout(x="z", ax=ax)
    ax.lines[-1].set_label(name)
ax.set(xlabel="$z$", ylabel=r"largest $|\nabla \cdot \mathbf{B}|$", yscale="log")
ax.set_title("divergence at every height")
ax.legend(frameon=False)

fig, ax = plt.subplots()
centres = field.centres(2)
middle = y.size // 2
xr.DataArray(
    field.component(2)[:, middle, :],
    dims=("x", "z"),
    coords={"x": centres[0], "z": centres[2]},
    name="B_z",
    attrs={"long_name": "$B_z$ on the faces"},
).plasma.plot.slice(x="x", y="z", ax=ax)
ax.set(xlabel="$x$", ylabel="$z$", title="field above the magnets")
plt.show()
