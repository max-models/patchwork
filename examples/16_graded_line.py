"""A line graded towards a wall

Deposit charge and current on a 1D line whose cells grow away from the wall, with the line kernels.

`LineGrid.from_nodes` takes any sorted nodes, here cells that grow by 5 % each from the
wall at $x = 0$, and builds a table that finds the cell of a marker at the same cost on any
line. The kernels take the arrays of their uniform counterparts, then ``line.geometry``. The
charge on a node divided by the width around it is a density, so the profile of the markers
comes out right on cells of very different widths. `deposit_paths_line_1d` deposits the
current of moving markers: what flows into a node less what flows out is the change of its
charge, to round-off.
"""

import matplotlib.pyplot as plt
import numpy as np
import plasma_plots  # noqa: F401  (registers the .plasma accessor)
import xarray as xr

from patchwork import LineGrid
from patchwork.kernels.deposit_paths_line_1d import kernel as deposit_paths_line_1d
from patchwork.kernels.scatter_line_1d import kernel as scatter_line_1d

widths = 1.05 ** np.arange(80)
nodes = np.concatenate([[0.0], np.cumsum(widths)]) / widths.sum()
line = LineGrid.from_nodes(nodes)
print(
    f"{line.num_cells} cells from {np.diff(nodes)[0]:.1e} to {np.diff(nodes)[-1]:.1e}"
)

# markers with the density 1 - exp(-x / 0.05), by rejection
rng = np.random.default_rng(16)
x = rng.random(400_000)
x = x[rng.random(x.size) < 1.0 - np.exp(-x / 0.05)]
charges = np.full(x.size, 1.0 / 400_000)


def charge_at(positions):
    """The charge of the markers on every node."""
    charge = np.zeros(line.num_nodes)
    scatter_line_1d(positions, charges, charge, *line.geometry)
    return charge


# half of the cell on either side of a node
volumes = np.gradient(nodes) * np.r_[0.5, np.ones(nodes.size - 2), 0.5]
density = charge_at(x) / volumes

end = x + rng.normal(0.0, 0.02, x.size)  # paths past the wall stop at the wall
current = np.zeros((line.num_nodes, 1))
deposit_paths_line_1d(
    x.reshape(1, -1), end.reshape(1, -1), charges, current, *line.geometry
)
inflow = -np.diff(current[:, 0], prepend=0.0)
error = np.abs(inflow - (charge_at(end) - charge_at(x))).max()
print(f"largest error of the continuity equation: {error:.1e}")

fig, ax = plt.subplots()
for values, name in [
    (density, "markers on the line"),
    (1.0 - np.exp(-nodes / 0.05), "their density"),
]:
    xr.DataArray(
        values, dims="x", coords={"x": nodes}, name="density", attrs={"long_name": name}
    ).plasma.plot.lineout(x="x", ax=ax)
    ax.lines[-1].set_label(name)
ax.lines[0].set(marker=".", linestyle="none")
ax.set(xlabel="$x$", ylabel="density", title="small cells at the wall")
ax.legend(frameon=False)
plt.show()
