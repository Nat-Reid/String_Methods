from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .potentials import Potential


@dataclass(frozen=True, eq=False)
class Landscape:
    """A potential plus the mesh and contour levels used to display it.

    potential : the Potential
    name      : label
    mesh      : (d, n, ..., n) grid of points, e.g. from `tangent_mesh`
    levels    : 1D increasing array of contour levels
    minima    : optional (k, d) array of known minima
    """
    potential: Potential
    name: str
    mesh: np.ndarray
    levels: np.ndarray
    minima: np.ndarray | None = None

    def plot_contour(self, ax):
        """Filled contour plot of a 2D landscape on a matplotlib Axes."""
        Z = self.potential(self.mesh)
        return ax.contourf(*self.mesh, Z, levels=self.levels,
                        cmap="viridis")

    @property
    def mesh_bounds(self):
        """(d, 2) array of [lo, hi] per coordinate, read off a (d, n, ..., n) mesh."""
        flat = self.mesh.reshape(len(self.mesh), -1)
        return np.stack([flat.min(axis=1), flat.max(axis=1)], axis=1)


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------

def _tangent_axis(lo, hi, n, squish):
    """n points uniform in arctan(squish * x): clustered near the center
    for larger squish."""
    return np.tan(np.linspace(np.arctan(lo * squish), np.arctan(hi * squish), n)) / squish


def linear_mesh(bounds, n):
    """bounds: (d, 2) array of [lo, hi] per coordinate. Returns (d, n, ..., n)."""
    return np.array(np.meshgrid(*[np.linspace(lo, hi, n) for lo, hi in bounds]))


def squished_mesh(bounds, n, squish):
    """Like `linear_mesh`, but tangent-spaced. squish is a scalar or length-d."""
    squish = np.broadcast_to(np.asarray(squish, dtype=float), (len(bounds),))
    return np.array(np.meshgrid(*[
        _tangent_axis(lo, hi, n, s) for (lo, hi), s in zip(bounds, squish)
    ]))


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------

def full_range_levels(mesh, potential, n_levels=20):
    """Levels evenly spaced between the min and max of the potential on the mesh."""
    Z = potential(mesh)
    return np.linspace(Z.min(), Z.max(), n_levels)


def trimmed_levels(mesh, potential, n_levels=20, trim=3):
    """Like `full_range_levels`, but ignoring `trim` grid cells on every edge
    so steep outer walls don't dominate the color scale."""
    Z = potential(mesh)
    core = Z[trim:Z.shape[0] - trim, trim:Z.shape[1] - trim]
    return np.linspace(core.min(), core.max(), n_levels)

