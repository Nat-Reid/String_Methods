"""
Potentials and landscapes.

Conventions:
    x_ is an array of shape (d, ...): the first axis indexes coordinates, and
    any trailing axes are batch axes (a single point is (d,), a path is (d, N),
    a meshgrid is (d, ny, nx), ...).

    Potential.__call__ maps (d, ...) -> (...)
    Potential.grad     maps (d, ...) -> (d, ...)

Two layers:
    Potential  - A scalar function and its gradient. Closed under `+` via `Sum` subclass.
    Landscape  - Potential with plotting context: bounds, grid spacing, contour
                 levels, known minima.
"""
from __future__ import annotations

from functools import reduce
from operator import add

import warnings
from dataclasses import InitVar, dataclass, field
from typing import Callable

import numpy as np

_UNARY_DERIVATIVES = {
    np.sin: np.cos,
    np.cos: lambda u: -np.sin(u),
    np.exp: np.exp,
    np.log: lambda u: 1 / u,
    np.sqrt: lambda u: 0.5 / np.sqrt(u),
    np.tanh: lambda u: 1 - np.tanh(u) ** 2,
}

def _expand(v: np.ndarray, ndim: int) -> np.ndarray:
    """Reshape a (d,) or (N,) vector so it broadcasts against an array of
    `ndim` dimensions whose FIRST axis matches it, i.e. (d,) -> (d, 1, ..., 1)."""
    return v[(...,) + (None,) * (ndim - 1)]


@dataclass(frozen=True, eq=False, repr=False)
class Potential:
    """A scalar function on R^dim together with its gradient.

    Parameters
    ----------
    dim : number of coordinates d
    fn : (d, ...) -> (...)
    grad : (d, ...) -> (d, ...)
    check : verify `grad` against central finite differences on construction.
        Failure only emits a warning. Summed potentials (`+`)
        skip the check since its assumed it was run for its summands
    name : label used in `repr` (keyword-only)
    """

    dim: int
    fn: Callable[[np.ndarray], np.ndarray]
    grad: Callable[[np.ndarray], np.ndarray]
    check: InitVar[bool] = True
    name: str = field(default="", kw_only=True)

    POINTS_PER_DIM = 3

    def __post_init__(self, check: bool):
        if check:
            self.check_gradient(n_points=self.POINTS_PER_DIM * self.dim)

    def __call__(self, x_: np.ndarray) -> np.ndarray:
        return self.fn(x_)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"

    def __add__(self, other):
        if not isinstance(other, Potential):
            return NotImplemented
        return Sum(self, other)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if (
            method != "__call__"
            or kwargs
            or len(inputs) != 1
            or ufunc not in _UNARY_DERIVATIVES
        ):
            return NotImplemented  # numpy turns this into a TypeError
        df = _UNARY_DERIVATIVES[ufunc]
        return Potential(
            self.dim,
            lambda x: ufunc(self.fn(x)),
            lambda x: df(self.fn(x)) * self.grad(x),  # (...) * (d, ...)
            check=False,
            name=f"{ufunc.__name__}({self.name})",
        )

    def check_gradient(
        self,
        n_points: int | None = None,
        h: float = 1e-6,
        rtol: float = 1e-4,
        seed: int = 0,
    ) -> float:
        """Compare `grad` to central finite differences at random points
        (standard normal, seeded). Warns, never raises, on failure.

        Error at each point is |g_analytic - g_fd| / max(1, |g_analytic|, |g_fd|),
        which behaves like a relative error for large gradients and an
        absolute one near critical points. Returns the max error.
        """
        n = n_points if n_points is not None else 3 * self.dim
        x = np.random.default_rng(seed).standard_normal((self.dim, n))

        analytic = np.asarray(self.grad(x))
        if analytic.shape != x.shape:
            warnings.warn(
                f"Potential gradient has shape {analytic.shape}, expected {x.shape}.",
                stacklevel=3,
            )
            return float("inf")

        fd = np.empty_like(x)
        for i in range(self.dim):
            step = np.zeros((self.dim, 1))
            step[i] = h
            fd[i] = (self.fn(x + step) - self.fn(x - step)) / (2 * h)

        diff = np.linalg.norm(analytic - fd, axis=0)
        scale = np.maximum(
            1.0,
            np.maximum(np.linalg.norm(analytic, axis=0), np.linalg.norm(fd, axis=0)),
        )
        worst = float(np.max(diff / scale))

        if not worst <= rtol:  # also catches NaN
            warnings.warn(
                f"Gradient check failed: max error {worst:.3e} > {rtol:.1e} "
                f"(central differences, h={h:g}, {n} points). "
                "The analytic gradient may not match the energy function.",
                stacklevel=3,
            )
        return worst


class Sum(Potential):
    """The sum of one or more potentials of the same dimension.

    `Sum(a, b, c)` and `a + b + c` are equivalent. Nested sums are flattened,
    so `terms` always holds the non-Sum leaves in order. The gradient check is
    skipped: it is assumed to have been run on each term.
    """

    terms: tuple[Potential, ...]

    def __init__(self, *terms: Potential):
        if not terms:
            raise ValueError("Sum needs at least one term.")
        for t in terms:
            if not isinstance(t, Potential):
                raise TypeError(f"Can only sum Potentials, got {type(t).__name__}.")

        flat = tuple(
            leaf for t in terms for leaf in (t.terms if isinstance(t, Sum) else (t,))
        )
        dims = sorted({t.dim for t in flat})
        if len(dims) > 1:
            raise ValueError(
                f"Cannot add potentials of different dimension (got {dims})."
            )

        def fn(x):
            return reduce(add, (t(x) for t in flat))

        def grad(x):
            return reduce(add, (t.grad(x) for t in flat))

        super().__init__(
            dims[0],
            fn,
            grad,
            check=False,
        )
        object.__setattr__(self, "terms", flat)

    def __repr__(self) -> str:
        return f"Sum({', '.join(repr(t) for t in self.terms)})"


# ---------------------------------------------------------------------------
# Presets (building blocks, composed with +)
# ---------------------------------------------------------------------------


def double_well(shift, stretch, softmin_scale: float = 9.0, order=2, **kwargs) -> Potential:
    """Soft minimum of two anisotropic paraboloids centered at +shift and -shift.

        V(x) = softmin( sum_i stretch_i (x_i - shift_i)^2,
                        sum_i stretch_i (x_i + shift_i)^2 )

    shift, stretch : arrays of shape (d,). The two minima are colinear with
    the origin at +-shift. Extra kwargs go to Potential (e.g. check=False,
    name=...).
    """
    shift = np.asarray(shift, dtype=float)
    stretch = np.asarray(stretch, dtype=float)
    if shift.ndim != 1 or shift.shape != stretch.shape:
        raise ValueError(
            f"shift and stretch must be 1D arrays of the same length, "
            f"got shapes {shift.shape} and {stretch.shape}."
        )
    if softmin_scale <= 0:
        raise ValueError("softmin_scale must be positive.")
    s = softmin_scale

    def parts(x):
        sh = _expand(shift, x.ndim)
        st = _expand(stretch, x.ndim)
        da, db = x - sh, x + sh
        a = np.sum(st * da**order, axis=0)
        b = np.sum(st * db**order, axis=0)
        return a, b, order * st * da**(order-1), order * st * db**(order-1)

    def fn(x):
        a, b, _, _ = parts(x)
        return -np.logaddexp(-s * a, -s * b) / s  # stable softmin

    def grad(x):
        a, b, ga, gb = parts(x)
        wa = np.exp(-s * a - np.logaddexp(-s * a, -s * b))  # softmax weights
        return wa * ga + (1 - wa) * gb

    kwargs.setdefault("name", "double-well")
    return Potential(len(shift), fn, grad, **kwargs)


def sinusoids(amplitudes, frequencies, phases, **kwargs) -> Potential:
    """Sum of plane waves: V(x) = sum_n a_n sin(w_n . x + p_n).

    amplitudes : (N,)    frequencies : (N, d)    phases : (N,)
    Extra kwargs go to Potential (e.g. check=False, name=...).
    """
    amplitudes = np.asarray(amplitudes, dtype=float)
    frequencies = np.asarray(frequencies, dtype=float)
    phases = np.asarray(phases, dtype=float)
    if frequencies.ndim != 2:
        raise ValueError(
            f"frequencies must have shape (N, d), got {frequencies.shape}."
        )
    n = frequencies.shape[0]
    if amplitudes.shape != (n,) or phases.shape != (n,):
        raise ValueError(
            f"amplitudes and phases must have shape ({n},), "
            f"got {amplitudes.shape} and {phases.shape}."
        )

    def angles(x):
        return np.einsum("nd,d...->n...", frequencies, x)

    def fn(x):
        ang = angles(x)
        amps = _expand(amplitudes, ang.ndim)
        phs = _expand(phases, ang.ndim)
        return np.sum(amps * np.sin(ang + phs), axis=0)

    def grad(x):
        ang = angles(x)
        amps = _expand(amplitudes, ang.ndim)
        phs = _expand(phases, ang.ndim)
        weights = amps * np.cos(ang + phs)  # (N, ...)
        return np.einsum("n...,nd->d...", weights, frequencies)

    kwargs.setdefault("name", "sinusoids")
    return Potential(frequencies.shape[1], fn, grad, **kwargs)

def isq_singularity(point, scale=1, **kwargs) -> Potential:
    """Inverse-square singularity at `point`: V(x) = |x - p|^-2.
 
    point : array of shape (d,). V is +inf at x = p (and the gradient is NaN
    there); numpy will emit divide-by-zero warnings if you evaluate it exactly
    at the point. Extra kwargs go to Potential (e.g. check=False, name=...).

    scale: a space scaling factor. Higher scale gives sharper singularity
    """
    point = np.asarray(point, dtype=float)
    if point.ndim != 1:
        raise ValueError(f"point must be a 1D array (point in R^d), got shape {point.shape}.")
 
    def offset_and_r2(x):
        d = x - _expand(point, x.ndim)
        return scale * d, np.sum((scale * d)**2, axis=0)
 
    def fn(x):
        _, r2 = offset_and_r2(x)
        return 1.0 / r2
 
    def grad(x):
        d, r2 = offset_and_r2(x)
        return -2.0 * scale * d / r2**2                 # grad |r|^-2 = -2 r / |r|^4
 
    kwargs.setdefault("name", "singularity")
    return Potential(len(point), fn, grad, **kwargs)