#Chatgpt rewrote to use central difference and have no ideal spring length which coerces total path length
import numpy as np
from ..constants import SPRING_CONSTANT, BENDING_CONSTANT, DELTA
def _get_tangents_henkelman_chatgpt(path, energies):
    dminus = path[:, 1:-1] - path[:, :-2]
    dplus = path[:, 2:] - path[:, 1:-1]

    eprev = energies[:-2]
    ecurr = energies[1:-1]
    enext = energies[2:]

    deplus = np.abs(enext - ecurr)
    deminus = np.abs(eprev - ecurr)

    dmax = np.maximum(deplus, deminus)
    dmin = np.minimum(deplus, deminus)

    tau = np.zeros_like(dminus)

    # Monotonically increasing energy
    increasing = (enext > ecurr) & (ecurr > eprev)
    tau[:, increasing] = dplus[:, increasing]

    # Monotonically decreasing energy
    decreasing = (enext < ecurr) & (ecurr < eprev)
    tau[:, decreasing] = dminus[:, decreasing]

    # Energy extrema
    extrema = ~(increasing | decreasing)

    forward_higher = enext > eprev

    tau[:, extrema & forward_higher] = (
        dplus[:, extrema & forward_higher] * dmax[extrema & forward_higher]
        + dminus[:, extrema & forward_higher] * dmin[extrema & forward_higher]
    )

    tau[:, extrema & ~forward_higher] = (
        dplus[:, extrema & ~forward_higher] * dmin[extrema & ~forward_higher]
        + dminus[:, extrema & ~forward_higher] * dmax[extrema & ~forward_higher]
    )

    return tau / np.maximum(
        np.linalg.norm(tau, axis=0, keepdims=True), 1e-12
    )

def gpt_update(path, potential):
    updated = path.copy()

    # Segment displacements and lengths
    displacements = path[:, 1:] - path[:, :-1]
    lengths = np.linalg.norm(displacements, axis=0)

    # Central-difference tangents
    energies = potential(path)
    grads = potential.grad(path[:, 1:-1])
    tangents = _get_tangents_henkelman_chatgpt(path, energies)

    grad_perp = grads - np.sum(
            grads * tangents, axis=0, keepdims=True
        ) * tangents

    spring_force = (
            SPRING_CONSTANT
            * (lengths[1:] - lengths[:-1])
            * tangents
        )

    lap = path[:, :-2] - 2 * path[:, 1:-1] + path[:, 2:]
    # keep only the part perpendicular to the path
    lap_perp = lap - np.sum(lap * tangents, axis=0, keepdims=True) * tangents
    bend_force = BENDING_CONSTANT * lap_perp

    force = -grad_perp + spring_force + bend_force

    # Limit timestep for explicit spring relaxation
    dt = min(DELTA, 0.4 / (SPRING_CONSTANT + 1e-12))

    updated[:, 1:-1] += dt * force

    return updated  

def _reparametrize(path):                      # path: (d, N)
    seg = np.linalg.norm(np.diff(path, axis=1), axis=0)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s /= s[-1]                                # arc length fraction at each point
    alpha = np.linspace(0, 1, path.shape[1])  # where we want the new points
    return np.array([np.interp(alpha, s, row) for row in path])

def string_step(path, potential):
    path = path.copy()

    energies = potential(path)
    grads = potential.grad(path[:, 1:-1])
    tangents = _get_tangents_henkelman_chatgpt(path, energies)
    grad_perp = grads - np.sum(
                grads * tangents, axis=0, keepdims=True
            ) * tangents
    path[:, 1:-1] -= DELTA * grad_perp
    return _reparametrize(path)