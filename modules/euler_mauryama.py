import numpy as np
from .potentials import Potential, _expand

rng = np.random.default_rng(45)

def _step(x_, potential: Potential, temp, dt = 0.001):
    dW_t = np.sqrt(2 * temp * dt) * rng.standard_normal(x_.shape)
    drift = -dt * potential.grad(x_)
    return x_ + drift + dW_t

def langevin_integrate(x_0, potential, temp, iterations):
    x_ = x_0.copy()
    paths = np.zeros((iterations,) + x_0.shape)
    for it in range(iterations):
        paths[it] = x_
        x_ = _step(x_, potential, temp)
    return paths

# def transition_paths(x_0, potential, temp, max_iterations, B_state, reset_radius):
#     x_ = x_0.copy()
#     paths = np.zeros((max_iterations,) + x_0.shape)
#     transitioned = np.zeros(x_.shape[1])
#     reset_indices = np.zeros(x_.shape[1])
#     it = 0
#     while not all(transitioned):
#         paths[it % max_iterations] = x_
#         x_[:, not transitioned] = _step(x_[:, not transitioned], potential, temp)
#         # all x_ which 
#         transitioned[not transitioned] = B_state(x_[:, not transitioned])
#         #TODO: Make this make sense and reset whenever x_ is within the reset radius of x_0, but the previous it wasn't.
#     #TODO: Shifft paths by reset_indices so they all start at 0

def make_ball_state(center, radius):
    center = np.asarray(center, dtype=float)

    def state(x):
        c = _expand(center, x.ndim)   # (d,) -> (d, 1, ..., 1)
        return np.linalg.norm(x - c, axis=0) < radius
    return state


def transition_paths(x_0, potential, temp, max_iterations, B_state, reset_radius, dt=0.001):
    x_ = x_0.copy()
    DIM, N = x_.shape

    paths = np.zeros((max_iterations,) + x_.shape)
    paths[0] = x_
    t = np.zeros(N, dtype=int)                  # steps since last reset
    transitioned = np.zeros(N, dtype=bool)      # frozen in B (permanent)

    while True:
        writing = t < max_iterations - 1        # buffer not yet full
        if not writing.any():
            break
        moving = writing & ~transitioned        # writing AND not in B

        # advance only the walkers not in B; the rest keep their position
        m = np.flatnonzero(moving)
        if m.size:
            x_[:, m] = _step(x_[:, m], potential, temp, dt)

        # every writing walker records its current position (B walkers: static)
        w = np.flatnonzero(writing)
        t[w] += 1
        paths[t[w], :, w] = x_[:, w].T

        # freshly arrived in B: freeze from now on
        if m.size:
            transitioned[m] |= B_state(x_[:, m])

        # still-moving walkers that returned to A: restart their path here
        in_A = moving & ~transitioned & (np.linalg.norm(x_ - x_0, axis=0) < reset_radius)
        t[in_A] = 0
        paths[0, :, in_A] = x_[:, in_A].T

    return paths, transitioned

