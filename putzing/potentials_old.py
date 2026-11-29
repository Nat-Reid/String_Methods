import numpy as np
"""
Conventions:
x_ is a vector in R^d, or a meshgrid of said vectors
"""
DIMENSION = 2
WELL_SHIFT = np.array([0.75, 1.5])
WELL_STRETCH = np.array([2, 0.4])


N_WAVES = 8

NOISE_AMPLITUDES = np.full(N_WAVES, 0.15)
NOISE_FREQUENCIES = np.random.default_rng(43).normal(
    2, 5, (N_WAVES, DIMENSION)
)
NOISE_PHASES = np.random.default_rng(43).uniform(
    0, 2*np.pi, N_WAVES
)


s = WELL_SHIFT
s_perp = np.array([-s[1], s[0]])          # perpendicular to s
num_peaks = 1

BUMP_AMPLITUDE = np.array([0.5, 0.2])     # two waves of A/2 each, so total depth is A = 2
BUMP_FREQUENCY = np.array([
    num_peaks*np.pi * s / (s @ s),                # w1: w1·s = 2π
    num_peaks*np.pi * s_perp / np.linalg.norm(s), # w2: w2·s = 0
])                                        # shape (2, d)
BUMP_PHASE = np.array([-np.pi/2, -np.pi/2])

def real_softmin(a,b, scale=9):
    assert scale > 0
    exp = np.exp(-scale*a) + np.exp(-scale*b)
    return -np.log(exp)/scale

def grad_real_softmin(a,b, scale=9):
    ea = np.exp(-scale*a)
    eb = np.exp(-scale*b)
    denom = ea + eb
    return np.array([ea/denom, eb/denom])

def paraboloid(x_, shift, stretch):
    # import pdb; pdb.set_trace()

    shifted = x_ - shift
    return np.vecdot(stretch, shifted**2,axis=0) # type: ignore

def grad_paraboloid(x_, shift, stretch):
    return 2*(x_ - shift) * stretch

# for proper broadcasting for all shapes of inputs (points, paths, meshgrids)
def expand_dims(x, n):
    return x[(...,) + (None,)*(n-1)]

def sinusoidal_potential(x_, amplitudes, frequencies, phases):
    # x_: (d, ...), frequencies: (N, d)  ->  angles: (N, ...)
    angles = np.einsum('nd,d...->n...', frequencies, x_)

    amps = expand_dims(amplitudes, angles.ndim)
    phs = expand_dims(phases, angles.ndim)

    return np.sum(amps * np.sin(angles + phs), axis=0)   # shape (...)


def grad_sinusoidal_potential(x_, amplitudes, frequencies, phases):
    angles = np.einsum('nd,d...->n...', frequencies, x_)

    amps = expand_dims(amplitudes, angles.ndim)
    phs = expand_dims(phases, angles.ndim)

    weights = amps * np.cos(angles + phs)                # (N, ...)

    # d/dx_k of a*sin(w·x + p) = a*cos(w·x + p) * w_k
    return np.einsum('n...,nd->d...', weights, frequencies)   # (d, ...)

def potential(x_, noisy=False, bumpy=True):
    shift = expand_dims(WELL_SHIFT, x_.ndim)
    stretch = expand_dims(WELL_STRETCH, x_.ndim)

    l_para = paraboloid(x_, shift, stretch)
    r_para = paraboloid(x_, -shift, stretch)

    if noisy:
        return real_softmin(l_para, r_para) + sinusoidal_potential(
            x_, NOISE_AMPLITUDES, NOISE_FREQUENCIES, NOISE_PHASES
        )

    if bumpy:
        return real_softmin(l_para, r_para) + sinusoidal_potential(
            x_, BUMP_AMPLITUDE, BUMP_FREQUENCY, BUMP_PHASE
        )
    return real_softmin(l_para,r_para)

def grad_potential(x_, noisy=False, bumpy=True):
    shift = expand_dims(WELL_SHIFT, x_.ndim)
    stretch = expand_dims(WELL_STRETCH, x_.ndim)

    l_para = paraboloid(x_, shift, stretch)
    r_para = paraboloid(x_, -shift, stretch)

    weights = grad_real_softmin(l_para, r_para)

    grads = np.array([
        grad_paraboloid(x_, shift, stretch),
        grad_paraboloid(x_, -shift, stretch)
    ])

    if noisy:
        return (
            np.vecdot(weights, grads, axis=0) # type: ignore
            + grad_sinusoidal_potential(
                x_, NOISE_AMPLITUDES, NOISE_FREQUENCIES, NOISE_PHASES
            )
        )
    
    if bumpy:
            return (
                np.vecdot(weights, grads, axis=0) # type: ignore
                + grad_sinusoidal_potential(
                    x_, BUMP_AMPLITUDE, BUMP_FREQUENCY, BUMP_PHASE
                )
            )
    return np.vecdot(weights, grads, axis=0) # type: ignore


# trapezoid integral
def total_path_energy(path, E):
    ds = np.linalg.vector_norm(path[:,1:] - path[:,:-1],axis=0)
    return np.dot(ds, (E[1:] + E[:-1])/2)