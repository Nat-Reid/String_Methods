import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as anim
from matplotlib.animation import FFMpegWriter

from .potentials_old import potential, grad_potential, total_path_energy

DIMENSION = 2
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
"""
for plotting the countour for each frame
"""
def make_spacing(squish, bot=-1, top=1):
    spaced = np.tan(np.linspace(np.arctan(bot*squish),np.arctan(top*squish),50))/squish
    return spaced 

def plot_contour(ax):
    XSquish = 2
    YSquish = 1.5
    l_bnd = 3
    Xspaced = make_spacing(XSquish,-3,3)
    Yspaced = make_spacing(YSquish,-3,3)
    grid = np.array(np.meshgrid(Xspaced,Yspaced))
    Z = potential(grid,noisy=True,bumpy=False)
    levels = np.linspace(np.min(Z[l_bnd:-l_bnd,l_bnd:-l_bnd]),np.max(Z[l_bnd:-l_bnd,l_bnd:-l_bnd]),20,endpoint=True)

    ax.contourf(*grid, Z, levels=levels, cmap="viridis")

"""
NEB method forward euler as discrete and naive as it gets
"""

# INITIAL_PATH = np.array([np.linspace(-0.75, 0.75, 101),np.linspace(-1.5, 1.5, 101)]).reshape(DIMENSION,101)
X_PTS = np.linspace(-0.75, 0.75, 101)
Y_PTS = 1.25*(X_PTS+0.75)**2 - 1.5
INITIAL_PATH = np.array([X_PTS,Y_PTS])

DELTA = 0.01
SPRING_LENGTH = np.sqrt((0.02**2)*DIMENSION)*1.2 #allow for stretching of path
SPRING_CONSTANT = 100
SPRING_BENDING_ENERGY = 0

THETA_MIN = np.pi/2 # maximum path kink angle beofre bending energy correction kicks in

def update(path,spring_constant, delta):
    updated = path.copy()
    #flow down gradient except for endpoints
    updated[:,1:-1] = updated[:,1:-1] - grad_potential(updated[:,1:-1],noisy=True,bumpy=False)*delta

    #calculate displacement vectors between adjacent points
    displacements = updated[:,1:] - updated[:,:-1]
    lengths = np.sqrt(sum(displacements**2))
    forces = -spring_constant*(np.sqrt(sum(displacements**2))-SPRING_LENGTH)
    #normalize force direction vectors
    directions = displacements / np.linalg.norm(displacements, axis=0, keepdims=True)
    # corrective force of each spring is applying
    forces = forces * directions
    #apply average of both spring forces on each middle ponit
    updated[:,1:-1] = updated[:,1:-1] + delta*(forces[:,:-1] - forces[:,1:])/2
    return updated

"""
animation (From ChatGPT)
"""

#Chatgpt rewrote to use central difference and have no ideal spring length which coerces total path length
def get_tangents(path, energies):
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

def turning_angles(path):
    d = path[:, 1:] - path[:, :-1]
    t = d / np.maximum(np.linalg.norm(d, axis=0, keepdims=True), 1e-12)
    cos = np.sum(t[:, :-1] * t[:, 1:], axis=0)        # (N-2,)
    return np.arccos(np.clip(cos, -1, 1)) 

def bend_gate(path, theta0):
    theta = turning_angles(path)
    return np.clip((theta - theta0) / theta0, 0, 1)

def gpt_update(path,spring_constant, delta, k_bend):
    updated = path.copy()

    # Segment displacements and lengths
    displacements = path[:, 1:] - path[:, :-1]
    lengths = np.linalg.norm(displacements, axis=0)

    # Central-difference tangents
    energies = potential(path,noisy=True,bumpy=False)
    grads = grad_potential(path[:, 1:-1],noisy=True,bumpy=False)
    chord = path[:, 2:] - path[:, :-2]
    tangents = chord / np.maximum(np.linalg.norm(chord, axis=0, keepdims=True), 1e-12)

    grad_perp = grads - np.sum(
            grads * tangents, axis=0, keepdims=True
        ) * tangents

    spring_force = (
            spring_constant
            * (lengths[1:] - lengths[:-1])
            * tangents
        )

    # --- bending force ---
    # discrete Laplacian: points toward the midpoint of the two neighbors
    lap = path[:, :-2] - 2 * path[:, 1:-1] + path[:, 2:]
    # keep only the part perpendicular to the path
    lap_perp = lap - np.sum(lap * tangents, axis=0, keepdims=True) * tangents
    bend_force = k_bend * lap_perp

    eps = 0.01
    theta = turning_angles(path)
    theta0 = max(THETA_MIN, 5 * np.median(theta))
    gate = bend_gate(path,theta0)
    force = -grad_perp + spring_force + bend_force * gate

    # explicit stability: the Laplacian's stiffest mode has eigenvalue ~4*k_bend
    dt = min(delta, 0.4 / (spring_constant + 4 * k_bend + 1e-12))

    # force = -grad_perp + spring_force

    # # Limit timestep for explicit spring relaxation
    # dt = min(delta, 0.4 / (spring_constant + 1e-12))

    updated[:, 1:-1] += dt * force

    return updated, total_path_energy(path, energies)

def animate_neb(filename=None,path=INITIAL_PATH, frames=2000, interval=20):
    fig, (ax, ax_zoom) = plt.subplots(
        1, 2, figsize=(12, 5),
        gridspec_kw={'width_ratios': [2, 1]}
    )

    plot_contour(ax)

    # Full plot
    line, = ax.plot([], [], color="white", lw=1.5)
    balls = ax.scatter([], [], s=35, color="red", zorder=3)

    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)

    # Running energy readout (top right of the first plot, in axes coordinates)
    energy_text = ax.text(
        0.98, 0.98, "",
        transform=ax.transAxes,
        ha="right", va="top",
        color="white", fontsize=11, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.6, edgecolor="none"),
        zorder=5
    )

    plot_contour(ax_zoom)

    # Zoomed plot (same data, separate artists)
    line_zoom, = ax_zoom.plot([], [], color="white", lw=1.5)
    balls_zoom = ax_zoom.scatter([], [], s=35, color="red", zorder=3)

    ax_zoom.set_aspect("equal")
    ax_zoom.set_xlim(-1.25, -0.25)
    ax_zoom.set_ylim(-1.6, -0.6)
    num_zoom_points = 40

    # Animation state
    current_path = path.copy()
    spring_constant = SPRING_CONSTANT
    k_bend = SPRING_BENDING_ENERGY
    energy = 0

    delta = DELTA

    def init():
        nonlocal current_path, spring_constant, delta, k_bend, energy

        line.set_data(current_path[:, 0], current_path[:, 1])
        balls.set_offsets(current_path)

        line_zoom.set_data(
            current_path[:num_zoom_points, 0],
            current_path[:num_zoom_points, 1]
        )
        balls_zoom.set_offsets(current_path[:num_zoom_points])
        energy_text.set_text("Energy: --")

        return line, balls, line_zoom, balls_zoom, energy_text

    def animate(frame):
        nonlocal current_path
        nonlocal spring_constant
        nonlocal delta
        nonlocal k_bend
        nonlocal energy
        
        # spring_constant *= 1.01
        # delta /= 1.01
        current_path, energy = gpt_update(current_path,spring_constant, delta, k_bend)

        line.set_data(current_path[0], current_path[1])
        balls.set_offsets(current_path.T)
        line_zoom.set_data(current_path[0,:num_zoom_points], current_path[1,:num_zoom_points])
        balls_zoom.set_offsets(current_path[:,:num_zoom_points].T)

        energy_text.set_text(f"Energy: {energy:.4f}")

        return line, balls, line_zoom, balls_zoom, energy_text

    animation = anim.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=frames,
        interval=interval,
        blit=True,
        repeat=False
    )

    writer = FFMpegWriter(fps=1000//interval)
    if filename:
        animation.save(filename, writer=writer)
    plt.show()
    return animation


if __name__ == '__main__':
    print(sys.argv)
    filename = sys.argv[1] if len(sys.argv) > 1 else None
    animate_neb(filename)

# print(INITIAL_PATH)