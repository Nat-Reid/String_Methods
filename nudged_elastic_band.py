import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as anim
from modules.potentials import Potential, double_well, sinusoids, isq_singularity
from modules.landscape import Landscape, squished_mesh, trimmed_levels
from modules import constants as cnst

from modules.path_minimizers import gpt_update, string_step
from modules.euler_mauryama import langevin_integrate, make_ball_state, transition_paths

FRAMES = 500
FPS = 50

DIMENSION = 2

DIMENSION = 2

WELL_SHIFT = np.array([1, 1.5])
WELL_STRETCH = np.array([2, 0.4])

N_WAVES = 8

NOISE_AMPLITUDES = np.random.default_rng(43).uniform(0,0.3,N_WAVES)
NOISE_FREQUENCIES = np.random.default_rng(43).normal(
    2, 5, (N_WAVES, DIMENSION)
)
NOISE_PHASES = np.random.default_rng(43).uniform(
    0, 2*np.pi, N_WAVES
)

V = double_well(cnst.WELL_SHIFT, cnst.WELL_STRETCH, order=2) + sinusoids(cnst.NOISE_AMPLITUDES, cnst.NOISE_FREQUENCIES, cnst.NOISE_PHASES)
singularity = isq_singularity(np.array([-0.2,0.4]),scale=3) # + isq_singularity(np.array([0.1,-0.1]),scale=3)

bounds = np.array([[-3,3],[-3,3]])

mesh = squished_mesh(bounds, n=50, squish=(2, 1.5))
levels = trimmed_levels(mesh, V, n_levels=50, trim=3)

V += singularity

landscape = Landscape(V, 'bumpy double well', mesh, levels)

"""
NEB method forward euler as discrete and naive as it gets
"""
from scipy.interpolate import BarycentricInterpolator as Lagrange

from scipy.optimize import minimize

start = minimize(V,-WELL_SHIFT,jac=V.grad,method="BFGS").x
end = minimize(V,WELL_SHIFT,jac=V.grad,method="BFGS").x

X_PTS = np.linspace(start[0], end[0], 101)
# swoop down then up to other point
down_swoop = Lagrange([start[0],0 , end[0]],[start[1],start[1]*1.2, end[1]])
up_swoop = Lagrange([start[0],0 , end[0]],[start[1],end[1]*1.2, end[1]])
Y_PTS_DOWN = down_swoop(X_PTS)
Y_PTS_UP = up_swoop(X_PTS)
INITIAL_PATH_DOWN = np.array([X_PTS,Y_PTS_DOWN])
INITIAL_PATH_UP = np.array([X_PTS,Y_PTS_UP])
INITIAL_PATH = np.linspace(start,end, 101).T

"""
langevin paths
"""

B_state = make_ball_state(WELL_SHIFT, 0.3)

x_0 = np.tile(-WELL_SHIFT,(2,1)).T
print(x_0)
langevin_transition_paths, transitioned = transition_paths(x_0, V,1, 10000, B_state, 0.2)
print(langevin_transition_paths.shape)

# landscape.plot_contour(ax)
# ax.plot(paths[:,0],paths[:,1])
# plt.show()
"""
animation (From ChatGPT)
"""

def animate_neb(paths=None, frames=FRAMES, interval=1000//FPS, minimizer = gpt_update, filename = None):
    if paths is None:
        paths = [INITIAL_PATH]
    elif isinstance(paths, np.ndarray) and paths.ndim == 2:
        paths = [paths]                      # allow a single (d, N) array too

    fig, (ax, ax_zoom) = plt.subplots(
        1, 2, figsize=(12, 5),
        gridspec_kw={'width_ratios': [2, 1]}
    )

    landscape.plot_contour(ax)
    landscape.plot_contour(ax_zoom)
    ax.plot(langevin_transition_paths[:,0],langevin_transition_paths[:,1])


    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)

    ax_zoom.set_aspect("equal")
    ax_zoom.set_xlim(-1.25, -0.25)
    ax_zoom.set_ylim(-1.6, -0.6)
    num_zoom_points = 40

    # One set of artists per path, each in its own color
    colors = plt.cm.tab10(np.arange(len(paths)) % 10)
    lines, balls, lines_zoom, balls_zoom = [], [], [], []
    for c in colors:
        line, = ax.plot([], [], color=c, lw=1.5)
        lines.append(line)
        balls.append(ax.scatter([], [], s=35, color=c, zorder=3))

        line_z, = ax_zoom.plot([], [], color=c, lw=1.5)
        lines_zoom.append(line_z)
        balls_zoom.append(ax_zoom.scatter([], [], s=35, color=c, zorder=3))

    # Animation state: independent copies so the caller's arrays aren't touched
    current_paths = [p.copy() for p in paths]

    def draw():
        for i, p in enumerate(current_paths):
            lines[i].set_data(p[0], p[1])
            balls[i].set_offsets(p.T)
            lines_zoom[i].set_data(p[0, :num_zoom_points], p[1, :num_zoom_points])
            balls_zoom[i].set_offsets(p[:, :num_zoom_points].T)
        return (*lines, *balls, *lines_zoom, *balls_zoom)

    def init():
        return draw()

    def animate(frame):
        for i in range(len(current_paths)):
            current_paths[i] = minimizer(current_paths[i], V)
        return draw()

    animation = anim.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=frames,
        interval=interval,
        blit=True,
        repeat=False
    )

    if filename:
        writer = anim.FFMpegWriter(fps=1000//interval)
        animation.save(filename, writer=writer)

    plt.show()
    return animation

# ani = animate_neb([INITIAL_PATH_DOWN,INITIAL_PATH,INITIAL_PATH_UP])
if __name__ == "__main__":
    filename = sys.argv[1] if len(sys.argv) > 1 else None
    ani1 = animate_neb([INITIAL_PATH_DOWN,INITIAL_PATH,INITIAL_PATH_UP], minimizer=string_step, filename=filename)
        

