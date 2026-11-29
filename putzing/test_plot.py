import numpy as np
import matplotlib.pyplot as plt

from .potentials_old import potential, grad_potential

#### Plotting ####
def make_spacing(squish, bot=-1, top=1):
    spaced = np.tan(np.linspace(np.arctan(bot*squish),np.arctan(top*squish),201))/squish
    return spaced 

XSquish = 2
YSquish = 1.5
l_bnd = 3
Xspaced = make_spacing(XSquish,-3,3)
Yspaced = make_spacing(YSquish,-3,3)
grid = np.array(np.meshgrid(Xspaced,Yspaced))
Z = potential(grid)
levels = np.linspace(np.min(Z[l_bnd:-l_bnd,l_bnd:-l_bnd]),np.max(Z[l_bnd:-l_bnd,l_bnd:-l_bnd]),20,endpoint=True)


contour = plt.contourf(*grid, Z, levels=levels, cmap="viridis")


# import pdb; pdb.set_trace()
X,Y = (np.linspace(-1,1,51),np.linspace(-2,2,51))
even_grid = np.array(np.meshgrid(X,Y))
plt.quiver(X,Y, *grad_potential(even_grid))
plt.show()


def test(squish_1,squish_2):
    s_1 = make_spacing(squish_1,-1,1)
    s_2 = make_spacing(squish_2,-1,1)
    plt.scatter(np.zeros(50) + 0.5, s_2)
    plt.scatter(np.zeros(50), s_1)
    plt.show()