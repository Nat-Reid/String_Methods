import numpy as np
import matplotlib.pyplot as plt

DIMENSION = 3

bounds = [0,1]

###### Potential #####
def RealSoftMin(x,y):
    exp = np.exp(-9*x) + np.exp(-9*y)
    return -np.log(exp)/9

def double_well_potential(x):
    # return sum((2*x -1)**4 - (2*x-1)**2 + (2*x-1)/8)

    # dimension = x.shape[0]
    # s = sum(x)
    # r_sqd = sum(x**2)
    # return (2*s -1)**4 - (2*s-1)**2 + (2*s-1)/8 + r_sqd

    # return (x[1]**2 -1)**2 - (x[0]-x[1]**2)**2
    stretch = np.array([2,0.1])
    lshift = x - np.array([0.75,1.5]).reshape(2,1,1)
    rshift = x + np.array([0.75,1.5]).reshape(2,1,1)
    return RealSoftMin(np.vecdot(stretch,rshift**2,axis=0),np.vecdot(stretch,lshift**2,axis=0))  # type: ignore
    pass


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

def potential(x_):
    stretch = np.array([2,0.1])
    shift = np.array([0.75,1.5]).reshape(2,1,1)

    l_para = paraboloid(x_, shift, stretch)
    r_para = paraboloid(x_, -shift, stretch)
    return real_softmin(l_para,r_para)

def grad_potential(x_):
    stretch = np.array([2, 0.1]).reshape(2, 1, 1)
    shift = np.array([0.75, 1.5]).reshape(2, 1, 1)

    l_para = paraboloid(x_, shift, stretch)
    r_para = paraboloid(x_, -shift, stretch)

    weights = grad_real_softmin(l_para, r_para)

    grads = np.array([
        grad_paraboloid(x_, shift, stretch),
        grad_paraboloid(x_, -shift, stretch)
    ])

    return np.vecdot(weights, grads, axis=0) # type: ignore

#### Plotting ####
def make_spacing(squish, bot=-1, top=1):
    spaced = np.tan(np.linspace(np.arctan(bot*squish),np.arctan(top*squish),50))/squish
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
# plt.scatter(np.zeros(50),Xspaced)
# plt.scatter(Yspaced,np.zeros(50))
# plt.vlines([Yspaced[l_bnd],Yspaced[-l_bnd-1]],-3,3)
# plt.hlines([Xspaced[l_bnd],Xspaced[-l_bnd-1]],-3,3)

# import pdb; pdb.set_trace()
X,Y = (np.linspace(-1,1,51),np.linspace(-2,2,51))
even_grid = np.meshgrid(X,Y)
plt.quiver(X,Y, *grad_potential(even_grid))
plt.show()


def test(squish_1,squish_2):
    s_1 = make_spacing(squish_1,-1,1)
    s_2 = make_spacing(squish_2,-1,1)
    plt.scatter(np.zeros(50) + 0.5, s_2)
    plt.scatter(np.zeros(50), s_1)
    plt.show()