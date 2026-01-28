import sys
import petsc4py
petsc4py.init(sys.argv)

from petsc4py import PETSc
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings
warnings.filterwarnings("ignore")

# ========================================================
# 1. PARAMETERS
# ========================================================
N  = 129
nu = 1.0 / (100.0 * np.pi)
dt = 0.05
T  = 1.0

# ========================================================
# 2. DMDA GRID
# ========================================================
da = PETSc.DMDA().create(
    dim=2,
    sizes=[N, N],
    dof=2,
    stencil_width=1,
    boundary_type=('ghosted', 'ghosted'),
    comm=PETSc.COMM_WORLD
)
da.setUniformCoordinates(-1, 1, -1, 1)
da.setUp()

hx = 2.0 / (N - 1)
hy = 2.0 / (N - 1)

# ========================================================
# 3. EXPLICIT PART: CONVECTION
# ========================================================
def RHSFunction(ts, t, X, F):
    dm = ts.getDM()
    Xloc = dm.createLocalVec()
    dm.globalToLocal(X, Xloc)

    u = dm.getVecArray(Xloc)
    f = dm.getVecArray(F)

    (xs, xe), (ys, ye) = dm.getRanges()

    for j in range(ys, ye):
        for i in range(xs, xe):
            if i == 0 or j == 0 or i == N-1 or j == N-1:
                f[i, j] = (0.0, 0.0)
                continue

            ui, vi = u[i, j]

            if ui >= 0:
                du_dx = (ui - u[i-1, j][0]) / hx
                dv_dx = (vi - u[i-1, j][1]) / hx
            else:
                du_dx = (u[i+1, j][0] - ui) / hx
                dv_dx = (u[i+1, j][1] - vi) / hx

            if vi >= 0:
                du_dy = (ui - u[i, j-1][0]) / hy
                dv_dy = (vi - u[i, j-1][1]) / hy
            else:
                du_dy = (u[i, j+1][0] - ui) / hy
                dv_dy = (u[i, j+1][1] - vi) / hy

            f[i, j][0] = -(ui * du_dx + vi * du_dy)
            f[i, j][1] = -(ui * dv_dx + vi * dv_dy)

# ========================================================
# 4. IMPLICIT PART: DIFFUSION
# ========================================================
def IFunction(ts, t, X, Xdot, F):
    dm = ts.getDM()
    Xloc = dm.createLocalVec()
    dm.globalToLocal(X, Xloc)

    u = dm.getVecArray(Xloc)
    xdot = dm.getVecArray(Xdot)
    f = dm.getVecArray(F)

    (xs, xe), (ys, ye) = dm.getRanges()

    for j in range(ys, ye):
        for i in range(xs, xe):
            if i == 0 or j == 0 or i == N-1 or j == N-1:
                f[i, j] = xdot[i, j]
                continue

            uxx = (u[i+1, j][0] - 2*u[i, j][0] + u[i-1, j][0]) / hx**2
            uyy = (u[i, j+1][0] - 2*u[i, j][0] + u[i, j-1][0]) / hy**2
            vxx = (u[i+1, j][1] - 2*u[i, j][1] + u[i-1, j][1]) / hx**2
            vyy = (u[i, j+1][1] - 2*u[i, j][1] + u[i, j-1][1]) / hy**2

            f[i, j][0] = xdot[i, j][0] - nu * (uxx + uyy)
            f[i, j][1] = xdot[i, j][1] - nu * (vxx + vyy)

# ========================================================
# 5. TS: IMEX SOLVER
# ========================================================
ts = PETSc.TS().create()
ts.setDM(da)
ts.setType(PETSc.TS.Type.ARKIMEX)
ts.setProblemType(PETSc.TS.ProblemType.NONLINEAR)

ts.setRHSFunction(RHSFunction)
ts.setIFunction(IFunction)

ts.setTimeStep(dt)
ts.setMaxTime(T)
ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)

# ========================================================
# 6. LINEAR SOLVER (DIFFUSION ONLY)
# ========================================================
opts = PETSc.Options()
opts["ksp_type"] = "cg"
opts["pc_type"] = "mg"
opts["mg_levels_pc_type"] = "sor"
opts["mg_coarse_pc_type"] = "lu"

ts.setFromOptions()

# ========================================================
# 7. INITIAL CONDITION (GAUSSIAN PULSE)
# ========================================================
X = da.createGlobalVec()
arr = da.getVecArray(X)
(xs, xe), (ys, ye) = da.getRanges()

x0, y0 = 0.0, 0.0
sigma  = 0.15

for j in range(ys, ye):
    for i in range(xs, xe):
        x = -1.0 + i * hx
        y = -1.0 + j * hy
        g = np.exp(-((x-x0)**2 + (y-y0)**2) / (2*sigma**2))
        arr[i, j] = (g, 0.0)

# ========================================================
# 8. SOLVE
# ========================================================
if PETSc.COMM_WORLD.getRank() == 0:
    print("Running FAST IMEX Burgers solver (Gaussian IC)...")

ts.solve(X)

# ========================================================
# 9. PLOT RESULT
# ========================================================
if PETSc.COMM_WORLD.getRank() == 0:
    U = X.getArray().reshape((N, N, 2))[:, :, 0]

    x = np.linspace(-1, 1, N)
    y = np.linspace(-1, 1, N)
    Xg, Yg = np.meshgrid(x, y)

    # ---- 2D CONTOUR ----
    plt.figure(figsize=(7,6))
    plt.contourf(Xg, Yg, U, 50, cmap="RdBu_r")
    plt.colorbar(label="u(x,y)")
    plt.title("2D Viscous Burgers (Gaussian IC, IMEX)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig("burgers_imex_fast.png", dpi=150)
    plt.close()

    # ---- 1D SLICE at y = 0 ----
    mid = N // 2
    plt.figure(figsize=(7,5))
    plt.plot(x, U[mid, :], linewidth=2)
    plt.grid(True)
    plt.xlabel("x")
    plt.ylabel("u(x, y=0)")
    plt.title("1D Slice at y = 0 (Viscous Burgers)")
    plt.tight_layout()
    plt.savefig("burgers_imex_fast_1d_slice.png", dpi=150)
    plt.close()

    print("Saved burgers_imex_fast.png")
    print("Saved burgers_imex_fast_1d_slice.png")
