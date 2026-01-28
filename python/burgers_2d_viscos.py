import sys
import petsc4py
petsc4py.init(sys.argv)

from petsc4py import PETSc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------
# Parameters
# -----------------------------------------------------
N = 400
nu = 1.0 / (100*np.pi)      # same as in textbook image
dt = 5e-4
Tfinal = 1.0

x = np.linspace(-1, 1, N)
dx = x[1] - x[0]

times_to_plot = [1/np.pi, 2/np.pi, 3/np.pi]
snapshots = {}

# -----------------------------------------------------
# DMDA (1D)
# -----------------------------------------------------
da = PETSc.DMDA().create(
    dim=1,
    sizes=[N],
    dof=1,
    stencil_width=1,
    boundary_type=('ghosted',),
    comm=PETSc.COMM_WORLD
)

# -----------------------------------------------------
# RHS (viscous Burgers, upwind + diffusion)
# -----------------------------------------------------
def RHS(ts, t, U, F):
    Uloc = da.createLocalVec()
    da.globalToLocal(U, Uloc)

    u = da.getVecArray(Uloc)
    f = da.getVecArray(F)

    (xs,), (xm,) = da.getCorners()

    for i in range(xs, xs + xm):
        if i == 0 or i == N-1:
            f[i] = 0.0
            continue

        # Upwind convection
        if u[i] >= 0:
            ux = (u[i] - u[i-1]) / dx
        else:
            ux = (u[i+1] - u[i]) / dx

        # Diffusion
        uxx = (u[i+1] - 2*u[i] + u[i-1]) / dx**2

        f[i] = -u[i]*ux + nu*uxx

# -----------------------------------------------------
# TS setup
# -----------------------------------------------------
ts = PETSc.TS().create()
ts.setDM(da)
ts.setType(PETSc.TS.Type.SSP)
ts.setProblemType(PETSc.TS.ProblemType.NONLINEAR)
ts.setRHSFunction(RHS)
ts.setTimeStep(dt)
ts.setMaxTime(Tfinal)

# -----------------------------------------------------
# Initial condition
# -----------------------------------------------------
U = da.createGlobalVec()
u_arr = da.getVecArray(U)
u_arr[:] = -np.sin(np.pi * x)

# -----------------------------------------------------
# Monitor (safe snapshot capture)
# -----------------------------------------------------
def monitor(ts, step, t, U):
    for tp in times_to_plot:
        if abs(t - tp) < dt/2 and tp not in snapshots:
            Ucopy = U.copy()
            snapshots[tp] = Ucopy.getArray().copy()

ts.setMonitor(monitor)

# -----------------------------------------------------
# Solve
# -----------------------------------------------------
ts.solve(U)

# -----------------------------------------------------
# Plot
# -----------------------------------------------------
if PETSc.COMM_WORLD.getRank() == 0:
    plt.figure(figsize=(7,5))
    for t in times_to_plot:
        plt.plot(x, snapshots[t], label=f"t = {t:.2f}")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.title("Viscous Burgers Equation")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("viscous_burgers_textbook.png", dpi=300)
    plt.close()