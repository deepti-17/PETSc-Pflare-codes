import sys
import petsc4py
petsc4py.init(sys.argv)
import pflare

from petsc4py import PETSc
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Parameters (inviscid)
# ----------------------------
nu = 0.0          # <-- INVISCID
N  = 257
dt = 2e-4
T  = 0.3

# ----------------------------
# DMDA
# ----------------------------
da = PETSc.DMDA().create(
    dim=1,
    sizes=[N],
    dof=1,
    stencil_width=1,
    boundary_type=('ghosted',),
    comm=PETSc.COMM_WORLD
)
da.setUp()

# ----------------------------
# RHSFunction (explicit form)
# ----------------------------
def RHSFunction(ts, t, U, F):
    dm = ts.getDM()
    Uloc = dm.createLocalVec()
    dm.globalToLocal(U, Uloc)

    u = dm.getVecArray(Uloc)
    f = dm.getVecArray(F)

    (xs, xe), = dm.getRanges()
    h = 1.0 / (N - 1)

    for i in range(xs, xe):
        if i == 0 or i == N - 1:
            f[i] = 0.0
        else:
            # Upwind convection (ESSENTIAL for inviscid shocks)
            if u[i] >= 0:
                ux = (u[i] - u[i-1]) / h
            else:
                ux = (u[i+1] - u[i]) / h

            f[i] = -u[i] * ux   # <-- NO diffusion term

# ----------------------------
# TS setup (EXPLICIT SSP)
# ----------------------------
ts = PETSc.TS().create()
ts.setDM(da)
ts.setType(PETSc.TS.Type.SSP)
ts.setProblemType(PETSc.TS.ProblemType.NONLINEAR)

ts.setRHSFunction(RHSFunction)
ts.setTimeStep(dt)
ts.setMaxTime(T)
ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)

# ----------------------------
# Initial condition (Riemann problem)
# ----------------------------
u = da.createGlobalVec()
x = np.linspace(0, 1, N)
u_arr = u.getArray()
u_arr[:] = np.where(x < 0.5, 1.0, -1.0)

# ----------------------------
# Store solution for x–t plot
# ----------------------------
solutions = []
times = []

def monitor(ts, step, time, u):
    if PETSc.COMM_WORLD.getRank() == 0:
        u_copy = u.copy()
        solutions.append(u_copy.getArray().copy())
        times.append(time)

ts.setMonitor(monitor)

# ----------------------------
# Solve
# ----------------------------
ts.solve(u)


# ============================================================
# Steady-state solve using pFlare (NONLINEAR MULTIGRID / FAS)
# ============================================================

def steady_residual(snes, U, F):
    dm = snes.getDM()
    Uloc = dm.createLocalVec()
    dm.globalToLocal(U, Uloc)

    u = dm.getVecArray(Uloc)
    f = dm.getVecArray(F)

    (xs, xe), = dm.getRanges()
    h = 1.0 / (N - 1)

    for i in range(xs, xe):
        if i == 0 or i == N - 1:
            f[i] = u[i]
        else:
            if u[i] >= 0:
                ux = (u[i] - u[i-1]) / h
            else:
                ux = (u[i+1] - u[i]) / h
            f[i] = u[i] * ux   # steady inviscid Burgers

def steady_jacobian(snes, U, J, P):
    dm = snes.getDM()
    (xs, xe), = dm.getRanges()
    h = 1.0 / (N - 1)

    for i in range(xs, xe):
        if i == 0 or i == N - 1:
            J.setValue(i, i, 1.0)
        else:
            J.setValue(i, i, 1.0 / h)
            J.setValue(i, i-1, -1.0 / h)

    J.assemble()
    if J != P:
        P.assemble()

# ----------------------------
# SNES + FAS + pFlare
# ----------------------------
snes = PETSc.SNES().create()
snes.setDM(da)
snes.setFunction(steady_residual)
J = PETSc.Mat().createAIJ([N, N], nnz=3)
snes.setJacobian(steady_jacobian, J)

# Use multigrid
pc = snes.getKSP().getPC()
pc.setType("mg")
pc.setMGType(PETSc.PC.MGType.FULL)
pc.setMGLevels(4)

# 🔥 pFlare hierarchy construction
pflare.setup(pc, da)

# Initial guess = final TS solution
u_steady = u.copy()

# Solve steady problem
snes.solve(None, u_steady)

if PETSc.COMM_WORLD.getRank() == 0:
    print("Steady solve (pFlare) converged reason:", snes.getConvergedReason())


# ----------------------------
# Plot x–t diagram
# ----------------------------
if PETSc.COMM_WORLD.getRank() == 0:
    Uplot = np.array(solutions)
    X, Tm = np.meshgrid(x, times)

    plt.figure(figsize=(7,5))
    plt.contourf(X, Tm, Uplot, 100)
    plt.colorbar(label="u(x,t)")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Inviscid 1D Burgers equation (shock)")
    plt.tight_layout()
    plt.savefig("burgers_inviscid_xt.png", dpi=300)
    plt.close()

# ----------------------------
# Plot 3D surface u(x,t)
# ----------------------------
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

if PETSc.COMM_WORLD.getRank() == 0:
    fig = plt.figure(figsize=(9,6))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(
        X, Tm, Uplot,
        cmap='viridis',
        linewidth=0,
        antialiased=True
    )

    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("u(x,t)")
    ax.set_title("Surface plot: Inviscid Burgers shock")

    fig.colorbar(surf, shrink=0.6, aspect=10, label="u(x,t)")
    plt.tight_layout()
    plt.savefig("burgers_inviscid_surface.png", dpi=300)
    plt.close()
