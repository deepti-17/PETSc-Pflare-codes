import sys
import petsc4py
petsc4py.init(sys.argv)

from petsc4py import PETSc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ======================================================
# Parameters
# ======================================================
Nx, Ny = 32, 32
dt = 0.01
Tfinal = 0.05      # <-- CHANGED (short time window)

dx = 1.0 / Nx
dy = 1.0 / Ny

# Fixed y-location for x–t diagram
y_fixed = 0.4
j_fixed = int(round(y_fixed / dy))
j_fixed = max(0, min(Ny-1, j_fixed))
y_fixed_actual = j_fixed * dy

PETSc.Sys.Print(f"x–t diagrams taken at y = {y_fixed_actual:.3f}")

# ======================================================
# DMDA setup
# ======================================================
da = PETSc.DMDA().create(
    [Nx, Ny],
    dof=1,
    stencil_width=1,
    stencil_type='star',
    boundary_type=('ghosted', 'ghosted'),
    comm=PETSc.COMM_WORLD
)

U = da.createGlobalVec()
Uold = da.createGlobalVec()

# ======================================================
# Initial condition
# ======================================================
uold = Uold.getArray().reshape((Nx, Ny))

for i in range(Nx):
    for j in range(Ny):
        x = i * dx
        y = j * dy
        uold[i, j] = np.sin(2*np.pi*x) * np.sin(2*np.pi*y)

Uold.copy(U)

# ======================================================
# Residual function (implicit inviscid Burgers)
# ======================================================
def formResidual(snes, U, F):
    Uloc = da.createLocalVec()
    da.globalToLocal(U, Uloc)

    u = da.getVecArray(Uloc)
    f = da.getVecArray(F)
    uo = da.getVecArray(Uold)

    (xs, ys), (xm, ym) = da.getCorners()

    for i in range(xs, xs + xm):
        for j in range(ys, ys + ym):

            if i == 0 or j == 0 or i == Nx-1 or j == Ny-1:
                f[i, j] = u[i, j]
                continue

            ui = u[i, j]
            ux = (u[i, j] - u[i-1, j]) / dx
            uy = (u[i, j] - u[i, j-1]) / dy

            f[i, j] = ui + dt * ui * (ux + uy) - uo[i, j]

# ======================================================
# SNES solver
# ======================================================
snes = PETSc.SNES().create()
snes.setDM(da)

F = da.createGlobalVec()
snes.setFunction(formResidual, F)

snes.setJacobian(None, None)
snes.setType('newtonls')
snes.setTolerances(rtol=1e-8, max_it=10)

# ======================================================
# Linear solver + multigrid
# ======================================================
ksp = snes.getKSP()
ksp.setType('gmres')

pc = ksp.getPC()
pc.setType('mg')

snes.setFromOptions()

# ======================================================
# Time stepping + storage
# ======================================================
t = 0.0
step = 0

xt_history = []   # u(x, y_fixed, t)
time_hist = []

while t < Tfinal + 1e-12:
    step += 1
    PETSc.Sys.Print(f"\nTime step {step}, t = {t:.3f}")

    snes.solve(None, U)

    PETSc.Sys.Print(f"  Newton iterations = {snes.getIterationNumber()}")
    PETSc.Sys.Print(f"  Residual norm     = {snes.getFunctionNorm():.3e}")

    Uarr = U.getArray().reshape((Nx, Ny))
    xt_history.append(Uarr[:, j_fixed].copy())
    time_hist.append(t)

    U.copy(Uold)
    t += dt

# ======================================================
# Plotting (SAVE FIGURES)
# ======================================================
if PETSc.COMM_WORLD.getRank() == 0:

    x = np.linspace(0, 1, Nx)
    xt_array = np.array(xt_history)   # (nt, Nx)

    # --------------------------------------------------
    # x–t contour plot
    # --------------------------------------------------
    Tm, Xm = np.meshgrid(time_hist, x, indexing='ij')

    plt.figure(figsize=(7,5))
    plt.contourf(Xm, Tm, xt_array, 100, cmap='viridis')
    plt.colorbar(label="u(x, y_fixed, t)")
    plt.xlabel("x")
    plt.ylabel("time")
    plt.title(f"x–t contour at y = {y_fixed_actual:.2f}")
    plt.tight_layout()
    plt.savefig("burgers_xt_contour.png", dpi=300)
    plt.close()

    # --------------------------------------------------
    # x–t LINE GRAPH (multiple time snapshots)
    # --------------------------------------------------
    plt.figure(figsize=(7,5))

    # choose representative times
    for k, t_plot in enumerate(time_hist):
        if abs(t_plot - 0.0) < 1e-12 or \
           abs(t_plot - 0.02) < dt/2 or \
           abs(t_plot - 0.04) < dt/2:
            plt.plot(x, xt_array[k, :], label=f"t = {t_plot:.2f}")

    plt.xlabel("x")
    plt.ylabel("u(x, y_fixed, t)")
    plt.title(f"Line plots at y = {y_fixed_actual:.2f}")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("burgers_xt_lines.png", dpi=300)
    plt.close()