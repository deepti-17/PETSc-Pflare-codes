import sys
import petsc4py
petsc4py.init(sys.argv)

from petsc4py import PETSc
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import warnings
warnings.filterwarnings("ignore")

# ========================================================
# 1. PARAMETERS
# ========================================================
N  = 65
dt = 0.01
T  = 5.0

store_every = 10

nu_values = [1.0, 0.1, 0.01]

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
da.setUniformCoordinates(-8, 8, -1, 1)
da.setUp()

hx = 16.0 / (N - 1)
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
# STORAGE
# ========================================================
history = {}

# ========================================================
# LOOP OVER VISCOSITIES
# ========================================================
for nu in nu_values:

    ts = PETSc.TS().create()
    ts.setDM(da)
    ts.setType(PETSc.TS.Type.ARKIMEX)
    ts.setProblemType(PETSc.TS.ProblemType.NONLINEAR)
    ts.setRHSFunction(RHSFunction)
    ts.setIFunction(IFunction)
    ts.setTimeStep(dt)
    ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)

    X = da.createGlobalVec()
    arr = da.getVecArray(X)
    (xs, xe), (ys, ye) = da.getRanges()

    for j in range(ys, ye):
        for i in range(xs, xe):
            x = -8.0 + i * hx
            u0 = np.exp(-((x-1.0)**2)/2.0) - np.exp(-((x+1.0)**2)/2.0)
            arr[i, j] = (u0, 0.0)

    history[nu] = []

    print(f"Solving for nu = {nu}")

    t = 0.0
    step = 0

    while t <= T + 1e-12:
        ts.setTime(t)
        ts.setMaxTime(t + dt)
        ts.solve(X)

        if step % store_every == 0:
            U = X.getArray(readonly=True).reshape((N, N, 2))[:, :, 0]
            history[nu].append(U[N//2, :].copy())

        step += 1
        t += dt

# ========================================================
# ANIMATION (MP4)
# ========================================================
x = np.linspace(-8, 8, N)
fig, ax = plt.subplots(figsize=(9,5))

styles = {
    1.0:  dict(color="blue",  linestyle="-"),
    0.1:  dict(color="orange", linestyle="--"),
    0.01: dict(color="red",   linestyle=":")
}

lines = {}
for nu in nu_values:
    line, = ax.plot(x, history[nu][0], label=f"nu = {nu}", linewidth=2, **styles[nu])
    lines[nu] = line

ax.set_xlim(-8, 8)
ax.set_ylim(-1, 1)
ax.set_xlabel("x")
ax.set_ylabel("u(x,t)")
ax.legend()
ax.grid(True)

nframes = min(len(history[nu]) for nu in nu_values)

def update(frame):
    for nu in nu_values:
        lines[nu].set_ydata(history[nu][frame])
    ax.set_title(f"Time t = {frame * store_every * dt:.2f}")
    return list(lines.values())

ani = FuncAnimation(fig, update, frames=nframes, interval=120)

writer = FFMpegWriter(fps=10, bitrate=1800)
ani.save("burgers_multinu_N65_store10.mp4", writer=writer)

plt.close()
print("Saved burgers_multinu_N65_store10.mp4")
