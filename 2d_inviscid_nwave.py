import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# Parameters
# -----------------------------
nx = ny = 128
Lx = Ly = 1.0
dt = 5e-4              # CFL-controlled
t_final = 0.1
nt = int(t_final / dt)
save_every = 5

dx = Lx / (nx - 1)
dy = Ly / (ny - 1)

x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)
X, Y = np.meshgrid(x, y, indexing="ij")

# -----------------------------
# Initial condition (N-wave type)
# -----------------------------
u = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
v = np.zeros_like(u)

# -----------------------------
# Figure setup
# -----------------------------
fig, ax = plt.subplots(figsize=(6, 5))
levels = np.linspace(-1, 1, 40)
ax.contourf(X, Y, u, levels=levels, cmap="viridis")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("2D Inviscid Burgers")

# -----------------------------
# Time stepping function (INVISCID)
# -----------------------------
def step():
    global u, v

    # ---- Advection only ----
    ux = (u[1:-1, 1:-1] - u[:-2, 1:-1]) / dx
    uy = (u[1:-1, 1:-1] - u[1:-1, :-2]) / dy

    vx = (v[1:-1, 1:-1] - v[:-2, 1:-1]) / dx
    vy = (v[1:-1, 1:-1] - v[1:-1, :-2]) / dy

    u_new = u.copy()
    v_new = v.copy()

    u_new[1:-1, 1:-1] = u[1:-1, 1:-1] - dt * (
        u[1:-1, 1:-1] * ux + v[1:-1, 1:-1] * uy
    )

    v_new[1:-1, 1:-1] = v[1:-1, 1:-1] - dt * (
        u[1:-1, 1:-1] * vx + v[1:-1, 1:-1] * vy
    )

    # ---- Boundary conditions ----
    u_new[0, :] = u_new[-1, :] = u_new[:, 0] = u_new[:, -1] = 0.0
    v_new[0, :] = v_new[-1, :] = v_new[:, 0] = v_new[:, -1] = 0.0

    u[:] = u_new
    v[:] = v_new


# -----------------------------
# Animation function
# -----------------------------
def animate(frame):
    for _ in range(save_every):
        step()

    for artist in list(ax.collections):
        artist.remove()

    ax.contourf(X, Y, u, levels=levels, cmap="viridis")
    ax.set_title(f"2D Inviscid Burgers, t = {frame*save_every*dt:.3f}")

    return ()


# -----------------------------
# Create & save animation
# -----------------------------
frames = nt // save_every

anim = FuncAnimation(
    fig,
    animate,
    frames=frames,
    interval=50,
    blit=False
)

anim.save(
    "burgers_2d_inviscid.mp4",
    writer="ffmpeg",
    fps=20
)

plt.close(fig)
