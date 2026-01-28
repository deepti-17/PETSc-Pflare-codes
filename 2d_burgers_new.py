import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# Parameters
# -----------------------------
nx = ny = 128
Lx = Ly = 1.0
dt = 5e-5
t_final = 0.3
nt = int(t_final / dt)
save_every = 5

viscosities = [0.01, 0.1, 1.0]
colors = ["blue", "red", "green"]
labels = [r"$\nu=0.01$", r"$\nu=0.1$", r"$\nu=1$"]

dx = Lx / (nx - 1)
dy = Ly / (ny - 1)

x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)
X, Y = np.meshgrid(x, y, indexing="ij")

j_slice = ny // 2   # middle slice

# -----------------------------
# Initial condition (N-wave)
# -----------------------------
def initial_condition():
    u0 = np.sin(2*np.pi*X) * np.sin(2*np.pi*Y)
    v0 = np.zeros_like(u0)
    return u0, v0

# Store solutions for each viscosity
solutions = []
for _ in viscosities:
    solutions.append(initial_condition())

# -----------------------------
# Time stepping (one step)
# -----------------------------
def step(u, v, nu):

    ux = (u[1:-1,1:-1] - u[:-2,1:-1]) / dx
    uy = (u[1:-1,1:-1] - u[1:-1,:-2]) / dy

    vx = (v[1:-1,1:-1] - v[:-2,1:-1]) / dx
    vy = (v[1:-1,1:-1] - v[1:-1,:-2]) / dy

    u_adv = u[1:-1,1:-1] - dt * (
        u[1:-1,1:-1]*ux + v[1:-1,1:-1]*uy
    )

    v_adv = v[1:-1,1:-1] - dt * (
        u[1:-1,1:-1]*vx + v[1:-1,1:-1]*vy
    )

    u_lap = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )

    v_lap = (
        (v[2:,1:-1] - 2*v[1:-1,1:-1] + v[:-2,1:-1]) / dx**2 +
        (v[1:-1,2:] - 2*v[1:-1,1:-1] + v[1:-1,:-2]) / dy**2
    )

    u[1:-1,1:-1] = u_adv + nu * dt * u_lap
    v[1:-1,1:-1] = v_adv + nu * dt * v_lap

    u[0,:] = u[-1,:] = u[:,0] = u[:,-1] = 0.0
    v[0,:] = v[-1,:] = v[:,0] = v[:,-1] = 0.0


# -----------------------------
# Plot setup
# -----------------------------
fig, ax = plt.subplots(figsize=(7,4))
lines = []

for c, lab in zip(colors, labels):
    line, = ax.plot(x, np.zeros_like(x), lw=2, color=c, label=lab)
    lines.append(line)

ax.set_xlim(0, 1)
ax.set_ylim(-1.2, 1.2)
ax.set_xlabel("x")
ax.set_ylabel(r"$u(x, y_{mid}, t)$")
ax.set_title("2D Viscous Burgers – Viscosity Comparison")
ax.legend()

# -----------------------------
# Animation function
# -----------------------------
def animate(frame):

    for _ in range(save_every):
        for k, nu in enumerate(viscosities):
            u, v = solutions[k]
            step(u, v, nu)

    for k in range(len(viscosities)):
        u, _ = solutions[k]
        lines[k].set_ydata(u[:, j_slice])

    ax.set_title(
        f"2D Viscous Burgers (slice), t = {frame*save_every*dt:.3f}"
    )

    return lines

# -----------------------------
# Create & save video
# -----------------------------
frames = nt // save_every

anim = FuncAnimation(
    fig,
    animate,
    frames=frames,
    interval=40,
    blit=True
)

anim.save(
    "burgers_2d_viscous_compare.mp4",
    writer="ffmpeg",
    fps=20
)

plt.close(fig)
