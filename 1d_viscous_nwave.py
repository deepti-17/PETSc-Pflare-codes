import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# Parameters
# -----------------------------
nx = 800
x = np.linspace(-8, 8, nx)
dx = x[1] - x[0]

viscosities = [1.0, 0.1, 0.01]
colors = ["black", "red", "blue"]
labels = [r"$\nu=1$", r"$\nu=0.1$", r"$\nu=0.01$"]

dt = 2e-4
t_final = 1.3
nt = int(t_final / dt)
save_every = 10

# -----------------------------
# Print iteration info (ONCE)
# -----------------------------
print(f"Total time steps (nt)           = {nt}")
print(f"Number of viscosities           = {len(viscosities)}")
print(f"Total step() calls              = {nt * len(viscosities)}")
print("-" * 45)

# -----------------------------
# N-wave initial condition
# -----------------------------
def initial_condition():
    return np.exp(-(x-1)**2 / 2) - np.exp(-(x+1)**2 / 2)

solutions = [initial_condition().copy() for _ in viscosities]

# -----------------------------
# One time step (explicit viscous Burgers)
# -----------------------------
def step(u, nu):
    unew = u.copy()

    # Advection (upwind)
    ux = (u[1:-1] - u[:-2]) / dx
    unew[1:-1] = u[1:-1] - dt * u[1:-1] * ux

    # Diffusion
    unew[1:-1] += nu * dt * (
        (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    )

    # Boundary conditions
    unew[0] = 0.0
    unew[-1] = 0.0

    return unew

# -----------------------------
# Plot setup
# -----------------------------
fig, ax = plt.subplots(figsize=(7, 4))

lines = []
for c, lab in zip(colors, labels):
    line, = ax.plot(x, np.zeros_like(x), lw=2, color=c, label=lab)
    lines.append(line)

ax.set_xlim(-8, 8)
ax.set_ylim(-1.0, 1.0)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$u$")
ax.legend()
ax.set_title("Viscous Burgers N-wave")

# -----------------------------
# Iteration counter
# -----------------------------
iteration = 0

# -----------------------------
# Animation function
# -----------------------------
def animate(frame):
    global solutions, iteration

    for _ in range(save_every):
        for k, nu in enumerate(viscosities):
            solutions[k] = step(solutions[k], nu)
            iteration += 1

    # Print progress every 5000 iterations
    if iteration % 5000 == 0:
        print(f"Iteration {iteration}/{nt * len(viscosities)}")

    for k in range(len(viscosities)):
        lines[k].set_ydata(solutions[k])

    ax.set_title(f"t = {frame*save_every*dt:.2f}")
    return lines

# -----------------------------
# Create & save animation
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
    "burgers_1d_viscous_nwave.mp4",
    writer="ffmpeg",
    fps=20
)

plt.close(fig)

print("Simulation complete.")
