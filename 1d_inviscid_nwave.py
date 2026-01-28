import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# Parameters
# -----------------------------
nx = 800
x = np.linspace(-8, 8, nx)
dx = x[1] - x[0]

dt = 5e-4
t_final = 1.0
nt = int(t_final / dt)
save_every = 10

# -----------------------------
# Print iteration info
# -----------------------------
print(f"Total time steps (nt) = {nt}")
print("-" * 40)

# -----------------------------
# N-wave initial condition
# -----------------------------
u = np.exp(-(x-1)**2 / 2) - np.exp(-(x+1)**2 / 2)

# -----------------------------
# Inviscid Burgers step (Godunov)
# -----------------------------
def step(u):
    unew = u.copy()
    f = 0.5 * u**2

    for i in range(1, nx - 1):
        if u[i] > u[i+1]:  # shock
            fL = max(u[i], 0.0)**2 / 2
            fR = min(u[i+1], 0.0)**2 / 2
            unew[i] = u[i] - dt/dx * (fL - fR)
        else:              # rarefaction
            unew[i] = u[i] - dt/dx * (f[i+1] - f[i])

    unew[0] = 0.0
    unew[-1] = 0.0
    return unew

# -----------------------------
# Plot setup
# -----------------------------
fig, ax = plt.subplots(figsize=(7, 4))
line, = ax.plot(x, u, lw=2, color="blue")

ax.set_xlim(-8, 8)
ax.set_ylim(-1.0, 1.0)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$u$")
ax.set_title("Inviscid Burgers N-wave")

# -----------------------------
# Iteration counter
# -----------------------------
iteration = 0

# -----------------------------
# Animation function
# -----------------------------
def animate(frame):
    global u, iteration

    for _ in range(save_every):
        u = step(u)
        iteration += 1

    # Print progress every 500 iterations
    if iteration % 500 == 0:
        print(f"Iteration {iteration}/{nt}")

    line.set_ydata(u)
    ax.set_title(f"Inviscid Burgers N-wave, t = {iteration*dt:.2f}")
    return (line,)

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
    "burgers_1d_inviscid_nwave.mp4",
    writer="ffmpeg",
    fps=20
)

plt.close(fig)

print("Simulation complete.")
