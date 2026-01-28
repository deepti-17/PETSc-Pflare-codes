import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# Parameters
# -----------------------------
nx = 200
x = np.linspace(0, 1, nx)
dx = x[1] - x[0]
dt = 0.002
t_final = 0.4
nt = int(t_final / dt)

# -----------------------------
# Initial condition: discontinuity
# -----------------------------
u = np.where(x < 0.5, 1.0, -1.0)
u_new = u.copy()

# -----------------------------
# Function to compute flux for Burgers' equation
# -----------------------------
def flux(u):
    return 0.5 * u**2

# -----------------------------
# Time-stepping (upwind / Godunov)
# -----------------------------
def step(u, dx, dt):
    f = flux(u)
    u_new = u.copy()
    for i in range(1, len(u)-1):
        # Godunov flux for scalar Burgers
        if u[i] > u[i+1]:
            # Shock
            u_new[i] = u[i] - dt/dx * (max(u[i],0)**2/2 - min(u[i+1],0)**2/2)
        else:
            # Rarefaction
            u_new[i] = u[i] - dt/dx * (f[i+1] - f[i])
    # Dirichlet boundary
    u_new[0] = 0.0
    u_new[-1] = 0.0
    return u_new

# -----------------------------
# Animation setup
# -----------------------------
fig, ax = plt.subplots()
line, = ax.plot(x, u, color='blue', lw=2)
ax.set_xlim(0, 1)
ax.set_ylim(-1.5, 1.5)
ax.set_xlabel("x")
ax.set_ylabel("u(x,t)")
ax.set_title("1D Burgers' Equation Shock Propagation")

def animate(n):
    global u
    for _ in range(5):  # evolve a few steps per frame
        u = step(u, dx, dt)
    line.set_ydata(u)
    ax.set_title(f"1D Burgers' Equation, t = {n*5*dt:.3f}")
    return line,

anim = FuncAnimation(fig, animate, frames=nt//5, interval=50, blit=True)

# Save as video (requires ffmpeg)
anim.save("./burgers_shock.mp4", writer="ffmpeg", fps=20)
plt.close(fig)