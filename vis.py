import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Load simulation data
data = []
with open("nbody_positions.txt", "r") as file:
    timestep = []
    for line in file:
        line = line.strip()
        if line:
            x, y = map(float, line.split())
            timestep.append((x, y))
        else:
            if timestep:
                data.append(np.array(timestep))
                timestep = []
    if timestep:
        data.append(np.array(timestep))

print("Loaded", len(data), "timesteps.")

# Set up the plot
fig, ax = plt.subplots()
scat = ax.scatter([], [], s=5)  # Small dots for better visualization
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_title("N-Body Simulation Visualization")

def update(frame):
    scat.set_offsets(data[frame])
    return scat,

# Create the animation
anim = animation.FuncAnimation(fig, update, frames=len(data), interval=50, repeat=True)

# Save as an MP4 file
anim.save("nbody_simulation.mp4", writer="ffmpeg", fps=30)

print("Animation saved as 'nbody_simulation.mp4'")
