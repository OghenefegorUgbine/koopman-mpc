import numpy as np
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────
# PENDULUM DYNAMICS
# ─────────────────────────────────────────
# State: x = [theta, theta_dot]
# theta      = angle from vertical (radians)
# theta_dot  = angular velocity (rad/s)
# Input: u   = torque applied to pendulum

def pendulum_dynamics(state, u, dt=0.05, g=9.81, L=1.0, m=1.0, b=0.1):
    """
    Nonlinear pendulum dynamics using Euler integration.
    dx/dt = f(x, u)
    """
    theta, theta_dot = state

    # Nonlinear equation of motion
    theta_ddot = (-(g / L) * np.sin(theta)
                  - (b / (m * L**2)) * theta_dot
                  + (1 / (m * L**2)) * u)

    # Euler integration
    theta_new     = theta     + dt * theta_dot
    theta_dot_new = theta_dot + dt * theta_ddot

    return np.array([theta_new, theta_dot_new])


# ─────────────────────────────────────────
# GENERATE TRAINING DATA
# ─────────────────────────────────────────
def generate_data(num_trajectories=300,
                  trajectory_length=50,
                  dt=0.05,
                  noise_std=0.01,
                  save=True):
    """
    Generate multiple trajectories from random initial conditions.
    Returns X (current states), X_next (next states), U (inputs)
    """

    X      = []   # current state
    X_next = []   # next state
    U      = []   # control input

    for _ in range(num_trajectories):

        # Random initial condition
        theta_init     = np.random.uniform(-np.pi, np.pi)
        theta_dot_init = np.random.uniform(-2.0, 2.0)
        state          = np.array([theta_init, theta_dot_init])

        for _ in range(trajectory_length):

            # Random control input (torque)
            u = np.random.uniform(-2.0, 2.0)

            # Compute next state
            next_state = pendulum_dynamics(state, u, dt=dt)

            # Add small noise to simulate real measurements
            noisy_state      = state      + np.random.normal(0, noise_std, size=2)
            noisy_next_state = next_state + np.random.normal(0, noise_std, size=2)

            X.append(noisy_state)
            X_next.append(noisy_next_state)
            U.append([u])

            state = next_state

    X      = np.array(X,      dtype=np.float32)
    X_next = np.array(X_next, dtype=np.float32)
    U      = np.array(U,      dtype=np.float32)

    print(f"Data generated:")
    print(f"  X shape      : {X.shape}")
    print(f"  X_next shape : {X_next.shape}")
    print(f"  U shape      : {U.shape}")

    # Save data
    if save:
        os.makedirs("data", exist_ok=True)
        np.save("data/X.npy",      X)
        np.save("data/X_next.npy", X_next)
        np.save("data/U.npy",      U)
        print("  Data saved to data/")

    return X, X_next, U


# ─────────────────────────────────────────
# VISUALIZE SAMPLE TRAJECTORIES
# ─────────────────────────────────────────
def visualize_data(X, U, num_samples=5, dt=0.05):
    """
    Plot sample pendulum trajectories.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    fig.suptitle("Pendulum Training Data - Sample Trajectories",
                 fontsize=14, fontweight='bold')

    colors = plt.cm.plasma(np.linspace(0.2, 0.9, num_samples))

    traj_len = 50
    for i in range(num_samples):
        start = i * traj_len
        end   = start + traj_len
        t     = np.arange(traj_len) * dt

        axes[0].plot(t, X[start:end, 0], color=colors[i],
                     label=f"Traj {i+1}")
        axes[1].plot(t, X[start:end, 1], color=colors[i])
        axes[2].plot(t, U[start:end, 0], color=colors[i])

    axes[0].set_ylabel("Angle theta (rad)",       fontsize=11)
    axes[1].set_ylabel("Angular Vel theta_dot (rad/s)", fontsize=11)
    axes[2].set_ylabel("Torque u (Nm)",        fontsize=11)
    axes[2].set_xlabel("Time (s)",             fontsize=11)

    axes[0].legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#f9f9f9")

    plt.tight_layout()
    os.makedirs("data", exist_ok=True)
    plt.savefig("data/training_data_plot.png", dpi=150)
    plt.show()
    print("Plot saved to data/training_data_plot.png")


# ─────────────────────────────────────────
# PHASE PORTRAIT
# ─────────────────────────────────────────
def plot_phase_portrait(X):
    """
    Plot phase portrait: theta vs theta_dot
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1],
                c=np.linalg.norm(X, axis=1),
                cmap='plasma', s=1, alpha=0.4)
    plt.colorbar(label="State Magnitude")
    plt.xlabel("Angle theta (rad)",          fontsize=12)
    plt.ylabel("Angular Velocity theta_dot (rad/s)", fontsize=12)
    plt.title("Phase Portrait of Training Data", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("data/phase_portrait.png", dpi=150)
    plt.show()
    print("Phase portrait saved to data/phase_portrait.png")


# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
    X, X_next, U = generate_data(
        num_trajectories=300,
        trajectory_length=50,
        dt=0.05,
        noise_std=0.01,
        save=True
    )
    visualize_data(X, U, num_samples=5)
    plot_phase_portrait(X)
