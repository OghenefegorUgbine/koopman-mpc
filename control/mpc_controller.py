import numpy as np
import torch
import cvxpy as cp
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.koopman_network import KoopmanNetwork, load_model
from data.pendulum_data import pendulum_dynamics

# ─────────────────────────────────────────
# KOOPMAN MPC CONTROLLER
# ─────────────────────────────────────────
class KoopmanMPC:
    def __init__(self,
                 model,
                 horizon=20,
                 dt=0.05,
                 u_min=-3.0,
                 u_max=3.0,
                 Q_scale=10.0,
                 R_scale=0.01,
                 P_scale=50.0):

        self.model   = model
        self.horizon = horizon
        self.dt      = dt
        self.u_min   = u_min
        self.u_max   = u_max

        lift_dim  = model.lift_dim
        input_dim = model.input_dim

        # Extract Koopman matrices from trained network
        self.K_mat = model.K.weight.detach().numpy()   # (lift_dim, lift_dim)
        self.B_mat = model.B.weight.detach().numpy()   # (lift_dim, input_dim)

        # Cost matrices - higher Q = more aggressive tracking
        self.Q = np.eye(lift_dim)  * Q_scale
        self.R = np.eye(input_dim) * R_scale
        self.P = np.eye(lift_dim)  * P_scale   # terminal cost

        self.lift_dim  = lift_dim
        self.input_dim = input_dim

    def encode_state(self, x, u=None):
        if u is None:
            u = np.zeros(self.input_dim)
        x_t = torch.tensor(x.reshape(1, -1),  dtype=torch.float32)
        u_t = torch.tensor(u.reshape(1, -1),  dtype=torch.float32)
        with torch.no_grad():
            z = self.model.encode(x_t, u_t)
        return z.numpy().flatten()

    def solve(self, x_current, x_target, u_prev=None):
        """
        Solve MPC optimization in Koopman lifted space.
        """
        z0    = self.encode_state(x_current)
        z_ref = self.encode_state(x_target)

        N  = self.horizon
        nz = self.lift_dim
        nu = self.input_dim

        Z = cp.Variable((N + 1, nz))
        U = cp.Variable((N,     nu))

        cost        = 0
        constraints = [Z[0] == z0]

        for t in range(N):
            dz    = Z[t] - z_ref
            cost += cp.quad_form(dz,   self.Q)
            cost += cp.quad_form(U[t], self.R)

            # Rate of change penalty for smooth control
            if t > 0:
                cost += cp.quad_form(U[t] - U[t-1], self.R * 5.0)

            # Linear Koopman dynamics
            constraints += [Z[t+1] == self.K_mat @ Z[t] + self.B_mat @ U[t]]

            # Input constraints
            constraints += [U[t] >= self.u_min, U[t] <= self.u_max]

        # Terminal cost
        cost += cp.quad_form(Z[N] - z_ref, self.P)

        prob = cp.Problem(cp.Minimize(cost), constraints)

        try:
            prob.solve(solver=cp.OSQP,
                       warm_start=True,
                       verbose=False,
                       max_iter=10000,
                       eps_abs=1e-5,
                       eps_rel=1e-5)
            if U.value is not None:
                return float(U.value[0, 0]), True
            else:
                # Fallback: simple proportional control
                err = x_current - x_target
                u_fb = float(np.clip(-5.0 * err[0] - 2.0 * err[1],
                                     self.u_min, self.u_max))
                return u_fb, False
        except Exception:
            err  = x_current - x_target
            u_fb = float(np.clip(-5.0 * err[0] - 2.0 * err[1],
                                  self.u_min, self.u_max))
            return u_fb, False


# ─────────────────────────────────────────
# RUN CLOSED-LOOP SIMULATION
# ─────────────────────────────────────────
def run_closed_loop(model,
                    x0=None,
                    x_target=None,
                    sim_steps=200,
                    dt=0.05,
                    horizon=20,
                    save_dir="control"):

    os.makedirs(save_dir, exist_ok=True)

    if x0 is None:
        x0 = np.array([np.pi * 0.6, 0.0])
    if x_target is None:
        x_target = np.array([0.0, 0.0])

    controller = KoopmanMPC(
        model,
        horizon  = horizon,
        dt       = dt,
        u_min    = -3.0,
        u_max    =  3.0,
        Q_scale  = 10.0,
        R_scale  = 0.01,
        P_scale  = 50.0
    )

    states  = [x0.copy()]
    inputs  = []
    solved  = []

    x_current = x0.copy()
    u_prev    = 0.0

    print("Running closed-loop MPC simulation...")
    print(f"  Initial state : theta={x0[0]:.3f} rad, "
          f"theta_dot={x0[1]:.3f} rad/s")
    print(f"  Target state  : theta={x_target[0]:.3f} rad, "
          f"theta_dot={x_target[1]:.3f} rad/s")
    print(f"  Horizon       : {horizon} steps")
    print(f"  Sim steps     : {sim_steps}")
    print("-" * 50)

    for t in range(sim_steps):
        u_opt, ok = controller.solve(x_current, x_target, u_prev)
        u_val     = float(np.clip(u_opt, -3.0, 3.0))

        x_next    = pendulum_dynamics(x_current, u_val, dt=dt)
        x_current = x_next

        states.append(x_current.copy())
        inputs.append(u_val)
        solved.append(ok)
        u_prev = u_val

        if (t + 1) % 40 == 0:
            err = np.linalg.norm(x_current - x_target)
            print(f"  Step {t+1:3d} | "
                  f"theta={x_current[0]:+.4f} | "
                  f"theta_dot={x_current[1]:+.4f} | "
                  f"error={err:.4f} | "
                  f"solver={'OK' if ok else 'FB'}")

    states = np.array(states)
    inputs = np.array(inputs)
    t_axis = np.arange(sim_steps + 1) * dt

    final_error = np.linalg.norm(states[-1] - x_target)
    print(f"\nFinal error   : {final_error:.4f}")
    print(f"Converged     : {'Yes' if final_error < 0.5 else 'No'}")

    np.save(f"{save_dir}/states.npy", states)
    np.save(f"{save_dir}/inputs.npy", inputs)
    print(f"Results saved to {save_dir}/")

    return states, inputs, t_axis, x_target


# ─────────────────────────────────────────
# PLOT MPC RESULTS
# ─────────────────────────────────────────
def plot_mpc_results(states, inputs, t_axis, x_target,
                     save_dir="control"):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9))
    fig.suptitle("Koopman MPC - Closed Loop Control Results",
                 fontsize=14, fontweight='bold')

    axes[0].plot(t_axis, states[:, 0], 'b-', linewidth=2, label="theta (rad)")
    axes[0].axhline(x_target[0], color='r', linestyle='--',
                    linewidth=1.5, label="Target")
    axes[0].set_ylabel("Angle theta (rad)", fontsize=11)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_facecolor("#f9f9f9")

    axes[1].plot(t_axis, states[:, 1], 'g-', linewidth=2,
                 label="theta_dot (rad/s)")
    axes[1].axhline(x_target[1], color='r', linestyle='--',
                    linewidth=1.5, label="Target")
    axes[1].set_ylabel("Angular Velocity (rad/s)", fontsize=11)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_facecolor("#f9f9f9")

    t_u = t_axis[:-1]
    axes[2].step(t_u, inputs, 'purple', linewidth=2, label="Torque u")
    axes[2].axhline( 3.0, color='r', linestyle=':', linewidth=1, label="u_max")
    axes[2].axhline(-3.0, color='r', linestyle=':', linewidth=1, label="u_min")
    axes[2].set_ylabel("Torque u (Nm)", fontsize=11)
    axes[2].set_xlabel("Time (s)",      fontsize=11)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_facecolor("#f9f9f9")

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/mpc_results.png", dpi=150)
    plt.show()
    print(f"MPC results saved to {save_dir}/mpc_results.png")


# ─────────────────────────────────────────
# PLOT PHASE TRAJECTORY
# ─────────────────────────────────────────
def plot_phase_trajectory(states, x_target, save_dir="control"):
    plt.figure(figsize=(8, 7))
    plt.plot(states[:, 0], states[:, 1],
             'b-o', markersize=3, linewidth=1.5, label="MPC Trajectory")
    plt.scatter(states[0, 0], states[0, 1],
                color='green', s=150, zorder=5, label="Start")
    plt.scatter(x_target[0], x_target[1],
                color='red', s=150, marker='*', zorder=5, label="Target")
    plt.xlabel("Angle theta (rad)",               fontsize=12)
    plt.ylabel("Angular Velocity theta_dot (rad/s)", fontsize=12)
    plt.title("Phase Portrait: MPC Trajectory",   fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/phase_trajectory.png", dpi=150)
    plt.show()
    print(f"Phase trajectory saved to {save_dir}/phase_trajectory.png")


# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":

    # Resolve paths from any working directory
    SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    MODEL_PATH   = os.path.join(PROJECT_ROOT, "model", "koopman_model.pth")
    CONTROL_DIR  = os.path.join(PROJECT_ROOT, "control")

    model = load_model(MODEL_PATH, lift_dim=32)

    states, inputs, t_axis, x_target = run_closed_loop(
        model,
        x0        = np.array([np.pi * 0.6, 0.0]),
        x_target  = np.array([0.0, 0.0]),
        sim_steps = 200,
        dt        = 0.05,
        horizon   = 20,
        save_dir  = CONTROL_DIR
    )

    plot_mpc_results(states, inputs, t_axis, x_target,
                     save_dir=CONTROL_DIR)
    plot_phase_trajectory(states, x_target,
                          save_dir=CONTROL_DIR)
