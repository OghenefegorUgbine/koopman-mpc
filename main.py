import os
import sys

# ─────────────────────────────────────────
# KOOPMAN OPERATOR LEARNING WITH MPC
# Master Run Script
# ─────────────────────────────────────────

from utils.helpers import print_summary

print_summary()

# ─────────────────────────────────────────
# PHASE 1: GENERATE PENDULUM DATA
# ─────────────────────────────────────────
print("\n[PHASE 1] Generating Pendulum Training Data...")
from data.pendulum_data import generate_data, visualize_data, plot_phase_portrait

X, X_next, U = generate_data(
    num_trajectories=300,
    trajectory_length=50,
    dt=0.05,
    noise_std=0.01,
    save=True
)
visualize_data(X, U, num_samples=5)
plot_phase_portrait(X)
print("[PHASE 1] Done.\n")


# ─────────────────────────────────────────
# PHASE 2: TRAIN KOOPMAN NEURAL NETWORK
# ─────────────────────────────────────────
print("[PHASE 2] Training Koopman Autoencoder Network...")
from model.koopman_network import train_koopman, plot_training_curves, validate_koopman

model, history = train_koopman(
    data_dir="data",
    lift_dim=32,
    epochs=300,
    batch_size=256,
    lr=1e-3,
    save_dir="model"
)
plot_training_curves(history, save_dir="model")
validate_koopman(model, data_dir="data", steps=100, save_dir="model")
print("[PHASE 2] Done.\n")


# ─────────────────────────────────────────
# PHASE 3: RUN MPC CONTROLLER
# ─────────────────────────────────────────
print("[PHASE 3] Running Koopman MPC Controller...")
import numpy as np
from control.mpc_controller import (run_closed_loop,
                                     plot_mpc_results,
                                     plot_phase_trajectory)

states, inputs, t_axis, x_target = run_closed_loop(
    model,
    x0       = np.array([np.pi * 0.8, 0.0]),
    x_target = np.array([0.0, 0.0]),
    sim_steps=150,
    dt=0.05,
    horizon=15
)
plot_mpc_results(states, inputs, t_axis, x_target)
plot_phase_trajectory(states, x_target)
print("[PHASE 3] Done.\n")


# ─────────────────────────────────────────
# PHASE 4: LAUNCH DASHBOARD
# ─────────────────────────────────────────
print("[PHASE 4] Launching Plotly Dash Dashboard...")
print("Open your browser at: http://127.0.0.1:8050\n")
from dashboard.app import create_app

app = create_app()
app.run(debug=False)
