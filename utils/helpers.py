import numpy as np
import torch
import os

# ─────────────────────────────────────────
# NORMALIZE / DENORMALIZE DATA
# ─────────────────────────────────────────
def normalize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0) + 1e-8
    return (X - mean) / std, mean, std

def denormalize(X_norm, mean, std):
    return X_norm * std + mean


# ─────────────────────────────────────────
# COMPUTE TRACKING ERROR
# ─────────────────────────────────────────
def tracking_error(states, target):
    errors = np.linalg.norm(states - target, axis=1)
    return errors


# ─────────────────────────────────────────
# SAVE AND LOAD NUMPY ARRAYS
# ─────────────────────────────────────────
def save_results(save_dir, **kwargs):
    os.makedirs(save_dir, exist_ok=True)
    for name, arr in kwargs.items():
        np.save(f"{save_dir}/{name}.npy", arr)
    print(f"Results saved to {save_dir}/")

def load_results(save_dir, *names):
    results = {}
    for name in names:
        path = f"{save_dir}/{name}.npy"
        if os.path.exists(path):
            results[name] = np.load(path, allow_pickle=True)
        else:
            print(f"Warning: {path} not found.")
    return results


# ─────────────────────────────────────────
# PRINT PROJECT SUMMARY
# ─────────────────────────────────────────
def print_summary():
    print("=" * 60)
    print("  Koopman Operator Learning with Neural Networks")
    print("  for Nonlinear System Linearization and MPC")
    print("=" * 60)
    print("  Phase 1: Pendulum Data Generation")
    print("  Phase 2: Koopman Autoencoder Training (PyTorch)")
    print("  Phase 3: MPC in Koopman Lifted Space (CVXPY)")
    print("  Phase 4: Plotly Dash Dashboard")
    print("=" * 60)
