import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────
# KOOPMAN AUTOENCODER ARCHITECTURE
# ─────────────────────────────────────────
# Encoder : x (state space)   -> z (lifted Koopman space)
# K matrix: z_t -> z_{t+1}    (linear dynamics in lifted space)
# Decoder : z (lifted space)  -> x (state space reconstruction)

class Encoder(nn.Module):
    def __init__(self, state_dim=2, input_dim=1, lift_dim=32):
        super(Encoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, lift_dim)
        )

    def forward(self, x, u):
        xu = torch.cat([x, u], dim=-1)
        return self.net(xu)


class Decoder(nn.Module):
    def __init__(self, lift_dim=32, state_dim=2):
        super(Decoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(lift_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, state_dim)
        )

    def forward(self, z):
        return self.net(z)


class KoopmanNetwork(nn.Module):
    def __init__(self, state_dim=2, input_dim=1, lift_dim=32):
        super(KoopmanNetwork, self).__init__()

        self.state_dim = state_dim
        self.input_dim = input_dim
        self.lift_dim  = lift_dim

        self.encoder = Encoder(state_dim, input_dim, lift_dim)
        self.decoder = Decoder(lift_dim, state_dim)

        # Koopman operator K: linear map z_t -> z_{t+1}
        self.K = nn.Linear(lift_dim, lift_dim, bias=False)

        # B matrix: control input contribution in lifted space
        self.B = nn.Linear(input_dim, lift_dim, bias=False)

    def forward(self, x, u, x_next):
        # Encode current state into lifted space
        z      = self.encoder(x, u)

        # Linear prediction in lifted space
        z_pred = self.K(z) + self.B(u)

        # Decode back to state space
        x_recon      = self.decoder(z)
        x_next_pred  = self.decoder(z_pred)

        return z, z_pred, x_recon, x_next_pred

    def encode(self, x, u):
        return self.encoder(x, u)

    def decode(self, z):
        return self.decoder(z)

    def predict_lifted(self, z, u):
        return self.K(z) + self.B(u)


# ─────────────────────────────────────────
# LOSS FUNCTION
# ─────────────────────────────────────────
def koopman_loss(x, u, x_next,
                 z, z_pred,
                 x_recon, x_next_pred,
                 alpha=1.0, beta=1.0, gamma=0.1):
    """
    Combined Koopman loss:
    L = alpha * reconstruction_loss
      + beta  * prediction_loss
      + gamma * linearity_loss
    """
    mse = nn.MSELoss()

    # Reconstruction: decoder(encoder(x)) should recover x
    loss_recon = mse(x_recon, x)

    # Prediction: decoded next state should match true next state
    loss_pred  = mse(x_next_pred, x_next)

    # Linearity: dynamics should be linear in lifted space
    loss_lin   = mse(z_pred, z.detach())

    total = alpha * loss_recon + beta * loss_pred + gamma * loss_lin
    return total, loss_recon, loss_pred, loss_lin


# ─────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────
def train_koopman(data_dir="data",
                  lift_dim=32,
                  epochs=300,
                  batch_size=256,
                  lr=1e-3,
                  save_dir="model"):

    # Load data
    X      = torch.tensor(np.load(f"{data_dir}/X.npy"),      dtype=torch.float32)
    X_next = torch.tensor(np.load(f"{data_dir}/X_next.npy"), dtype=torch.float32)
    U      = torch.tensor(np.load(f"{data_dir}/U.npy"),      dtype=torch.float32)

    dataset    = TensorDataset(X, U, X_next)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model
    model     = KoopmanNetwork(state_dim=2, input_dim=1, lift_dim=lift_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

    # Training history
    history = {
        "total": [], "recon": [], "pred": [], "lin": []
    }

    print("Starting Koopman Network Training...")
    print(f"  Lift dimension : {lift_dim}")
    print(f"  Epochs         : {epochs}")
    print(f"  Batch size     : {batch_size}")
    print(f"  Learning rate  : {lr}")
    print("-" * 50)

    for epoch in range(epochs):
        model.train()
        epoch_losses = {"total": 0, "recon": 0, "pred": 0, "lin": 0}
        num_batches  = 0

        for x_batch, u_batch, xn_batch in dataloader:
            optimizer.zero_grad()

            z, z_pred, x_recon, x_next_pred = model(x_batch, u_batch, xn_batch)

            loss, l_r, l_p, l_l = koopman_loss(
                x_batch, u_batch, xn_batch,
                z, z_pred, x_recon, x_next_pred
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_losses["total"] += loss.item()
            epoch_losses["recon"] += l_r.item()
            epoch_losses["pred"]  += l_p.item()
            epoch_losses["lin"]   += l_l.item()
            num_batches += 1

        scheduler.step()

        for k in epoch_losses:
            epoch_losses[k] /= num_batches
            history[k].append(epoch_losses[k])

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1:3d}/{epochs}]  "
                  f"Total: {epoch_losses['total']:.5f}  "
                  f"Recon: {epoch_losses['recon']:.5f}  "
                  f"Pred: {epoch_losses['pred']:.5f}  "
                  f"Lin: {epoch_losses['lin']:.5f}")

    # Save model
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{save_dir}/koopman_model.pth")
    np.save(f"{save_dir}/training_history.npy", history)
    print(f"\nModel saved to {save_dir}/koopman_model.pth")

    return model, history


# ─────────────────────────────────────────
# PLOT TRAINING CURVES
# ─────────────────────────────────────────
def plot_training_curves(history, save_dir="model"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Koopman Network Training Curves", fontsize=14, fontweight='bold')

    keys   = ["total", "recon", "pred", "lin"]
    titles = ["Total Loss", "Reconstruction Loss", "Prediction Loss", "Linearity Loss"]
    colors = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a"]

    for ax, key, title, color in zip(axes.flat, keys, titles, colors):
        ax.plot(history[key], color=color, linewidth=2)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#f9f9f9")

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/training_curves.png", dpi=150)
    plt.show()
    print(f"Training curves saved to {save_dir}/training_curves.png")


# ─────────────────────────────────────────
# VALIDATE KOOPMAN PREDICTION
# ─────────────────────────────────────────
def validate_koopman(model, data_dir="data", steps=100, save_dir="model"):
    model.eval()

    X      = np.load(f"{data_dir}/X.npy")
    X_next = np.load(f"{data_dir}/X_next.npy")
    U      = np.load(f"{data_dir}/U.npy")

    x0    = torch.tensor(X[0:1], dtype=torch.float32)
    u_seq = torch.tensor(U[:steps], dtype=torch.float32)

    true_states = [X[0]]
    pred_states = [X[0]]

    with torch.no_grad():
        x_current = x0
        z_current = model.encode(x_current, u_seq[0:1])

        for t in range(steps):
            u_t   = u_seq[t:t+1]
            z_next = model.predict_lifted(z_current, u_t)
            x_next = model.decode(z_next)

            pred_states.append(x_next.squeeze().numpy())
            true_states.append(X_next[t])

            z_current = z_next

    pred_states = np.array(pred_states)
    true_states = np.array(true_states)
    t_axis      = np.arange(steps + 1) * 0.05

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    fig.suptitle("Koopman Prediction vs True Trajectory", fontsize=14, fontweight='bold')

    labels = ["Angle theta (rad)", "Angular Velocity theta_dot (rad/s)"]
    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(t_axis, true_states[:, i], 'b-',  linewidth=2, label="True")
        ax.plot(t_axis, pred_states[:, i], 'r--', linewidth=2, label="Koopman Prediction")
        ax.set_ylabel(label, fontsize=11)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#f9f9f9")

    axes[-1].set_xlabel("Time (s)", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/koopman_validation.png", dpi=150)
    plt.show()
    print(f"Validation plot saved to {save_dir}/koopman_validation.png")

    return pred_states, true_states


# ─────────────────────────────────────────
# LOAD TRAINED MODEL
# ─────────────────────────────────────────
def load_model(model_path="model/koopman_model.pth", lift_dim=32):
    model = KoopmanNetwork(state_dim=2, input_dim=1, lift_dim=lift_dim)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    print(f"Model loaded from {model_path}")
    return model


# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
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
