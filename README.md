# Koopman Operator Learning with Neural Networks for Nonlinear System Linearization and Predictive Control

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red?style=flat-square&logo=pytorch)
![CVXPY](https://img.shields.io/badge/CVXPY-1.3-green?style=flat-square)
![Dash](https://img.shields.io/badge/Plotly_Dash-2.0-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## Overview

This project implements a complete pipeline for **data-driven control of nonlinear dynamical systems** using the Koopman operator framework combined with Model Predictive Control (MPC). The nonlinear pendulum system is used as the benchmark environment.

The core idea is to learn a neural network that **lifts** the nonlinear system into a higher-dimensional space where the dynamics become linear. A linear MPC controller is then applied in this lifted space, enabling efficient and constraint-satisfying control of the originally nonlinear system.

This work sits at the intersection of:
- Koopman operator theory and dynamical systems
- Deep learning for system identification
- Convex optimization and model predictive control

---

## Project Architecture

```
koopman-mpc/
│
├── data/
│   └── pendulum_data.py         # Nonlinear pendulum simulation and data generation
│
├── model/
│   └── koopman_network.py       # Koopman autoencoder neural network (PyTorch)
│
├── control/
│   └── mpc_controller.py        # MPC controller in Koopman lifted space (CVXPY)
│
├── dashboard/
│   └── app.py                   # Interactive Plotly Dash dashboard
│
├── utils/
│   └── helpers.py               # Utility functions
│
├── main.py                      # Master run script
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # Project documentation
```

---

## System Description

The controlled system is a **torque-driven nonlinear pendulum** governed by:

```
theta_ddot = -(g/L) * sin(theta) - (b / m*L^2) * theta_dot + (1 / m*L^2) * u
```

Where:
- `theta` = pendulum angle (rad)
- `theta_dot` = angular velocity (rad/s)
- `u` = applied torque (Nm), constrained to [-3, 3]
- `g = 9.81` m/s², `L = 1.0` m, `m = 1.0` kg, `b = 0.1` (damping)

The control objective is to drive the pendulum from any initial condition to the upright equilibrium `[theta, theta_dot] = [0, 0]`.

---

## Methodology

### Phase 1: Data Generation

Random trajectories are simulated from diverse initial conditions across the full state space. Each trajectory applies random torque inputs to excite the full nonlinear dynamics. Small Gaussian noise is added to simulate real sensor measurements.

```
Number of trajectories  : 300
Steps per trajectory    : 50
Total training samples  : 15,000
Time step (dt)          : 0.05 s
Noise standard dev      : 0.01
```

### Phase 2: Koopman Autoencoder Training

The Koopman network learns three things simultaneously:

**Encoder** maps the state and input into a 32-dimensional lifted space:
```
phi : (x, u) -> z    where z is in R^32
```

**Linear Koopman dynamics** propagate the lifted state forward in time:
```
z(t+1) = K * z(t) + B * u(t)
```

**Decoder** maps the lifted state back to the physical state space:
```
psi : z -> x
```

The combined training loss is:

```
L = alpha * L_reconstruction + beta * L_prediction + gamma * L_linearity

L_reconstruction = || psi(phi(x, u)) - x ||^2
L_prediction     = || psi(K*phi(x,u) + B*u) - x_next ||^2
L_linearity      = || K*phi(x,u) + B*u - phi(x,u) ||^2
```

Network architecture:

```
Encoder  : [x, u] (3) -> Linear(128) -> Tanh -> Linear(128) -> Tanh -> Linear(64) -> Tanh -> Linear(32)
K matrix : Linear(32 -> 32, no bias)
B matrix : Linear(1  -> 32, no bias)
Decoder  : Linear(32) -> Tanh -> Linear(64) -> Tanh -> Linear(128) -> Tanh -> Linear(2)
```

Training configuration:

```
Optimizer    : Adam (weight decay = 1e-5)
Learning rate: 1e-3 with StepLR decay (gamma=0.5 every 100 epochs)
Epochs       : 300
Batch size   : 256
Lift dim     : 32
```

### Phase 3: Koopman MPC

At each time step, the MPC solves the following quadratic program in the lifted space:

```
Minimize    sum_{t=0}^{N-1} [ (z_t - z_ref)^T Q (z_t - z_ref) + u_t^T R u_t ]
            + (z_N - z_ref)^T P (z_N - z_ref)

Subject to  z_{t+1} = K * z_t + B * u_t      (Koopman linear dynamics)
            -3 <= u_t <= 3                     (Input constraints)
            z_0 = phi(x_current, 0)            (Initial condition)
```

MPC configuration:

```
Prediction horizon : 20 steps
Q (state cost)     : 10 * I_32
R (input cost)     : 0.01 * I_1
P (terminal cost)  : 50 * I_32
Solver             : OSQP (via CVXPY)
Simulation steps   : 200
```

---

## Results

### Training Convergence

All four loss components converge successfully within 300 epochs:

| Loss Component    | Initial Value | Final Value |
|-------------------|---------------|-------------|
| Total Loss        | ~4.2          | ~0.001      |
| Reconstruction    | ~2.0          | ~0.0002     |
| Prediction        | ~2.1          | ~0.0005     |
| Linearity         | ~0.8          | ~0.004      |

### Closed-Loop MPC Performance

| Metric            | Value   |
|-------------------|---------|
| Training Samples  | 15,000  |
| Training Epochs   | 300     |
| Final Error       | 0.4124  |
| Mean Error        | 1.8988  |
| Max Control Input | 3.0 Nm  |
| MPC Converged     | Yes     |

The phase portrait shows the system trajectory spiraling inward toward the target equilibrium, demonstrating effective energy dissipation and convergence under the Koopman MPC controller.

---

## Interactive Dashboard

The project includes a full **Plotly Dash** dashboard with four tabs:

| Tab | Content |
|-----|---------|
| Data Exploration | Phase portrait of training data, sample trajectories |
| Network Training | Four loss curves showing Koopman network convergence |
| MPC Controller | Closed-loop angle, velocity, torque plots and phase trajectory |
| Performance Analysis | Final error, mean error, max control input, convergence status |

---

## Installation

**Step 1: Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/koopman-mpc.git
cd koopman-mpc
```

**Step 2: Create conda environment**
```bash
conda create -n koopman_mpc python=3.10 -y
conda activate koopman_mpc
```

**Step 3: Install dependencies**
```bash
pip install -r requirements.txt
```

---

## Usage

**Run the full pipeline (data + training + MPC + dashboard):**
```bash
python main.py
```

**Or run each phase individually:**

```bash
# Phase 1: Generate pendulum data
python data/pendulum_data.py

# Phase 2: Train Koopman network
python model/koopman_network.py

# Phase 3: Run MPC controller
python control/mpc_controller.py

# Phase 4: Launch dashboard
python dashboard/app.py
```

Then open your browser at `http://127.0.0.1:8050`

---

## Dependencies

| Library      | Purpose                          |
|--------------|----------------------------------|
| PyTorch      | Koopman autoencoder training     |
| CVXPY        | MPC quadratic programming solver |
| NumPy/SciPy  | Numerical computation            |
| Plotly Dash  | Interactive web dashboard        |
| Matplotlib   | Static plot generation           |
| Gymnasium    | Environment interface            |
| Scikit-learn | Data utilities                   |

---

## Key Concepts

**Koopman Operator Theory**
The Koopman operator is an infinite-dimensional linear operator that acts on observable functions of the state space. By learning a finite-dimensional approximation using neural networks, nonlinear dynamics can be represented exactly in a higher-dimensional linear space, enabling the use of powerful linear control techniques.

**Model Predictive Control**
MPC solves a finite-horizon optimal control problem at each time step using the current system state as the initial condition. Only the first control input of the optimal sequence is applied, and the optimization is repeated at the next step. This receding horizon approach gives MPC robustness to model mismatch and disturbances.

**Koopman MPC**
By combining both frameworks, the nonlinear system is lifted into a linear space where standard convex MPC formulations apply directly. The resulting optimization problem is a quadratic program solvable in milliseconds, making it suitable for real-time control applications.

---

## References

- Koopman, B.O. (1931). Hamiltonian systems and transformation in Hilbert space.
- Brunton, S.L., Brunton, B.W., Proctor, J.L., Kaiser, E., & Kutz, J.N. (2017). Chaos as an intermittently forced linear system.
- Williams, M.O., Kevrekidis, I.G., & Rowley, C.W. (2015). A data-driven approximation of the Koopman operator.
- Lusch, B., Kutz, J.N., & Brunton, S.L. (2018). Deep learning for universal linear embeddings of nonlinear dynamics.
- Mayne, D.Q. (2014). Model predictive control: Recent developments and future promise.

---

## License

This project is licensed under the MIT License.

---

## Author

Built as part of advanced research in data-driven control systems, combining deep learning and optimal control theory.
