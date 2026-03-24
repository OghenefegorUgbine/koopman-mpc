import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import os
import sys

# ─────────────────────────────────────────
# FIX: Always resolve paths relative to
# the koopman/ project root folder
# ─────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))   # koopman/dashboard/
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)                  # koopman/

DATA_DIR    = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR   = os.path.join(PROJECT_ROOT, "model")
CONTROL_DIR = os.path.join(PROJECT_ROOT, "control")

sys.path.insert(0, PROJECT_ROOT)


# ─────────────────────────────────────────
# LOAD ALL RESULTS
# ─────────────────────────────────────────
def load_all_results():
    results = {}

    try:
        if os.path.exists(os.path.join(DATA_DIR, "X.npy")):
            results["X"]      = np.load(os.path.join(DATA_DIR, "X.npy"))
            results["X_next"] = np.load(os.path.join(DATA_DIR, "X_next.npy"))
            results["U"]      = np.load(os.path.join(DATA_DIR, "U.npy"))
            print(f"  Data loaded     : {results['X'].shape[0]} samples")
    except Exception as e:
        print(f"  Data load error : {e}")

    try:
        hist_path = os.path.join(MODEL_DIR, "training_history.npy")
        if os.path.exists(hist_path):
            results["history"] = np.load(hist_path, allow_pickle=True).item()
            print(f"  History loaded  : {len(results['history']['total'])} epochs")
    except Exception as e:
        print(f"  History load error : {e}")

    try:
        if os.path.exists(os.path.join(CONTROL_DIR, "states.npy")):
            results["states"] = np.load(os.path.join(CONTROL_DIR, "states.npy"))
            results["inputs"] = np.load(os.path.join(CONTROL_DIR, "inputs.npy"))
            print(f"  MPC states loaded : {results['states'].shape[0]} steps")
    except Exception as e:
        print(f"  MPC load error : {e}")

    return results


# ─────────────────────────────────────────
# FIGURE BUILDERS
# ─────────────────────────────────────────
def build_phase_portrait(X):
    magnitudes = np.linalg.norm(X, axis=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=X[:, 0], y=X[:, 1],
        mode='markers',
        marker=dict(size=2, color=magnitudes, colorscale='Plasma',
                    showscale=True, colorbar=dict(title="Magnitude")),
        name="Training Data"
    ))
    fig.update_layout(
        title="Phase Portrait of Training Data",
        xaxis_title="Angle theta (rad)",
        yaxis_title="Angular Velocity theta_dot (rad/s)",
        plot_bgcolor="#f9f9f9",
        paper_bgcolor="white",
        height=430
    )
    return fig


def build_sample_trajectories(X, U, num=5):
    traj_len = 50
    dt       = 0.05
    colors   = ['#e63946', '#457b9d', '#2a9d8f', '#e9c46a', '#a8dadc']

    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=["Angle theta (rad)", "Control Input u (Nm)"],
                        shared_xaxes=True)

    for i in range(num):
        s = i * traj_len
        e = s + traj_len
        t = np.arange(traj_len) * dt
        fig.add_trace(go.Scatter(x=t, y=X[s:e, 0],
                                 mode='lines',
                                 line=dict(color=colors[i], width=1.8),
                                 name=f"Traj {i+1}"), row=1, col=1)
        fig.add_trace(go.Scatter(x=t, y=U[s:e, 0],
                                 mode='lines',
                                 line=dict(color=colors[i], width=1.8),
                                 showlegend=False), row=2, col=1)

    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_layout(
        title="Sample Training Trajectories",
        height=500,
        plot_bgcolor="#f9f9f9",
        paper_bgcolor="white"
    )
    return fig


def build_training_curves(history):
    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["Total Loss", "Reconstruction Loss",
                                        "Prediction Loss", "Linearity Loss"])
    keys      = ["total", "recon", "pred", "lin"]
    colors    = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a"]
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]

    for key, color, (r, c) in zip(keys, colors, positions):
        vals = history.get(key, [])
        fig.add_trace(go.Scatter(
            y=vals, mode='lines',
            line=dict(color=color, width=2),
            name=key.capitalize()
        ), row=r, col=c)

    fig.update_layout(
        title="Koopman Network Training Loss Curves",
        height=520,
        plot_bgcolor="#f9f9f9",
        paper_bgcolor="white",
        showlegend=False
    )
    return fig


def build_mpc_results(states, inputs, x_target=None):
    dt     = 0.05
    t_full = np.arange(len(states)) * dt
    t_u    = np.arange(len(inputs)) * dt

    fig = make_subplots(rows=3, cols=1,
                        subplot_titles=["Pendulum Angle theta (rad)",
                                        "Angular Velocity theta_dot (rad/s)",
                                        "Control Torque u (Nm)"],
                        shared_xaxes=True,
                        vertical_spacing=0.1)

    fig.add_trace(go.Scatter(x=t_full, y=states[:, 0],
                             mode='lines', line=dict(color='#457b9d', width=2.5),
                             name="theta"), row=1, col=1)
    if x_target is not None:
        fig.add_hline(y=x_target[0], line=dict(color='red', dash='dash', width=1.5),
                      row=1, col=1)

    fig.add_trace(go.Scatter(x=t_full, y=states[:, 1],
                             mode='lines', line=dict(color='#2a9d8f', width=2.5),
                             name="theta_dot"), row=2, col=1)
    if x_target is not None:
        fig.add_hline(y=x_target[1], line=dict(color='red', dash='dash', width=1.5),
                      row=2, col=1)

    fig.add_trace(go.Scatter(x=t_u, y=inputs,
                             mode='lines', line=dict(color='#e63946', width=2.5),
                             name="u"), row=3, col=1)
    fig.add_hline(y=2.0,  line=dict(color='gray', dash='dot'), row=3, col=1)
    fig.add_hline(y=-2.0, line=dict(color='gray', dash='dot'), row=3, col=1)

    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig.update_layout(
        title="Koopman MPC - Closed Loop Simulation Results",
        height=680,
        plot_bgcolor="#f9f9f9",
        paper_bgcolor="white"
    )
    return fig


def build_phase_trajectory(states, x_target=None):
    colors = np.linspace(0, 1, len(states))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=states[:, 0], y=states[:, 1],
        mode='lines+markers',
        marker=dict(size=4, color=colors, colorscale='Blues', showscale=False),
        line=dict(color='#457b9d', width=2),
        name="MPC Trajectory"
    ))
    fig.add_trace(go.Scatter(
        x=[states[0, 0]], y=[states[0, 1]],
        mode='markers',
        marker=dict(size=14, color='green', symbol='circle'),
        name="Start"
    ))
    if x_target is not None:
        fig.add_trace(go.Scatter(
            x=[x_target[0]], y=[x_target[1]],
            mode='markers',
            marker=dict(size=18, color='red', symbol='star'),
            name="Target"
        ))
    fig.update_layout(
        title="Phase Portrait: MPC Closed-Loop Trajectory",
        xaxis_title="Angle theta (rad)",
        yaxis_title="Angular Velocity theta_dot (rad/s)",
        plot_bgcolor="#f9f9f9",
        paper_bgcolor="white",
        height=450
    )
    return fig


def build_tracking_error(states, x_target):
    errors = np.linalg.norm(states - x_target, axis=1)
    dt     = 0.05
    t_axis = np.arange(len(errors)) * dt
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t_axis, y=errors,
        mode='lines', fill='tozeroy',
        line=dict(color='#e9c46a', width=2.5),
        fillcolor='rgba(233,196,106,0.2)',
        name="Tracking Error"
    ))
    fig.update_layout(
        title="State Tracking Error Over Time",
        xaxis_title="Time (s)",
        yaxis_title="Error Norm",
        plot_bgcolor="#f9f9f9",
        paper_bgcolor="white",
        height=370
    )
    return fig


# ─────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────
def card(children):
    return html.Div(style={
        "backgroundColor": "white",
        "borderRadius": "12px",
        "padding": "16px",
        "boxShadow": "0 2px 10px rgba(0,0,0,0.08)",
        "marginBottom": "20px"
    }, children=[children])


def stat_card(label, value, color):
    return html.Div(style={
        "backgroundColor": "white",
        "borderRadius": "10px",
        "padding": "18px 24px",
        "boxShadow": "0 2px 8px rgba(0,0,0,0.07)",
        "borderLeft": f"5px solid {color}",
        "flex": "1"
    }, children=[
        html.P(label, style={"margin": "0", "fontSize": "11px",
                              "color": "#888", "textTransform": "uppercase",
                              "letterSpacing": "0.5px"}),
        html.H3(value, style={"margin": "6px 0 0", "fontSize": "24px",
                               "color": color, "fontWeight": "bold"})
    ])


# ─────────────────────────────────────────
# CREATE APP
# ─────────────────────────────────────────
def create_app():
    print("\nLoading project data...")
    results  = load_all_results()
    x_target = np.array([0.0, 0.0])

    has_data    = "X"       in results
    has_history = "history" in results
    has_mpc     = "states"  in results

    n_samples = f"{len(results['X']):,}"               if has_data    else "N/A"
    n_epochs  = f"{len(results['history']['total'])}"  if has_history else "N/A"
    final_err = f"{np.linalg.norm(results['states'][-1] - x_target):.4f}" \
                if has_mpc else "N/A"
    converged = ("Yes" if float(np.linalg.norm(
                 results['states'][-1] - x_target)) < 0.5
                 else "No") if has_mpc else "N/A"

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.title = "Koopman MPC Dashboard"

    app.layout = html.Div(style={
        "fontFamily": "'Segoe UI', Arial, sans-serif",
        "backgroundColor": "#f0f2f5",
        "minHeight": "100vh"
    }, children=[

        # ── HEADER ──
        html.Div(style={
            "background": "linear-gradient(135deg, #1d3557 0%, #457b9d 100%)",
            "padding": "30px 44px",
            "color": "white"
        }, children=[
            html.H1("Koopman Operator Neural Network + MPC",
                    style={"margin": "0", "fontSize": "26px", "fontWeight": "700"}),
            html.P("Nonlinear System Linearization and Predictive Control Dashboard",
                   style={"margin": "8px 0 0", "fontSize": "14px", "opacity": "0.82"})
        ]),

        # ── STAT CARDS ──
        html.Div(style={
            "display": "flex", "gap": "18px",
            "padding": "28px 44px 0"
        }, children=[
            stat_card("Training Samples", n_samples,  "#457b9d"),
            stat_card("Training Epochs",  n_epochs,   "#2a9d8f"),
            stat_card("Final Error",      final_err,  "#e63946"),
            stat_card("MPC Converged",    converged,  "#e9c46a"),
        ]),

        # ── TABS ──
        html.Div(style={"padding": "28px 44px"}, children=[
            dcc.Tabs(id="tabs", value="tab-data",
                     colors={"border": "#ddd", "primary": "#457b9d",
                              "background": "#f0f2f5"},
                     style={"marginBottom": "20px"},
                     children=[
                dcc.Tab(label="Data Exploration",    value="tab-data",
                        style={"fontWeight": "600"},
                        selected_style={"fontWeight": "700",
                                        "borderTop": "3px solid #457b9d"}),
                dcc.Tab(label="Network Training",    value="tab-train",
                        style={"fontWeight": "600"},
                        selected_style={"fontWeight": "700",
                                        "borderTop": "3px solid #2a9d8f"}),
                dcc.Tab(label="MPC Controller",      value="tab-mpc",
                        style={"fontWeight": "600"},
                        selected_style={"fontWeight": "700",
                                        "borderTop": "3px solid #e63946"}),
                dcc.Tab(label="Performance Analysis", value="tab-analysis",
                        style={"fontWeight": "600"},
                        selected_style={"fontWeight": "700",
                                        "borderTop": "3px solid #e9c46a"}),
            ]),
            html.Div(id="tab-content")
        ])
    ])

    @app.callback(Output("tab-content", "children"),
                  Input("tabs", "value"))
    def render_tab(tab):

        if tab == "tab-data":
            if not has_data:
                return html.P("Run pendulum_data.py first.",
                              style={"padding": "20px", "color": "red"})
            return html.Div([
                html.Div(style={"display": "grid",
                                "gridTemplateColumns": "1fr 1fr",
                                "gap": "20px"}, children=[
                    card(dcc.Graph(figure=build_phase_portrait(results["X"]))),
                    card(dcc.Graph(figure=build_sample_trajectories(
                        results["X"], results["U"]))),
                ])
            ])

        elif tab == "tab-train":
            if not has_history:
                return html.P("Run koopman_network.py first.",
                              style={"padding": "20px", "color": "red"})
            return html.Div([
                card(dcc.Graph(figure=build_training_curves(results["history"]))),
            ])

        elif tab == "tab-mpc":
            if not has_mpc:
                return html.P("Run mpc_controller.py first.",
                              style={"padding": "20px", "color": "red"})
            return html.Div([
                card(dcc.Graph(figure=build_mpc_results(
                    results["states"], results["inputs"], x_target))),
                html.Div(style={"display": "grid",
                                "gridTemplateColumns": "1fr 1fr",
                                "gap": "20px"}, children=[
                    card(dcc.Graph(figure=build_phase_trajectory(
                        results["states"], x_target))),
                    card(dcc.Graph(figure=build_tracking_error(
                        results["states"], x_target))),
                ])
            ])

        elif tab == "tab-analysis":
            if not has_mpc:
                return html.P("Run mpc_controller.py first.",
                              style={"padding": "20px", "color": "red"})
            states = results["states"]
            inputs = results["inputs"]
            errors = np.linalg.norm(states - x_target, axis=1)
            f_err  = float(errors[-1])
            m_err  = float(np.mean(errors))
            max_u  = float(np.max(np.abs(inputs)))
            conv   = "Yes" if f_err < 0.5 else "No"

            return html.Div([
                html.Div(style={"display": "flex", "gap": "18px",
                                "marginBottom": "20px"}, children=[
                    stat_card("Final Error", f"{f_err:.4f}", "#e63946"),
                    stat_card("Mean Error",  f"{m_err:.4f}", "#457b9d"),
                    stat_card("Max |u|",     f"{max_u:.4f}", "#2a9d8f"),
                    stat_card("Converged",   conv,           "#e9c46a"),
                ]),
                card(dcc.Graph(figure=build_tracking_error(states, x_target))),
                card(dcc.Graph(figure=build_phase_trajectory(states, x_target))),
            ])

        return html.P("Select a tab.")

    return app


# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Koopman MPC Dashboard")
    print("=" * 55)
    print(f"  Project root : {PROJECT_ROOT}")
    print(f"  Data dir     : {DATA_DIR}")
    print(f"  Model dir    : {MODEL_DIR}")
    print(f"  Control dir  : {CONTROL_DIR}")
    print("=" * 55)

    app = create_app()
    print("\nDashboard running at: http://127.0.0.1:8050")
    app.run(debug=False)
