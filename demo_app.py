"""Streamlit demo application for adaptive control visualization."""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from adaptive_control.controllers.adaptive_controllers import create_controller
from adaptive_control.utils.config import ExperimentConfig
from adaptive_control.utils.evaluation import (
    BenchmarkSuite,
    ControlEvaluator,
    create_reference_trajectory,
)
from adaptive_control.utils.simulation import create_environment

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Adaptive Control Demo",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def main() -> None:
    """Main Streamlit application."""
    # Header
    st.markdown('<h1 class="main-header">🤖 Adaptive Control Demo</h1>', unsafe_allow_html=True)
    
    # Safety disclaimer
    st.markdown("""
    <div class="warning-box">
    <h3>⚠️ Safety Disclaimer</h3>
    <p><strong>This is a research/educational tool only.</strong> Do not use on real hardware without 
    expert review and proper safety measures. This implementation is for simulation and learning purposes.</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Controller selection
    controller_type = st.sidebar.selectbox(
        "Controller Type",
        ["simple", "mrac", "robust", "learning"],
        help="Select the adaptive control algorithm"
    )
    
    # Environment selection
    environment_type = st.sidebar.selectbox(
        "Environment",
        ["double_integrator", "pendulum", "two_link_arm", "quadrotor"],
        help="Select the simulation environment"
    )
    
    # Reference trajectory
    reference_type = st.sidebar.selectbox(
        "Reference Trajectory",
        ["step", "sinusoid", "ramp", "chirp"],
        help="Select the reference trajectory type"
    )
    
    # Simulation parameters
    st.sidebar.subheader("Simulation Parameters")
    trial_duration = st.sidebar.slider("Trial Duration (s)", 1.0, 30.0, 10.0)
    dt = st.sidebar.slider("Time Step (s)", 0.001, 0.1, 0.01)
    
    # Controller parameters
    st.sidebar.subheader("Controller Parameters")
    initial_gain = st.sidebar.slider("Initial Gain", 0.1, 5.0, 1.0)
    adaptation_rate = st.sidebar.slider("Adaptation Rate", 0.001, 0.1, 0.01)
    damping = st.sidebar.slider("Damping", 0.01, 1.0, 0.1)
    
    # Reference parameters
    st.sidebar.subheader("Reference Parameters")
    amplitude = st.sidebar.slider("Amplitude", 0.1, 5.0, 1.0)
    frequency = st.sidebar.slider("Frequency (Hz)", 0.1, 2.0, 0.5)
    
    # Benchmark options
    st.sidebar.subheader("Benchmark Options")
    run_benchmark = st.sidebar.checkbox("Run Benchmark", value=False)
    num_trials = st.sidebar.slider("Number of Trials", 1, 20, 5)
    
    # Run simulation button
    if st.sidebar.button("🚀 Run Simulation", type="primary"):
        run_simulation(
            controller_type=controller_type,
            environment_type=environment_type,
            reference_type=reference_type,
            trial_duration=trial_duration,
            dt=dt,
            initial_gain=initial_gain,
            adaptation_rate=adaptation_rate,
            damping=damping,
            amplitude=amplitude,
            frequency=frequency,
            run_benchmark=run_benchmark,
            num_trials=num_trials,
        )


def run_simulation(
    controller_type: str,
    environment_type: str,
    reference_type: str,
    trial_duration: float,
    dt: float,
    initial_gain: float,
    adaptation_rate: float,
    damping: float,
    amplitude: float,
    frequency: float,
    run_benchmark: bool,
    num_trials: int,
) -> None:
    """Run the adaptive control simulation."""
    
    with st.spinner("Running simulation..."):
        try:
            if run_benchmark:
                results = run_benchmark_simulation(
                    environment_type=environment_type,
                    reference_type=reference_type,
                    trial_duration=trial_duration,
                    dt=dt,
                    amplitude=amplitude,
                    frequency=frequency,
                    num_trials=num_trials,
                )
                display_benchmark_results(results)
            else:
                results = run_single_simulation(
                    controller_type=controller_type,
                    environment_type=environment_type,
                    reference_type=reference_type,
                    trial_duration=trial_duration,
                    dt=dt,
                    initial_gain=initial_gain,
                    adaptation_rate=adaptation_rate,
                    damping=damping,
                    amplitude=amplitude,
                    frequency=frequency,
                )
                display_single_results(results)
                
        except Exception as e:
            st.error(f"Simulation failed: {str(e)}")
            logger.error(f"Simulation error: {e}")


def run_single_simulation(
    controller_type: str,
    environment_type: str,
    reference_type: str,
    trial_duration: float,
    dt: float,
    initial_gain: float,
    adaptation_rate: float,
    damping: float,
    amplitude: float,
    frequency: float,
) -> Dict[str, Any]:
    """Run a single simulation."""
    
    # Create controller
    controller = create_controller(
        controller_type=controller_type,
        state_dim=2,
        control_dim=1,
        dt=dt,
        device="cpu",
        seed=42,
        initial_gain=initial_gain,
        adaptation_rate=adaptation_rate,
        damping=damping,
    )
    
    # Create environment
    environment = create_environment(
        env_type=environment_type,
        dt=dt,
        device="cpu",
        seed=42,
    )
    
    # Create reference trajectory
    reference_func = create_reference_trajectory(
        trajectory_type=reference_type,
        amplitude=amplitude,
        frequency=frequency,
    )
    
    # Run simulation
    time = np.arange(0, trial_duration, dt)
    reference = reference_func(time)
    
    environment.reset()
    controller.reset()
    
    state_history = []
    control_history = []
    error_history = []
    
    for i, t in enumerate(time):
        current_state = environment.state
        ref = reference[i] if len(reference.shape) > 1 else reference[i]
        
        control = controller.compute_control(current_state, ref)
        error = ref - current_state
        controller.update_parameters(current_state, control, error)
        
        environment.step(control)
        
        state_history.append(current_state.copy())
        control_history.append(control.copy())
        error_history.append(error.copy())
    
    # Evaluate performance
    evaluator = ControlEvaluator(dt=dt)
    metrics = evaluator.evaluate(
        time,
        np.array(state_history),
        np.array(reference),
        np.array(control_history),
        controller.parameter_history,
    )
    
    return {
        "time": time,
        "state": np.array(state_history),
        "reference": np.array(reference),
        "control": np.array(control_history),
        "error": np.array(error_history),
        "metrics": metrics.to_dict(),
        "controller_type": controller_type,
        "environment_type": environment_type,
    }


def run_benchmark_simulation(
    environment_type: str,
    reference_type: str,
    trial_duration: float,
    dt: float,
    amplitude: float,
    frequency: float,
    num_trials: int,
) -> Dict[str, Any]:
    """Run benchmark simulation."""
    
    # Create environment
    environment = create_environment(
        env_type=environment_type,
        dt=dt,
        device="cpu",
        seed=42,
    )
    
    # Create reference trajectory
    reference_func = create_reference_trajectory(
        trajectory_type=reference_type,
        amplitude=amplitude,
        frequency=frequency,
    )
    
    # Create controllers
    controllers = []
    controller_types = ["simple", "mrac", "robust", "learning"]
    
    for controller_type in controller_types:
        controller = create_controller(
            controller_type=controller_type,
            state_dim=2,
            control_dim=1,
            dt=dt,
            device="cpu",
            seed=42,
        )
        controllers.append(controller)
    
    # Run benchmark
    benchmark_suite = BenchmarkSuite(
        evaluator=ControlEvaluator(dt=dt),
        num_trials=num_trials,
        seed=42,
    )
    
    benchmark_results = benchmark_suite.compare_controllers(
        controllers,
        environment,
        reference_func,
        trial_duration=trial_duration,
    )
    
    return {
        "benchmark_results": benchmark_results,
        "controller_types": controller_types,
        "environment_type": environment_type,
    }


def display_single_results(results: Dict[str, Any]) -> None:
    """Display results from single simulation."""
    
    st.header("Simulation Results")
    
    # Metrics
    st.subheader("Performance Metrics")
    metrics = results["metrics"]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("RMSE", f"{metrics['rmse']:.4f}")
        st.metric("MAE", f"{metrics['mae']:.4f}")
    
    with col2:
        st.metric("Max Error", f"{metrics['max_error']:.4f}")
        st.metric("Settling Time", f"{metrics['settling_time']:.2f}s")
    
    with col3:
        st.metric("Overshoot", f"{metrics['overshoot']:.2%}")
        st.metric("Control Effort", f"{metrics['control_effort']:.2f}")
    
    with col4:
        st.metric("Tracking Performance", f"{metrics['tracking_performance']:.2f}")
        st.metric("Adaptation Speed", f"{metrics['adaptation_speed']:.4f}")
    
    # Plots
    st.subheader("Simulation Plots")
    
    time = results["time"]
    state = results["state"]
    reference = results["reference"]
    control = results["control"]
    error = results["error"]
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("State Tracking", "Control Signal", "Tracking Error", "Performance Metrics"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # State tracking
    fig.add_trace(
        go.Scatter(x=time, y=state[:, 0], name="State", line=dict(color="blue")),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=time, y=reference, name="Reference", line=dict(color="red", dash="dash")),
        row=1, col=1
    )
    
    # Control signal
    fig.add_trace(
        go.Scatter(x=time, y=control.flatten(), name="Control", line=dict(color="green")),
        row=1, col=2
    )
    
    # Tracking error
    fig.add_trace(
        go.Scatter(x=time, y=error.flatten(), name="Error", line=dict(color="orange")),
        row=2, col=1
    )
    
    # Performance metrics bar chart
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    fig.add_trace(
        go.Bar(x=metric_names, y=metric_values, name="Metrics"),
        row=2, col=2
    )
    
    fig.update_layout(height=800, showlegend=True)
    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=1, col=2)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_xaxes(title_text="Metric", row=2, col=2)
    
    fig.update_yaxes(title_text="Position", row=1, col=1)
    fig.update_yaxes(title_text="Control", row=1, col=2)
    fig.update_yaxes(title_text="Error", row=2, col=1)
    fig.update_yaxes(title_text="Value", row=2, col=2)
    
    st.plotly_chart(fig, use_container_width=True)


def display_benchmark_results(results: Dict[str, Any]) -> None:
    """Display benchmark results."""
    
    st.header("Benchmark Results")
    
    benchmark_results = results["benchmark_results"]
    controller_types = results["controller_types"]
    
    # Summary table
    st.subheader("Performance Summary")
    
    summary_data = []
    for controller_name in controller_types:
        if controller_name in benchmark_results:
            metrics = benchmark_results[controller_name]["metrics"]
            row = {"Controller": controller_name}
            for metric in ["rmse", "mae", "settling_time", "control_effort"]:
                if metric in metrics:
                    row[metric.upper()] = f"{metrics[metric]['mean']:.4f} ± {metrics[metric]['std']:.4f}"
                else:
                    row[metric.upper()] = "N/A"
            summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    st.dataframe(df, use_container_width=True)
    
    # Comparison plots
    st.subheader("Performance Comparison")
    
    metrics_to_plot = ["rmse", "mae", "settling_time", "control_effort"]
    
    for metric in metrics_to_plot:
        fig = go.Figure()
        
        for controller_name in controller_types:
            if controller_name in benchmark_results and metric in benchmark_results[controller_name]["metrics"]:
                stats = benchmark_results[controller_name]["metrics"][metric]
                fig.add_trace(go.Bar(
                    name=controller_name,
                    x=[controller_name],
                    y=[stats["mean"]],
                    error_y=dict(type="data", array=[stats["std"]])
                ))
        
        fig.update_layout(
            title=f"{metric.upper()} Comparison",
            xaxis_title="Controller",
            yaxis_title=metric.upper(),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
