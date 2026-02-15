#!/usr/bin/env python3
"""Modernized adaptive control implementation with comprehensive evaluation.

This script demonstrates various adaptive control algorithms including:
- Simple adaptive control with gain adaptation
- Model Reference Adaptive Control (MRAC)
- Robust adaptive control
- Learning-based adaptive control

The script provides comprehensive evaluation, visualization, and benchmarking
capabilities for research and educational purposes.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.animation import FuncAnimation

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from adaptive_control.controllers.adaptive_controllers import create_controller
from adaptive_control.utils.config import ConfigManager, ExperimentConfig
from adaptive_control.utils.evaluation import (
    BenchmarkSuite,
    ControlEvaluator,
    Leaderboard,
    create_reference_trajectory,
)
from adaptive_control.utils.simulation import create_environment

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def setup_plotting() -> None:
    """Set up matplotlib for better plots."""
    plt.style.use("seaborn-v0_8")
    sns.set_palette("husl")
    plt.rcParams["figure.figsize"] = (12, 8)
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def run_single_experiment(
    config: ExperimentConfig,
    save_results: bool = True,
) -> Dict[str, Any]:
    """Run a single adaptive control experiment.

    Args:
        config: Experiment configuration
        save_results: Whether to save results to files

    Returns:
        Experiment results
    """
    logger.info(f"Running experiment: {config.name}")

    # Create controller
    controller = create_controller(
        controller_type=config.controller.type,
        state_dim=config.controller.state_dim,
        control_dim=config.controller.control_dim,
        dt=config.controller.dt,
        device=config.controller.device,
        seed=config.controller.seed,
        initial_gain=config.controller.initial_gain,
        adaptation_rate=config.controller.adaptation_rate,
        damping=config.controller.damping,
    )

    # Create environment
    environment = create_environment(
        env_type=config.environment.type,
        dt=config.environment.dt,
        device=config.environment.device,
        seed=config.environment.seed,
        mass=config.environment.mass,
        length=config.environment.length,
        gravity=config.environment.gravity,
        damping=config.environment.damping,
    )

    # Create reference trajectory
    reference_func = create_reference_trajectory(
        trajectory_type=config.reference.type,
        amplitude=config.reference.amplitude,
        frequency=config.reference.frequency,
        step_time=config.reference.step_time,
        slope=config.reference.slope,
        start_time=config.reference.start_time,
        f0=config.reference.f0,
        f1=config.reference.f1,
    )

    # Run simulation
    time = np.arange(0, config.evaluation.trial_duration, config.evaluation.dt)
    reference = reference_func(time)

    # Initialize simulation
    environment.reset()
    controller.reset()

    state_history = []
    control_history = []
    error_history = []
    parameter_history = []

    for i, t in enumerate(time):
        current_state = environment.state
        ref = reference[i] if len(reference.shape) > 1 else reference[i]

        # Compute control
        control = controller.compute_control(current_state, ref)

        # Update parameters
        error = ref - current_state
        controller.update_parameters(current_state, control, error)

        # Step environment
        next_state = environment.step(control)

        # Store history
        state_history.append(current_state.copy())
        control_history.append(control.copy())
        error_history.append(error.copy())
        parameter_history.append(controller.parameter_history[-1] if controller.parameter_history else np.array([]))

    # Evaluate performance
    evaluator = ControlEvaluator(
        dt=config.evaluation.dt,
        settling_threshold=config.evaluation.settling_threshold,
        overshoot_threshold=config.evaluation.overshoot_threshold,
    )

    metrics = evaluator.evaluate(
        time,
        np.array(state_history),
        np.array(reference),
        np.array(control_history),
        parameter_history,
    )

    # Prepare results
    results = {
        "config": config,
        "time": time,
        "state": np.array(state_history),
        "reference": np.array(reference),
        "control": np.array(control_history),
        "error": np.array(error_history),
        "parameters": parameter_history,
        "metrics": metrics.to_dict(),
        "controller": controller,
        "environment": environment,
    }

    # Save results if requested
    if save_results:
        save_experiment_results(results, config)

    return results


def run_benchmark_experiment(
    config: ExperimentConfig,
    save_results: bool = True,
) -> Dict[str, Any]:
    """Run benchmark experiment comparing multiple controllers.

    Args:
        config: Experiment configuration
        save_results: Whether to save results to files

    Returns:
        Benchmark results
    """
    logger.info(f"Running benchmark experiment: {config.name}")

    # Create environment
    environment = create_environment(
        env_type=config.environment.type,
        dt=config.environment.dt,
        device=config.environment.device,
        seed=config.environment.seed,
        mass=config.environment.mass,
        length=config.environment.length,
        gravity=config.environment.gravity,
        damping=config.environment.damping,
    )

    # Create reference trajectory
    reference_func = create_reference_trajectory(
        trajectory_type=config.reference.type,
        amplitude=config.reference.amplitude,
        frequency=config.reference.frequency,
        step_time=config.reference.step_time,
        slope=config.reference.slope,
        start_time=config.reference.start_time,
        f0=config.reference.f0,
        f1=config.reference.f1,
    )

    # Create controllers to compare
    controllers = []
    controller_types = ["simple", "mrac", "robust", "learning"]

    for controller_type in controller_types:
        controller = create_controller(
            controller_type=controller_type,
            state_dim=config.controller.state_dim,
            control_dim=config.controller.control_dim,
            dt=config.controller.dt,
            device=config.controller.device,
            seed=config.controller.seed,
            initial_gain=config.controller.initial_gain,
            adaptation_rate=config.controller.adaptation_rate,
            damping=config.controller.damping,
        )
        controllers.append(controller)

    # Run benchmark
    benchmark_suite = BenchmarkSuite(
        evaluator=ControlEvaluator(
            dt=config.evaluation.dt,
            settling_threshold=config.evaluation.settling_threshold,
            overshoot_threshold=config.evaluation.overshoot_threshold,
        ),
        num_trials=config.evaluation.num_trials,
        seed=config.evaluation.seed,
    )

    benchmark_results = benchmark_suite.compare_controllers(
        controllers,
        environment,
        reference_func,
        trial_duration=config.evaluation.trial_duration,
    )

    # Prepare results
    results = {
        "config": config,
        "benchmark_results": benchmark_results,
        "controllers": controllers,
        "environment": environment,
        "reference_func": reference_func,
    }

    # Save results if requested
    if save_results:
        save_benchmark_results(results, config)

    return results


def save_experiment_results(results: Dict[str, Any], config: ExperimentConfig) -> None:
    """Save experiment results to files.

    Args:
        results: Experiment results
        config: Experiment configuration
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save data
    if config.save_results:
        data_file = output_dir / f"{config.name}_data.npz"
        np.savez(
            data_file,
            time=results["time"],
            state=results["state"],
            reference=results["reference"],
            control=results["control"],
            error=results["error"],
            parameters=results["parameters"],
        )

        # Save metrics
        metrics_file = output_dir / f"{config.name}_metrics.json"
        import json
        with open(metrics_file, "w") as f:
            json.dump(results["metrics"], f, indent=2)

    # Save plots
    if config.save_plots:
        plot_file = output_dir / f"{config.name}_plots.png"
        create_experiment_plots(results, plot_file)

    logger.info(f"Results saved to {output_dir}")


def save_benchmark_results(results: Dict[str, Any], config: ExperimentConfig) -> None:
    """Save benchmark results to files.

    Args:
        results: Benchmark results
        config: Experiment configuration
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save benchmark data
    if config.save_results:
        benchmark_file = output_dir / f"{config.name}_benchmark.json"
        import json
        with open(benchmark_file, "w") as f:
            json.dump(results["benchmark_results"], f, indent=2)

    # Save plots
    if config.save_plots:
        plot_file = output_dir / f"{config.name}_benchmark_plots.png"
        create_benchmark_plots(results, plot_file)

    logger.info(f"Benchmark results saved to {output_dir}")


def create_experiment_plots(results: Dict[str, Any], output_file: str) -> None:
    """Create plots for experiment results.

    Args:
        results: Experiment results
        output_file: Output file path
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"Adaptive Control Results: {results['config'].name}")

    time = results["time"]
    state = results["state"]
    reference = results["reference"]
    control = results["control"]
    error = results["error"]

    # Plot 1: State vs Reference
    axes[0, 0].plot(time, state[:, 0], label="State", linewidth=2)
    axes[0, 0].plot(time, reference, label="Reference", linewidth=2, linestyle="--")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Position")
    axes[0, 0].set_title("State Tracking")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Plot 2: Control Input
    axes[0, 1].plot(time, control, label="Control", linewidth=2)
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Control Input")
    axes[0, 1].set_title("Control Signal")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Plot 3: Tracking Error
    axes[1, 0].plot(time, error, label="Error", linewidth=2)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Tracking Error")
    axes[1, 0].set_title("Tracking Error")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Plot 4: Performance Metrics
    metrics = results["metrics"]
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    axes[1, 1].bar(metric_names, metric_values)
    axes[1, 1].set_ylabel("Value")
    axes[1, 1].set_title("Performance Metrics")
    axes[1, 1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()


def create_benchmark_plots(results: Dict[str, Any], output_file: str) -> None:
    """Create plots for benchmark results.

    Args:
        results: Benchmark results
        output_file: Output file path
    """
    benchmark_results = results["benchmark_results"]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"Adaptive Control Benchmark: {results['config'].name}")

    # Extract metrics for comparison
    controller_names = list(benchmark_results.keys())
    metrics_to_plot = ["rmse", "mae", "settling_time", "control_effort"]
    
    for i, metric in enumerate(metrics_to_plot):
        row, col = i // 2, i % 2
        
        values = []
        errors = []
        
        for controller_name in controller_names:
            if metric in benchmark_results[controller_name]["metrics"]:
                mean_val = benchmark_results[controller_name]["metrics"][metric]["mean"]
                std_val = benchmark_results[controller_name]["metrics"][metric]["std"]
                values.append(mean_val)
                errors.append(std_val)
            else:
                values.append(0)
                errors.append(0)
        
        axes[row, col].bar(controller_names, values, yerr=errors, capsize=5)
        axes[row, col].set_ylabel(metric.upper())
        axes[row, col].set_title(f"{metric.upper()} Comparison")
        axes[row, col].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Main function for running adaptive control experiments."""
    parser = argparse.ArgumentParser(description="Adaptive Control Implementation")
    parser.add_argument("--config", type=str, help="Configuration file path")
    parser.add_argument("--controller", type=str, default="simple", 
                       choices=["simple", "mrac", "robust", "learning"],
                       help="Controller type")
    parser.add_argument("--environment", type=str, default="double_integrator",
                       choices=["pendulum", "double_integrator", "two_link_arm", "quadrotor"],
                       help="Environment type")
    parser.add_argument("--reference", type=str, default="step",
                       choices=["step", "sinusoid", "ramp", "chirp"],
                       help="Reference trajectory type")
    parser.add_argument("--num_trials", type=int, default=10, help="Number of trials")
    parser.add_argument("--trial_duration", type=float, default=10.0, help="Trial duration")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark experiment")
    parser.add_argument("--no_save", action="store_true", help="Don't save results")

    args = parser.parse_args()

    # Set up plotting
    setup_plotting()

    # Load or create configuration
    if args.config:
        config_manager = ConfigManager()
        config = config_manager.load_config(args.config)
    else:
        config_manager = ConfigManager()
        config = config_manager.get_default_config()
        
        # Update configuration based on command line arguments
        config.controller.type = args.controller
        config.environment.type = args.environment
        config.reference.type = args.reference
        config.evaluation.num_trials = args.num_trials
        config.evaluation.trial_duration = args.trial_duration
        config.output_dir = args.output_dir
        config.name = f"{args.controller}_{args.environment}_{args.reference}"
        
        if args.seed:
            config.controller.seed = args.seed
            config.environment.seed = args.seed
            config.evaluation.seed = args.seed

    # Run experiment
    if args.benchmark:
        results = run_benchmark_experiment(config, save_results=not args.no_save)
    else:
        results = run_single_experiment(config, save_results=not args.no_save)

    # Print results
    if "metrics" in results:
        print("\n" + "="*50)
        print("EXPERIMENT RESULTS")
        print("="*50)
        for metric, value in results["metrics"].items():
            print(f"{metric}: {value:.4f}")
        print("="*50)

    if "benchmark_results" in results:
        print("\n" + "="*50)
        print("BENCHMARK RESULTS")
        print("="*50)
        for controller_name, controller_results in results["benchmark_results"].items():
            print(f"\n{controller_name}:")
            for metric, stats in controller_results["metrics"].items():
                print(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        print("="*50)

    logger.info("Experiment completed successfully!")


if __name__ == "__main__":
    main()
