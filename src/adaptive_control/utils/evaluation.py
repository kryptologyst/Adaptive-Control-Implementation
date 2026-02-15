"""Evaluation metrics and benchmarking for adaptive control systems."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import norm

logger = logging.getLogger(__name__)


@dataclass
class ControlMetrics:
    """Container for control performance metrics."""

    rmse: float
    mae: float
    max_error: float
    settling_time: float
    overshoot: float
    control_effort: float
    control_smoothness: float
    stability_margin: float
    tracking_performance: float
    adaptation_speed: float

    def to_dict(self) -> Dict[str, float]:
        """Convert metrics to dictionary."""
        return {
            "rmse": self.rmse,
            "mae": self.mae,
            "max_error": self.max_error,
            "settling_time": self.settling_time,
            "overshoot": self.overshoot,
            "control_effort": self.control_effort,
            "control_smoothness": self.control_smoothness,
            "stability_margin": self.stability_margin,
            "tracking_performance": self.tracking_performance,
            "adaptation_speed": self.adaptation_speed,
        }


class ControlEvaluator:
    """Evaluator for adaptive control systems."""

    def __init__(
        self,
        dt: float = 0.01,
        settling_threshold: float = 0.02,
        overshoot_threshold: float = 0.05,
    ) -> None:
        """Initialize control evaluator.

        Args:
            dt: Time step for simulation
            settling_threshold: Threshold for settling time calculation
            overshoot_threshold: Threshold for overshoot calculation
        """
        self.dt = dt
        self.settling_threshold = settling_threshold
        self.overshoot_threshold = overshoot_threshold

    def evaluate(
        self,
        time: np.ndarray,
        state: np.ndarray,
        reference: np.ndarray,
        control: np.ndarray,
        parameter_history: Optional[List[np.ndarray]] = None,
    ) -> ControlMetrics:
        """Evaluate control performance.

        Args:
            time: Time vector
            state: State trajectory
            reference: Reference trajectory
            control: Control trajectory
            parameter_history: History of parameter updates

        Returns:
            Control performance metrics
        """
        # Compute tracking error
        error = reference - state

        # Basic metrics
        rmse = self._compute_rmse(error)
        mae = self._compute_mae(error)
        max_error = self._compute_max_error(error)
        settling_time = self._compute_settling_time(time, error)
        overshoot = self._compute_overshoot(time, state, reference)

        # Control metrics
        control_effort = self._compute_control_effort(control)
        control_smoothness = self._compute_control_smoothness(control)
        stability_margin = self._compute_stability_margin(time, error)

        # Performance metrics
        tracking_performance = self._compute_tracking_performance(error)
        adaptation_speed = self._compute_adaptation_speed(parameter_history)

        return ControlMetrics(
            rmse=rmse,
            mae=mae,
            max_error=max_error,
            settling_time=settling_time,
            overshoot=overshoot,
            control_effort=control_effort,
            control_smoothness=control_smoothness,
            stability_margin=stability_margin,
            tracking_performance=tracking_performance,
            adaptation_speed=adaptation_speed,
        )

    def _compute_rmse(self, error: np.ndarray) -> float:
        """Compute Root Mean Square Error."""
        return float(np.sqrt(np.mean(error**2)))

    def _compute_mae(self, error: np.ndarray) -> float:
        """Compute Mean Absolute Error."""
        return float(np.mean(np.abs(error)))

    def _compute_max_error(self, error: np.ndarray) -> float:
        """Compute maximum absolute error."""
        return float(np.max(np.abs(error)))

    def _compute_settling_time(
        self, time: np.ndarray, error: np.ndarray
    ) -> float:
        """Compute settling time."""
        if len(error) == 0:
            return 0.0

        # Find last time error exceeds threshold
        exceed_indices = np.where(np.abs(error) > self.settling_threshold)[0]
        if len(exceed_indices) == 0:
            return 0.0

        last_exceed = exceed_indices[-1]
        return float(time[last_exceed])

    def _compute_overshoot(
        self, time: np.ndarray, state: np.ndarray, reference: np.ndarray
    ) -> float:
        """Compute overshoot percentage."""
        if len(state) == 0:
            return 0.0

        # Find peak value
        peak_idx = np.argmax(np.abs(state))
        peak_value = state[peak_idx]
        reference_value = reference[peak_idx]

        if np.abs(reference_value) < 1e-6:
            return 0.0

        overshoot = (peak_value - reference_value) / np.abs(reference_value)
        return float(np.max([0.0, overshoot]))

    def _compute_control_effort(self, control: np.ndarray) -> float:
        """Compute control effort (integral of squared control)."""
        if len(control) == 0:
            return 0.0
        return float(np.sum(control**2) * self.dt)

    def _compute_control_smoothness(self, control: np.ndarray) -> float:
        """Compute control smoothness (integral of squared control derivative)."""
        if len(control) < 2:
            return 0.0

        control_derivative = np.diff(control, axis=0)
        return float(np.sum(control_derivative**2) * self.dt)

    def _compute_stability_margin(
        self, time: np.ndarray, error: np.ndarray
    ) -> float:
        """Compute stability margin (inverse of error growth rate)."""
        if len(error) < 2:
            return 0.0

        # Compute error growth rate
        error_growth = np.diff(np.abs(error), axis=0)
        growth_rate = np.mean(error_growth) / self.dt

        # Stability margin is inverse of growth rate
        if np.abs(growth_rate) < 1e-6:
            return float("inf")
        else:
            return float(1.0 / np.abs(growth_rate))

    def _compute_tracking_performance(self, error: np.ndarray) -> float:
        """Compute tracking performance (inverse of RMSE)."""
        rmse = self._compute_rmse(error)
        if rmse < 1e-6:
            return float("inf")
        else:
            return float(1.0 / rmse)

    def _compute_adaptation_speed(
        self, parameter_history: Optional[List[np.ndarray]]
    ) -> float:
        """Compute adaptation speed."""
        if parameter_history is None or len(parameter_history) < 2:
            return 0.0

        # Compute parameter change rate
        param_changes = []
        for i in range(1, len(parameter_history)):
            change = np.linalg.norm(
                parameter_history[i] - parameter_history[i - 1]
            )
            param_changes.append(change)

        if len(param_changes) == 0:
            return 0.0

        return float(np.mean(param_changes) / self.dt)


class BenchmarkSuite:
    """Benchmark suite for adaptive control systems."""

    def __init__(
        self,
        evaluator: Optional[ControlEvaluator] = None,
        num_trials: int = 10,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize benchmark suite.

        Args:
            evaluator: Control evaluator instance
            num_trials: Number of trials for statistical analysis
            seed: Random seed for reproducibility
        """
        self.evaluator = evaluator or ControlEvaluator()
        self.num_trials = num_trials
        self.seed = seed

        if seed is not None:
            np.random.seed(seed)

    def run_benchmark(
        self,
        controller,
        environment,
        reference_trajectory,
        trial_duration: float = 10.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Run benchmark on controller.

        Args:
            controller: Adaptive controller instance
            environment: Simulation environment instance
            reference_trajectory: Reference trajectory function
            trial_duration: Duration of each trial
            **kwargs: Additional arguments

        Returns:
            Benchmark results
        """
        results = []

        for trial in range(self.num_trials):
            # Reset environment and controller
            environment.reset()
            controller.reset()

            # Generate reference trajectory
            time = np.arange(0, trial_duration, self.evaluator.dt)
            reference = reference_trajectory(time)

            # Run simulation
            state_history = []
            control_history = []
            error_history = []

            for i, t in enumerate(time):
                current_state = environment.state
                ref = reference[i] if len(reference.shape) > 1 else reference[i]

                # Compute control
                control = controller.compute_control(current_state, ref, **kwargs)

                # Update parameters
                error = ref - current_state
                controller.update_parameters(current_state, control, error)

                # Step environment
                next_state = environment.step(control)

                # Store history
                state_history.append(current_state.copy())
                control_history.append(control.copy())
                error_history.append(error.copy())

            # Evaluate performance
            metrics = self.evaluator.evaluate(
                time,
                np.array(state_history),
                np.array(reference),
                np.array(control_history),
                controller.parameter_history,
            )

            results.append(metrics.to_dict())

        # Compute statistics
        df = pd.DataFrame(results)
        stats = self._compute_statistics(df)

        return {
            "metrics": stats,
            "raw_results": results,
            "num_trials": self.num_trials,
        }

    def _compute_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Compute statistics from benchmark results."""
        stats = {}

        for column in df.columns:
            stats[column] = {
                "mean": float(df[column].mean()),
                "std": float(df[column].std()),
                "min": float(df[column].min()),
                "max": float(df[column].max()),
                "median": float(df[column].median()),
                "q25": float(df[column].quantile(0.25)),
                "q75": float(df[column].quantile(0.75)),
            }

        return stats

    def compare_controllers(
        self,
        controllers: List[Any],
        environment,
        reference_trajectory,
        trial_duration: float = 10.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Compare multiple controllers.

        Args:
            controllers: List of controller instances
            environment: Simulation environment instance
            reference_trajectory: Reference trajectory function
            trial_duration: Duration of each trial
            **kwargs: Additional arguments

        Returns:
            Comparison results
        """
        results = {}

        for i, controller in enumerate(controllers):
            controller_name = f"controller_{i}"
            if hasattr(controller, "__class__"):
                controller_name = controller.__class__.__name__

            results[controller_name] = self.run_benchmark(
                controller, environment, reference_trajectory, trial_duration, **kwargs
            )

        return results


def create_reference_trajectory(
    trajectory_type: str, **kwargs: Any
) -> callable:
    """Create reference trajectory function.

    Args:
        trajectory_type: Type of trajectory ('step', 'sinusoid', 'ramp', 'chirp')
        **kwargs: Additional arguments for trajectory

    Returns:
        Reference trajectory function
    """
    if trajectory_type == "step":
        amplitude = kwargs.get("amplitude", 1.0)
        step_time = kwargs.get("step_time", 2.0)

        def step_trajectory(time: np.ndarray) -> np.ndarray:
            return amplitude * (time >= step_time).astype(float)

        return step_trajectory

    elif trajectory_type == "sinusoid":
        amplitude = kwargs.get("amplitude", 1.0)
        frequency = kwargs.get("frequency", 0.5)

        def sinusoid_trajectory(time: np.ndarray) -> np.ndarray:
            return amplitude * np.sin(2 * np.pi * frequency * time)

        return sinusoid_trajectory

    elif trajectory_type == "ramp":
        slope = kwargs.get("slope", 0.1)
        start_time = kwargs.get("start_time", 1.0)

        def ramp_trajectory(time: np.ndarray) -> np.ndarray:
            return slope * np.maximum(0, time - start_time)

        return ramp_trajectory

    elif trajectory_type == "chirp":
        amplitude = kwargs.get("amplitude", 1.0)
        f0 = kwargs.get("f0", 0.1)
        f1 = kwargs.get("f1", 2.0)

        def chirp_trajectory(time: np.ndarray) -> np.ndarray:
            return amplitude * np.sin(2 * np.pi * (f0 + (f1 - f0) * time / time[-1]) * time)

        return chirp_trajectory

    else:
        raise ValueError(f"Unknown trajectory type: {trajectory_type}")


class Leaderboard:
    """Leaderboard for adaptive control performance comparison."""

    def __init__(self) -> None:
        """Initialize leaderboard."""
        self.results: List[Dict[str, Any]] = []

    def add_result(
        self,
        controller_name: str,
        environment_name: str,
        metrics: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add result to leaderboard.

        Args:
            controller_name: Name of the controller
            environment_name: Name of the environment
            metrics: Performance metrics
            metadata: Additional metadata
        """
        result = {
            "controller": controller_name,
            "environment": environment_name,
            "metrics": metrics,
            "metadata": metadata or {},
            "timestamp": pd.Timestamp.now(),
        }
        self.results.append(result)

    def get_leaderboard(
        self, metric: str = "tracking_performance", top_k: int = 10
    ) -> pd.DataFrame:
        """Get leaderboard sorted by metric.

        Args:
            metric: Metric to sort by
            top_k: Number of top results to return

        Returns:
            Leaderboard DataFrame
        """
        if not self.results:
            return pd.DataFrame()

        # Extract metrics
        data = []
        for result in self.results:
            row = {
                "controller": result["controller"],
                "environment": result["environment"],
                "timestamp": result["timestamp"],
            }
            row.update(result["metrics"])
            data.append(row)

        df = pd.DataFrame(data)

        # Sort by metric
        if metric in df.columns:
            df = df.sort_values(metric, ascending=False)
        else:
            logger.warning(f"Metric {metric} not found in results")

        return df.head(top_k)

    def export_csv(self, filename: str) -> None:
        """Export leaderboard to CSV.

        Args:
            filename: Output filename
        """
        if not self.results:
            logger.warning("No results to export")
            return

        df = self.get_leaderboard()
        df.to_csv(filename, index=False)
        logger.info(f"Leaderboard exported to {filename}")
