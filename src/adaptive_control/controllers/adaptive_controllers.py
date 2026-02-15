"""Core adaptive control implementations for robotics applications.

This module provides various adaptive control algorithms including:
- Model Reference Adaptive Control (MRAC)
- Robust Adaptive Control
- Learning-based Adaptive Control
- Parameter Estimation-based Adaptive Control
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy import linalg
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class AdaptiveController(ABC):
    """Abstract base class for adaptive controllers."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        dt: float = 0.01,
        device: str = "cpu",
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the adaptive controller.

        Args:
            state_dim: Dimension of the state vector
            control_dim: Dimension of the control vector
            dt: Time step for control loop
            device: Device to run computations on ('cpu', 'cuda', 'mps')
            seed: Random seed for reproducibility
        """
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.dt = dt
        self.device = self._get_device(device)
        self.seed = seed

        if seed is not None:
            self._set_seeds(seed)

        # Initialize state and control history
        self.state_history: List[np.ndarray] = []
        self.control_history: List[np.ndarray] = []
        self.error_history: List[np.ndarray] = []
        self.parameter_history: List[np.ndarray] = []

        logger.info(f"Initialized {self.__class__.__name__} with device: {self.device}")

    def _get_device(self, device: str) -> str:
        """Get the appropriate device for computation."""
        if device == "cuda" and torch.cuda.is_available():
            return "cuda"
        elif device == "mps" and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _set_seeds(self, seed: int) -> None:
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    @abstractmethod
    def compute_control(
        self, state: np.ndarray, reference: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """Compute control input.

        Args:
            state: Current state vector
            reference: Reference trajectory
            **kwargs: Additional parameters

        Returns:
            Control input vector
        """
        pass

    @abstractmethod
    def update_parameters(
        self, state: np.ndarray, control: np.ndarray, error: np.ndarray
    ) -> None:
        """Update controller parameters based on system response.

        Args:
            state: Current state vector
            control: Applied control input
            error: Tracking error
        """
        pass

    def reset(self) -> None:
        """Reset controller state and history."""
        self.state_history.clear()
        self.control_history.clear()
        self.error_history.clear()
        self.parameter_history.clear()

    def get_performance_metrics(self) -> Dict[str, float]:
        """Compute performance metrics from history.

        Returns:
            Dictionary of performance metrics
        """
        if not self.error_history:
            return {}

        errors = np.array(self.error_history)
        controls = np.array(self.control_history)

        metrics = {
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "mae": float(np.mean(np.abs(errors))),
            "max_error": float(np.max(np.abs(errors))),
            "control_effort": float(np.sum(controls**2)),
            "settling_time": self._compute_settling_time(errors),
        }

        return metrics

    def _compute_settling_time(self, errors: np.ndarray, threshold: float = 0.02) -> float:
        """Compute settling time (time to reach within threshold of reference)."""
        if len(errors) == 0:
            return 0.0

        # Find last time error exceeds threshold
        exceed_indices = np.where(np.abs(errors) > threshold)[0]
        if len(exceed_indices) == 0:
            return 0.0

        last_exceed = exceed_indices[-1]
        return float(last_exceed * self.dt)


class SimpleAdaptiveController(AdaptiveController):
    """Simple adaptive controller with gain adaptation."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        initial_gain: float = 1.0,
        adaptation_rate: float = 0.01,
        damping: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize simple adaptive controller.

        Args:
            state_dim: Dimension of the state vector
            control_dim: Dimension of the control vector
            initial_gain: Initial proportional gain
            adaptation_rate: Rate of gain adaptation
            damping: Damping coefficient
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim, control_dim, **kwargs)

        self.gain = initial_gain
        self.adaptation_rate = adaptation_rate
        self.damping = damping

        # Safety limits
        self.max_gain = 10.0
        self.min_gain = 0.1
        self.max_control = 100.0

    def compute_control(
        self, state: np.ndarray, reference: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """Compute control input using simple adaptive control.

        Args:
            state: Current state vector
            reference: Reference trajectory
            **kwargs: Additional parameters

        Returns:
            Control input vector
        """
        # Compute tracking error
        error = reference - state
        self.error_history.append(error.copy())

        # Adaptive gain update
        self.gain += self.adaptation_rate * np.linalg.norm(error)
        self.gain = np.clip(self.gain, self.min_gain, self.max_gain)

        # Compute control input (PD controller)
        control = self.gain * error - self.damping * state

        # Apply control limits
        control = np.clip(control, -self.max_control, self.max_control)

        # Store history
        self.state_history.append(state.copy())
        self.control_history.append(control.copy())
        self.parameter_history.append(np.array([self.gain]))

        return control

    def update_parameters(
        self, state: np.ndarray, control: np.ndarray, error: np.ndarray
    ) -> None:
        """Update controller parameters (gain adaptation is done in compute_control)."""
        pass


class MRACController(AdaptiveController):
    """Model Reference Adaptive Control (MRAC) implementation."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        reference_model: Optional[np.ndarray] = None,
        adaptation_rate: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize MRAC controller.

        Args:
            state_dim: Dimension of the state vector
            control_dim: Dimension of the control vector
            reference_model: Reference model matrix (if None, uses default)
            adaptation_rate: Adaptation rate for parameter updates
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim, control_dim, **kwargs)

        # Reference model (default: stable second-order system)
        if reference_model is None:
            self.Am = np.array([[-2.0, -1.0], [1.0, 0.0]])
            self.Bm = np.array([[1.0], [0.0]])
        else:
            self.Am = reference_model
            self.Bm = np.eye(control_dim)

        # Adaptive parameters
        self.Kx = np.zeros((control_dim, state_dim))
        self.Kr = np.eye(control_dim)
        self.adaptation_rate = adaptation_rate

        # Parameter bounds
        self.max_param = 10.0
        self.min_param = -10.0

    def compute_control(
        self, state: np.ndarray, reference: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """Compute control input using MRAC.

        Args:
            state: Current state vector
            reference: Reference trajectory
            **kwargs: Additional parameters

        Returns:
            Control input vector
        """
        # Compute tracking error
        error = reference - state
        self.error_history.append(error.copy())

        # MRAC control law
        control = self.Kx @ state + self.Kr @ reference

        # Apply parameter bounds
        self.Kx = np.clip(self.Kx, self.min_param, self.max_param)
        self.Kr = np.clip(self.Kr, self.min_param, self.max_param)

        # Store history
        self.state_history.append(state.copy())
        self.control_history.append(control.copy())
        self.parameter_history.append(np.concatenate([self.Kx.flatten(), self.Kr.flatten()]))

        return control

    def update_parameters(
        self, state: np.ndarray, control: np.ndarray, error: np.ndarray
    ) -> None:
        """Update MRAC parameters using Lyapunov-based adaptation.

        Args:
            state: Current state vector
            control: Applied control input
            error: Tracking error
        """
        # Lyapunov-based parameter update
        dKx = self.adaptation_rate * error @ state.T
        dKr = self.adaptation_rate * error @ control.T

        self.Kx += dKx
        self.Kr += dKr


class RobustAdaptiveController(AdaptiveController):
    """Robust adaptive controller with disturbance rejection."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        adaptation_rate: float = 0.1,
        robustness_param: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize robust adaptive controller.

        Args:
            state_dim: Dimension of the state vector
            control_dim: Dimension of the control vector
            adaptation_rate: Adaptation rate for parameter updates
            robustness_param: Robustness parameter for disturbance rejection
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim, control_dim, **kwargs)

        self.adaptation_rate = adaptation_rate
        self.robustness_param = robustness_param

        # Adaptive parameters
        self.theta = np.zeros(state_dim)
        self.disturbance_estimate = np.zeros(state_dim)

        # Parameter bounds
        self.max_param = 5.0
        self.min_param = -5.0

    def compute_control(
        self, state: np.ndarray, reference: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """Compute control input using robust adaptive control.

        Args:
            state: Current state vector
            reference: Reference trajectory
            **kwargs: Additional parameters

        Returns:
            Control input vector
        """
        # Compute tracking error
        error = reference - state
        self.error_history.append(error.copy())

        # Robust adaptive control law
        control = self.theta @ state + self.disturbance_estimate

        # Apply parameter bounds
        self.theta = np.clip(self.theta, self.min_param, self.max_param)

        # Store history
        self.state_history.append(state.copy())
        self.control_history.append(control.copy())
        self.parameter_history.append(np.concatenate([self.theta, self.disturbance_estimate]))

        return control

    def update_parameters(
        self, state: np.ndarray, control: np.ndarray, error: np.ndarray
    ) -> None:
        """Update robust adaptive parameters.

        Args:
            state: Current state vector
            control: Applied control input
            error: Tracking error
        """
        # Parameter adaptation
        dtheta = self.adaptation_rate * error * state
        self.theta += dtheta

        # Disturbance estimation
        self.disturbance_estimate += self.robustness_param * error


class LearningAdaptiveController(AdaptiveController):
    """Learning-based adaptive controller using neural networks."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        hidden_dim: int = 64,
        learning_rate: float = 0.001,
        **kwargs: Any,
    ) -> None:
        """Initialize learning-based adaptive controller.

        Args:
            state_dim: Dimension of the state vector
            control_dim: Dimension of the control vector
            hidden_dim: Hidden layer dimension
            learning_rate: Learning rate for neural network
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim, control_dim, **kwargs)

        self.learning_rate = learning_rate

        # Neural network for adaptive control
        self.network = torch.nn.Sequential(
            torch.nn.Linear(state_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, control_dim),
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.criterion = torch.nn.MSELoss()

        # Experience buffer for learning
        self.experience_buffer: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.buffer_size = 1000

    def compute_control(
        self, state: np.ndarray, reference: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """Compute control input using learning-based adaptive control.

        Args:
            state: Current state vector
            reference: Reference trajectory
            **kwargs: Additional parameters

        Returns:
            Control input vector
        """
        # Compute tracking error
        error = reference - state
        self.error_history.append(error.copy())

        # Neural network control
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            control_tensor = self.network(state_tensor)
            control = control_tensor.cpu().numpy().flatten()

        # Store history
        self.state_history.append(state.copy())
        self.control_history.append(control.copy())
        self.parameter_history.append(self.network.state_dict())

        return control

    def update_parameters(
        self, state: np.ndarray, control: np.ndarray, error: np.ndarray
    ) -> None:
        """Update neural network parameters using experience replay.

        Args:
            state: Current state vector
            control: Applied control input
            error: Tracking error
        """
        # Add experience to buffer
        self.experience_buffer.append((state, control, error))
        if len(self.experience_buffer) > self.buffer_size:
            self.experience_buffer.pop(0)

        # Train network if we have enough experience
        if len(self.experience_buffer) >= 32:
            self._train_network()

    def _train_network(self) -> None:
        """Train the neural network using experience replay."""
        # Sample batch from experience buffer
        batch_size = min(32, len(self.experience_buffer))
        batch = np.random.choice(len(self.experience_buffer), batch_size, replace=False)

        states = torch.FloatTensor([self.experience_buffer[i][0] for i in batch]).to(self.device)
        controls = torch.FloatTensor([self.experience_buffer[i][1] for i in batch]).to(self.device)
        errors = torch.FloatTensor([self.experience_buffer[i][2] for i in batch]).to(self.device)

        # Compute loss and update network
        predicted_controls = self.network(states)
        loss = self.criterion(predicted_controls, controls)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


def create_controller(
    controller_type: str,
    state_dim: int,
    control_dim: int,
    **kwargs: Any,
) -> AdaptiveController:
    """Factory function to create adaptive controllers.

    Args:
        controller_type: Type of controller ('simple', 'mrac', 'robust', 'learning')
        state_dim: Dimension of the state vector
        control_dim: Dimension of the control vector
        **kwargs: Additional arguments for the controller

    Returns:
        Initialized adaptive controller

    Raises:
        ValueError: If controller_type is not recognized
    """
    controllers = {
        "simple": SimpleAdaptiveController,
        "mrac": MRACController,
        "robust": RobustAdaptiveController,
        "learning": LearningAdaptiveController,
    }

    if controller_type not in controllers:
        raise ValueError(f"Unknown controller type: {controller_type}")

    return controllers[controller_type](state_dim, control_dim, **kwargs)
