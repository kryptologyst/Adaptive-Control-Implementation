"""Simulation environment for adaptive control testing."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.integrate import odeint

logger = logging.getLogger(__name__)


class SimulationEnvironment(ABC):
    """Abstract base class for simulation environments."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        dt: float = 0.01,
        device: str = "cpu",
        seed: Optional[int] = None,
    ) -> None:
        """Initialize simulation environment.

        Args:
            state_dim: Dimension of the state vector
            control_dim: Dimension of the control vector
            dt: Time step for simulation
            device: Device to run computations on
            seed: Random seed for reproducibility
        """
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.dt = dt
        self.device = self._get_device(device)
        self.seed = seed

        if seed is not None:
            self._set_seeds(seed)

        # Initialize state
        self.state = np.zeros(state_dim)
        self.time = 0.0

        # History
        self.state_history: List[np.ndarray] = []
        self.control_history: List[np.ndarray] = []
        self.time_history: List[float] = []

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
    def dynamics(self, state: np.ndarray, control: np.ndarray, t: float) -> np.ndarray:
        """Compute system dynamics.

        Args:
            state: Current state vector
            control: Control input vector
            t: Current time

        Returns:
            State derivative
        """
        pass

    def step(self, control: np.ndarray) -> np.ndarray:
        """Perform one simulation step.

        Args:
            control: Control input vector

        Returns:
            Next state vector
        """
        # Store current state and control
        self.state_history.append(self.state.copy())
        self.control_history.append(control.copy())
        self.time_history.append(self.time)

        # Integrate dynamics
        self.state = odeint(
            lambda s, t: self.dynamics(s, control, t),
            self.state,
            [self.time, self.time + self.dt],
        )[-1]

        self.time += self.dt
        return self.state.copy()

    def reset(self, initial_state: Optional[np.ndarray] = None) -> np.ndarray:
        """Reset simulation environment.

        Args:
            initial_state: Initial state vector (if None, uses zeros)

        Returns:
            Initial state vector
        """
        if initial_state is None:
            self.state = np.zeros(self.state_dim)
        else:
            self.state = initial_state.copy()

        self.time = 0.0
        self.state_history.clear()
        self.control_history.clear()
        self.time_history.clear()

        return self.state.copy()

    def get_history(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get simulation history.

        Returns:
            Tuple of (time_history, state_history, control_history)
        """
        return (
            np.array(self.time_history),
            np.array(self.state_history),
            np.array(self.control_history),
        )


class SimplePendulum(SimulationEnvironment):
    """Simple pendulum simulation environment."""

    def __init__(
        self,
        mass: float = 1.0,
        length: float = 1.0,
        gravity: float = 9.81,
        damping: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize simple pendulum.

        Args:
            mass: Mass of the pendulum
            length: Length of the pendulum
            gravity: Gravitational acceleration
            damping: Damping coefficient
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim=2, control_dim=1, **kwargs)

        self.mass = mass
        self.length = length
        self.gravity = gravity
        self.damping = damping

    def dynamics(self, state: np.ndarray, control: np.ndarray, t: float) -> np.ndarray:
        """Compute pendulum dynamics.

        Args:
            state: Current state vector [angle, angular_velocity]
            control: Control input vector [torque]
            t: Current time

        Returns:
            State derivative
        """
        angle, angular_velocity = state
        torque = control[0]

        # Pendulum dynamics
        angular_acceleration = (
            -self.gravity / self.length * np.sin(angle)
            - self.damping * angular_velocity
            + torque / (self.mass * self.length**2)
        )

        return np.array([angular_velocity, angular_acceleration])


class DoubleIntegrator(SimulationEnvironment):
    """Double integrator system simulation environment."""

    def __init__(
        self,
        mass: float = 1.0,
        damping: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize double integrator.

        Args:
            mass: Mass of the system
            damping: Damping coefficient
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim=2, control_dim=1, **kwargs)

        self.mass = mass
        self.damping = damping

    def dynamics(self, state: np.ndarray, control: np.ndarray, t: float) -> np.ndarray:
        """Compute double integrator dynamics.

        Args:
            state: Current state vector [position, velocity]
            control: Control input vector [force]
            t: Current time

        Returns:
            State derivative
        """
        position, velocity = state
        force = control[0]

        # Double integrator dynamics
        acceleration = (force - self.damping * velocity) / self.mass

        return np.array([velocity, acceleration])


class TwoLinkArm(SimulationEnvironment):
    """Two-link robotic arm simulation environment."""

    def __init__(
        self,
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        g: float = 9.81,
        **kwargs: Any,
    ) -> None:
        """Initialize two-link arm.

        Args:
            m1: Mass of first link
            m2: Mass of second link
            l1: Length of first link
            l2: Length of second link
            g: Gravitational acceleration
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim=4, control_dim=2, **kwargs)

        self.m1 = m1
        self.m2 = m2
        self.l1 = l1
        self.l2 = l2
        self.g = g

    def dynamics(self, state: np.ndarray, control: np.ndarray, t: float) -> np.ndarray:
        """Compute two-link arm dynamics.

        Args:
            state: Current state vector [theta1, theta2, omega1, omega2]
            control: Control input vector [tau1, tau2]
            t: Current time

        Returns:
            State derivative
        """
        theta1, theta2, omega1, omega2 = state
        tau1, tau2 = control

        # Compute inertia matrix
        c2 = np.cos(theta2)
        s2 = np.sin(theta2)

        M11 = self.m1 * self.l1**2 + self.m2 * (self.l1**2 + self.l2**2 + 2 * self.l1 * self.l2 * c2)
        M12 = self.m2 * (self.l2**2 + self.l1 * self.l2 * c2)
        M21 = M12
        M22 = self.m2 * self.l2**2

        M = np.array([[M11, M12], [M21, M22]])

        # Compute Coriolis and centrifugal forces
        C = np.array([
            -self.m2 * self.l1 * self.l2 * s2 * (2 * omega1 * omega2 + omega2**2),
            self.m2 * self.l1 * self.l2 * s2 * omega1**2
        ])

        # Compute gravitational forces
        G = np.array([
            (self.m1 + self.m2) * self.g * self.l1 * np.cos(theta1) + self.m2 * self.g * self.l2 * np.cos(theta1 + theta2),
            self.m2 * self.g * self.l2 * np.cos(theta1 + theta2)
        ])

        # Compute accelerations
        tau = np.array([tau1, tau2])
        accelerations = np.linalg.solve(M, tau - C - G)

        return np.array([omega1, omega2, accelerations[0], accelerations[1]])


class Quadrotor(SimulationEnvironment):
    """Quadrotor simulation environment."""

    def __init__(
        self,
        mass: float = 1.0,
        Ixx: float = 0.1,
        Iyy: float = 0.1,
        Izz: float = 0.2,
        g: float = 9.81,
        **kwargs: Any,
    ) -> None:
        """Initialize quadrotor.

        Args:
            mass: Mass of the quadrotor
            Ixx: Moment of inertia about x-axis
            Iyy: Moment of inertia about y-axis
            Izz: Moment of inertia about z-axis
            g: Gravitational acceleration
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(state_dim=12, control_dim=4, **kwargs)

        self.mass = mass
        self.Ixx = Ixx
        self.Iyy = Iyy
        self.Izz = Izz
        self.g = g

        # Inertia matrix
        self.I = np.diag([Ixx, Iyy, Izz])

    def dynamics(self, state: np.ndarray, control: np.ndarray, t: float) -> np.ndarray:
        """Compute quadrotor dynamics.

        Args:
            state: Current state vector [x, y, z, vx, vy, vz, phi, theta, psi, p, q, r]
            control: Control input vector [T, tau_x, tau_y, tau_z]
            t: Current time

        Returns:
            State derivative
        """
        # Position and velocity
        x, y, z, vx, vy, vz, phi, theta, psi, p, q, r = state

        # Control inputs
        T, tau_x, tau_y, tau_z = control

        # Rotation matrix
        R = self._rotation_matrix(phi, theta, psi)

        # Forces and moments
        F = np.array([0, 0, T])
        tau = np.array([tau_x, tau_y, tau_z])

        # Linear acceleration
        a_linear = R @ F / self.mass - np.array([0, 0, self.g])

        # Angular acceleration
        omega = np.array([p, q, r])
        a_angular = np.linalg.solve(self.I, tau - np.cross(omega, self.I @ omega))

        return np.array([
            vx, vy, vz,  # Position derivative
            a_linear[0], a_linear[1], a_linear[2],  # Velocity derivative
            p, q, r,  # Attitude derivative
            a_angular[0], a_angular[1], a_angular[2]  # Angular velocity derivative
        ])

    def _rotation_matrix(self, phi: float, theta: float, psi: float) -> np.ndarray:
        """Compute rotation matrix from Euler angles."""
        cphi = np.cos(phi)
        sphi = np.sin(phi)
        ctheta = np.cos(theta)
        stheta = np.sin(theta)
        cpsi = np.cos(psi)
        spsi = np.sin(psi)

        R = np.array([
            [ctheta * cpsi, sphi * stheta * cpsi - cphi * spsi, cphi * stheta * cpsi + sphi * spsi],
            [ctheta * spsi, sphi * stheta * spsi + cphi * cpsi, cphi * stheta * spsi - sphi * cpsi],
            [-stheta, sphi * ctheta, cphi * ctheta]
        ])

        return R


def create_environment(
    env_type: str,
    **kwargs: Any,
) -> SimulationEnvironment:
    """Factory function to create simulation environments.

    Args:
        env_type: Type of environment ('pendulum', 'double_integrator', 'two_link_arm', 'quadrotor')
        **kwargs: Additional arguments for the environment

    Returns:
        Initialized simulation environment

    Raises:
        ValueError: If env_type is not recognized
    """
    environments = {
        "pendulum": SimplePendulum,
        "double_integrator": DoubleIntegrator,
        "two_link_arm": TwoLinkArm,
        "quadrotor": Quadrotor,
    }

    if env_type not in environments:
        raise ValueError(f"Unknown environment type: {env_type}")

    return environments[env_type](**kwargs)
