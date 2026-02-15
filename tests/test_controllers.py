"""Tests for adaptive control controllers."""

import numpy as np
import pytest
from adaptive_control.controllers.adaptive_controllers import (
    SimpleAdaptiveController,
    MRACController,
    RobustAdaptiveController,
    LearningAdaptiveController,
    create_controller,
)


class TestSimpleAdaptiveController:
    """Test cases for SimpleAdaptiveController."""

    def test_initialization(self):
        """Test controller initialization."""
        controller = SimpleAdaptiveController(
            state_dim=2,
            control_dim=1,
            initial_gain=1.0,
            adaptation_rate=0.01,
            damping=0.1,
        )
        
        assert controller.state_dim == 2
        assert controller.control_dim == 1
        assert controller.gain == 1.0
        assert controller.adaptation_rate == 0.01
        assert controller.damping == 0.1

    def test_compute_control(self):
        """Test control computation."""
        controller = SimpleAdaptiveController(state_dim=2, control_dim=1)
        
        state = np.array([0.5, 0.1])
        reference = np.array([1.0])
        
        control = controller.compute_control(state, reference)
        
        assert isinstance(control, np.ndarray)
        assert control.shape == (1,)
        assert len(controller.state_history) == 1
        assert len(controller.control_history) == 1

    def test_gain_adaptation(self):
        """Test gain adaptation."""
        controller = SimpleAdaptiveController(
            state_dim=2,
            control_dim=1,
            initial_gain=1.0,
            adaptation_rate=0.01,
        )
        
        initial_gain = controller.gain
        
        # Apply control with error
        state = np.array([0.0, 0.0])
        reference = np.array([1.0])
        
        controller.compute_control(state, reference)
        
        # Gain should increase due to error
        assert controller.gain > initial_gain

    def test_gain_limits(self):
        """Test gain limits."""
        controller = SimpleAdaptiveController(
            state_dim=2,
            control_dim=1,
            initial_gain=1.0,
            adaptation_rate=1.0,  # High adaptation rate
        )
        
        # Apply many control steps with large error
        for _ in range(100):
            state = np.array([0.0, 0.0])
            reference = np.array([10.0])  # Large reference
            controller.compute_control(state, reference)
        
        # Gain should be within limits
        assert controller.min_gain <= controller.gain <= controller.max_gain

    def test_reset(self):
        """Test controller reset."""
        controller = SimpleAdaptiveController(state_dim=2, control_dim=1)
        
        # Apply some control
        controller.compute_control(np.array([0.0, 0.0]), np.array([1.0]))
        
        # Reset
        controller.reset()
        
        assert len(controller.state_history) == 0
        assert len(controller.control_history) == 0
        assert len(controller.error_history) == 0


class TestMRACController:
    """Test cases for MRACController."""

    def test_initialization(self):
        """Test MRAC controller initialization."""
        controller = MRACController(state_dim=2, control_dim=1)
        
        assert controller.state_dim == 2
        assert controller.control_dim == 1
        assert controller.Kx.shape == (1, 2)
        assert controller.Kr.shape == (1, 1)

    def test_compute_control(self):
        """Test MRAC control computation."""
        controller = MRACController(state_dim=2, control_dim=1)
        
        state = np.array([0.5, 0.1])
        reference = np.array([1.0])
        
        control = controller.compute_control(state, reference)
        
        assert isinstance(control, np.ndarray)
        assert control.shape == (1,)

    def test_parameter_update(self):
        """Test MRAC parameter update."""
        controller = MRACController(state_dim=2, control_dim=1)
        
        initial_Kx = controller.Kx.copy()
        
        state = np.array([0.5, 0.1])
        control = np.array([0.5])
        error = np.array([0.2])
        
        controller.update_parameters(state, control, error)
        
        # Parameters should change
        assert not np.allclose(controller.Kx, initial_Kx)


class TestRobustAdaptiveController:
    """Test cases for RobustAdaptiveController."""

    def test_initialization(self):
        """Test robust controller initialization."""
        controller = RobustAdaptiveController(state_dim=2, control_dim=1)
        
        assert controller.state_dim == 2
        assert controller.control_dim == 1
        assert len(controller.theta) == 2
        assert len(controller.disturbance_estimate) == 2

    def test_compute_control(self):
        """Test robust control computation."""
        controller = RobustAdaptiveController(state_dim=2, control_dim=1)
        
        state = np.array([0.5, 0.1])
        reference = np.array([1.0])
        
        control = controller.compute_control(state, reference)
        
        assert isinstance(control, np.ndarray)
        assert control.shape == (1,)


class TestLearningAdaptiveController:
    """Test cases for LearningAdaptiveController."""

    def test_initialization(self):
        """Test learning controller initialization."""
        controller = LearningAdaptiveController(state_dim=2, control_dim=1)
        
        assert controller.state_dim == 2
        assert controller.control_dim == 1
        assert controller.network is not None

    def test_compute_control(self):
        """Test learning control computation."""
        controller = LearningAdaptiveController(state_dim=2, control_dim=1)
        
        state = np.array([0.5, 0.1])
        reference = np.array([1.0])
        
        control = controller.compute_control(state, reference)
        
        assert isinstance(control, np.ndarray)
        assert control.shape == (1,)


class TestControllerFactory:
    """Test cases for controller factory function."""

    def test_create_simple_controller(self):
        """Test creating simple controller."""
        controller = create_controller("simple", state_dim=2, control_dim=1)
        assert isinstance(controller, SimpleAdaptiveController)

    def test_create_mrac_controller(self):
        """Test creating MRAC controller."""
        controller = create_controller("mrac", state_dim=2, control_dim=1)
        assert isinstance(controller, MRACController)

    def test_create_robust_controller(self):
        """Test creating robust controller."""
        controller = create_controller("robust", state_dim=2, control_dim=1)
        assert isinstance(controller, RobustAdaptiveController)

    def test_create_learning_controller(self):
        """Test creating learning controller."""
        controller = create_controller("learning", state_dim=2, control_dim=1)
        assert isinstance(controller, LearningAdaptiveController)

    def test_invalid_controller_type(self):
        """Test invalid controller type."""
        with pytest.raises(ValueError):
            create_controller("invalid", state_dim=2, control_dim=1)


if __name__ == "__main__":
    pytest.main([__file__])
