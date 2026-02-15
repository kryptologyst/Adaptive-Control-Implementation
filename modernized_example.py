#!/usr/bin/env python3
"""Modernized version of the original adaptive control implementation.

This script provides the same functionality as the original 0655.py but with
modern, clean, and extensible code structure.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import matplotlib.pyplot as plt
from adaptive_control.controllers.adaptive_controllers import create_controller
from adaptive_control.utils.simulation import create_environment
from adaptive_control.utils.evaluation import create_reference_trajectory, ControlEvaluator


def main():
    """Run the modernized adaptive control example."""
    print("Project 655: Modernized Adaptive Control Implementation")
    print("=" * 60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create simple adaptive controller (equivalent to original)
    controller = create_controller(
        controller_type="simple",
        state_dim=2,
        control_dim=1,
        dt=0.1,
        device="cpu",
        seed=42,
        initial_gain=1.0,
        adaptation_rate=0.02,
        damping=0.1,
    )
    
    # Create double integrator environment (equivalent to original simple model)
    environment = create_environment(
        env_type="double_integrator",
        dt=0.1,
        device="cpu",
        seed=42,
        mass=1.0,
        damping=0.1,
    )
    
    # Create step reference trajectory (equivalent to original desired_position=1.0)
    reference_func = create_reference_trajectory(
        trajectory_type="step",
        amplitude=1.0,
        step_time=2.0,
    )
    
    # Simulate for 10 seconds with 0.1s time step (same as original)
    time = np.arange(0, 10, 0.1)
    reference = reference_func(time)
    
    # Initialize simulation
    environment.reset()
    controller.reset()
    
    # Run simulation
    position_history = []
    velocity_history = []
    control_history = []
    gain_history = []
    
    print("Running simulation...")
    for i, t in enumerate(time):
        current_state = environment.state
        ref = reference[i]
        
        # Compute control (equivalent to original compute_control)
        control = controller.compute_control(current_state, ref)
        
        # Update parameters (equivalent to original gain adaptation)
        error = ref - current_state[0]  # Position error
        controller.update_parameters(current_state, control, error)
        
        # Step environment (equivalent to original position/velocity update)
        next_state = environment.step(control)
        
        # Store history (equivalent to original)
        position_history.append(current_state[0])
        velocity_history.append(current_state[1])
        control_history.append(control[0])
        gain_history.append(controller.gain)
    
    # Evaluate performance
    evaluator = ControlEvaluator(dt=0.1)
    metrics = evaluator.evaluate(
        time,
        np.array(position_history).reshape(-1, 1),
        np.array(reference).reshape(-1, 1),
        np.array(control_history).reshape(-1, 1),
        controller.parameter_history,
    )
    
    # Print results
    print("\nSimulation Results:")
    print("-" * 30)
    print(f"Final Position: {position_history[-1]:.4f}")
    print(f"Final Velocity: {velocity_history[-1]:.4f}")
    print(f"Final Gain: {gain_history[-1]:.4f}")
    print(f"RMSE: {metrics.rmse:.4f}")
    print(f"Settling Time: {metrics.settling_time:.2f}s")
    print(f"Control Effort: {metrics.control_effort:.2f}")
    
    # Create plots (equivalent to original plotting)
    print("\nGenerating plots...")
    plt.figure(figsize=(12, 10))
    
    # Plot 1: Position vs Time
    plt.subplot(3, 1, 1)
    plt.plot(time, position_history, label="Position", color='blue', linewidth=2)
    plt.plot(time, reference, label="Reference", color='red', linewidth=2, linestyle='--')
    plt.title('Position vs Time (Modernized Adaptive Control)')
    plt.xlabel('Time (s)')
    plt.ylabel('Position (m)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Velocity vs Time
    plt.subplot(3, 1, 2)
    plt.plot(time, velocity_history, label="Velocity", color='green', linewidth=2)
    plt.title('Velocity vs Time (Modernized Adaptive Control)')
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Control Force vs Time
    plt.subplot(3, 1, 3)
    plt.plot(time, control_history, label="Control Force", color='orange', linewidth=2)
    plt.title('Control Force vs Time (Modernized Adaptive Control)')
    plt.xlabel('Time (s)')
    plt.ylabel('Control Force (N)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    output_file = "modernized_adaptive_control_results.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {output_file}")
    
    # Show plot
    plt.show()
    
    print("\n" + "=" * 60)
    print("Modernized implementation completed successfully!")
    print("Key improvements:")
    print("- Clean, modular code structure")
    print("- Type hints and documentation")
    print("- Comprehensive evaluation metrics")
    print("- Extensible controller framework")
    print("- Multiple simulation environments")
    print("- Configuration management")
    print("- Safety disclaimers")
    print("=" * 60)


if __name__ == "__main__":
    main()
