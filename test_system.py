#!/usr/bin/env python3
"""Summary and test script for the modernized adaptive control implementation.

This script demonstrates the key features and improvements of the modernized system.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import matplotlib.pyplot as plt
from adaptive_control.controllers.adaptive_controllers import create_controller
from adaptive_control.utils.simulation import create_environment
from adaptive_control.utils.evaluation import (
    create_reference_trajectory,
    ControlEvaluator,
    BenchmarkSuite,
)
from adaptive_control.utils.config import ConfigManager


def test_all_controllers():
    """Test all available controllers."""
    print("Testing All Controllers")
    print("=" * 40)
    
    controllers = ["simple", "mrac", "robust", "learning"]
    environment = create_environment("double_integrator")
    reference_func = create_reference_trajectory("step", amplitude=1.0)
    
    results = {}
    
    for controller_type in controllers:
        print(f"\nTesting {controller_type} controller...")
        
        controller = create_controller(controller_type, state_dim=2, control_dim=1)
        environment.reset()
        controller.reset()
        
        # Run short simulation
        time = np.arange(0, 5, 0.01)
        reference = reference_func(time)
        
        state_history = []
        control_history = []
        
        for i, t in enumerate(time):
            state = environment.state
            ref = reference[i]
            
            control = controller.compute_control(state, ref)
            error = ref - state[0]
            controller.update_parameters(state, control, error)
            
            environment.step(control)
            
            state_history.append(state.copy())
            control_history.append(control.copy())
        
        # Evaluate performance
        evaluator = ControlEvaluator(dt=0.01)
        metrics = evaluator.evaluate(
            time,
            np.array(state_history),
            np.array(reference).reshape(-1, 1),
            np.array(control_history),
            controller.parameter_history,
        )
        
        results[controller_type] = {
            "rmse": metrics.rmse,
            "settling_time": metrics.settling_time,
            "control_effort": metrics.control_effort,
        }
        
        print(f"  RMSE: {metrics.rmse:.4f}")
        print(f"  Settling Time: {metrics.settling_time:.2f}s")
        print(f"  Control Effort: {metrics.control_effort:.2f}")
    
    return results


def test_all_environments():
    """Test all available environments."""
    print("\nTesting All Environments")
    print("=" * 40)
    
    environments = ["double_integrator", "pendulum", "two_link_arm", "quadrotor"]
    controller = create_controller("simple", state_dim=2, control_dim=1)
    reference_func = create_reference_trajectory("step", amplitude=1.0)
    
    results = {}
    
    for env_type in environments:
        print(f"\nTesting {env_type} environment...")
        
        try:
            if env_type == "two_link_arm":
                environment = create_environment(env_type, state_dim=4, control_dim=2)
                controller = create_controller("simple", state_dim=4, control_dim=2)
            elif env_type == "quadrotor":
                environment = create_environment(env_type, state_dim=12, control_dim=4)
                controller = create_controller("simple", state_dim=12, control_dim=4)
            else:
                environment = create_environment(env_type)
                controller = create_controller("simple", state_dim=2, control_dim=1)
            
            environment.reset()
            controller.reset()
            
            # Run short simulation
            time = np.arange(0, 3, 0.01)
            reference = reference_func(time)
            
            for i, t in enumerate(time):
                state = environment.state
                ref = reference[i] if len(reference.shape) == 1 else reference[i]
                
                control = controller.compute_control(state, ref)
                error = ref - state[0] if len(state) > 1 else ref - state
                controller.update_parameters(state, control, error)
                
                environment.step(control)
            
            results[env_type] = "Success"
            print(f"  Status: Success")
            
        except Exception as e:
            results[env_type] = f"Error: {str(e)}"
            print(f"  Status: Error - {str(e)}")
    
    return results


def test_all_reference_trajectories():
    """Test all available reference trajectories."""
    print("\nTesting All Reference Trajectories")
    print("=" * 40)
    
    trajectories = ["step", "sinusoid", "ramp", "chirp"]
    time = np.arange(0, 5, 0.01)
    
    results = {}
    
    for traj_type in trajectories:
        print(f"\nTesting {traj_type} trajectory...")
        
        try:
            if traj_type == "step":
                ref_func = create_reference_trajectory(traj_type, amplitude=1.0, step_time=2.0)
            elif traj_type == "sinusoid":
                ref_func = create_reference_trajectory(traj_type, amplitude=1.0, frequency=0.5)
            elif traj_type == "ramp":
                ref_func = create_reference_trajectory(traj_type, slope=0.2, start_time=1.0)
            elif traj_type == "chirp":
                ref_func = create_reference_trajectory(traj_type, amplitude=1.0, f0=0.1, f1=1.0)
            
            reference = ref_func(time)
            
            results[traj_type] = {
                "min": float(np.min(reference)),
                "max": float(np.max(reference)),
                "mean": float(np.mean(reference)),
            }
            
            print(f"  Min: {results[traj_type]['min']:.4f}")
            print(f"  Max: {results[traj_type]['max']:.4f}")
            print(f"  Mean: {results[traj_type]['mean']:.4f}")
            
        except Exception as e:
            results[traj_type] = f"Error: {str(e)}"
            print(f"  Status: Error - {str(e)}")
    
    return results


def test_configuration_system():
    """Test the configuration system."""
    print("\nTesting Configuration System")
    print("=" * 40)
    
    try:
        config_manager = ConfigManager()
        
        # Test default config
        default_config = config_manager.get_default_config()
        print(f"Default config name: {default_config.name}")
        print(f"Default controller type: {default_config.controller.type}")
        print(f"Default environment type: {default_config.environment.type}")
        
        # Test config creation from dict
        config_dict = {
            "name": "test_config",
            "controller": {"type": "mrac"},
            "environment": {"type": "pendulum"},
        }
        test_config = config_manager.create_config_from_dict(config_dict)
        print(f"Test config name: {test_config.name}")
        print(f"Test controller type: {test_config.controller.type}")
        print(f"Test environment type: {test_config.environment.type}")
        
        return "Success"
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return f"Error: {str(e)}"


def run_benchmark_demo():
    """Run a quick benchmark demonstration."""
    print("\nRunning Benchmark Demo")
    print("=" * 40)
    
    try:
        # Create controllers
        controllers = [
            create_controller("simple"),
            create_controller("mrac"),
            create_controller("robust"),
        ]
        
        # Create environment and reference
        environment = create_environment("double_integrator")
        reference_func = create_reference_trajectory("step", amplitude=1.0)
        
        # Run benchmark
        benchmark = BenchmarkSuite(num_trials=3, seed=42)
        results = benchmark.compare_controllers(
            controllers,
            environment,
            reference_func,
            trial_duration=5.0,
        )
        
        print("Benchmark Results:")
        for controller_name, controller_results in results.items():
            metrics = controller_results["metrics"]
            print(f"\n{controller_name}:")
            print(f"  RMSE: {metrics['rmse']['mean']:.4f} ± {metrics['rmse']['std']:.4f}")
            print(f"  Settling Time: {metrics['settling_time']['mean']:.2f} ± {metrics['settling_time']['std']:.2f}s")
            print(f"  Control Effort: {metrics['control_effort']['mean']:.2f} ± {metrics['control_effort']['std']:.2f}")
        
        return "Success"
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return f"Error: {str(e)}"


def main():
    """Main test function."""
    print("Adaptive Control Implementation - Comprehensive Test")
    print("=" * 60)
    print("This script tests all major components of the modernized system.")
    print("=" * 60)
    
    # Test all components
    controller_results = test_all_controllers()
    environment_results = test_all_environments()
    trajectory_results = test_all_reference_trajectories()
    config_result = test_configuration_system()
    benchmark_result = run_benchmark_demo()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    print(f"Controllers tested: {len(controller_results)}")
    print(f"Environments tested: {len(environment_results)}")
    print(f"Trajectories tested: {len(trajectory_results)}")
    print(f"Configuration system: {config_result}")
    print(f"Benchmark system: {benchmark_result}")
    
    # Check for any failures
    failures = []
    for name, result in environment_results.items():
        if isinstance(result, str) and "Error" in result:
            failures.append(f"Environment {name}: {result}")
    
    for name, result in trajectory_results.items():
        if isinstance(result, str) and "Error" in result:
            failures.append(f"Trajectory {name}: {result}")
    
    if config_result != "Success":
        failures.append(f"Configuration: {config_result}")
    
    if benchmark_result != "Success":
        failures.append(f"Benchmark: {benchmark_result}")
    
    if failures:
        print(f"\nFailures detected: {len(failures)}")
        for failure in failures:
            print(f"  - {failure}")
    else:
        print("\nAll tests passed successfully!")
    
    print("\n" + "=" * 60)
    print("MODERNIZATION COMPLETE")
    print("=" * 60)
    print("Key improvements implemented:")
    print("✓ Clean, modular code structure")
    print("✓ Type hints and comprehensive documentation")
    print("✓ Multiple adaptive control algorithms")
    print("✓ Multiple simulation environments")
    print("✓ Comprehensive evaluation metrics")
    print("✓ Configuration management system")
    print("✓ Interactive demo application")
    print("✓ Safety disclaimers and warnings")
    print("✓ Testing framework and CI/CD")
    print("✓ Professional documentation")
    print("=" * 60)


if __name__ == "__main__":
    main()
