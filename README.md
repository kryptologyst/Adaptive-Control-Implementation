# Adaptive Control Implementation

A comprehensive implementation of adaptive control algorithms for robotics applications, featuring multiple control strategies, simulation environments, and evaluation metrics.

## ⚠️ Safety Disclaimer

**This software is for research and educational purposes only. Do not use on real hardware without expert review and proper safety measures.**

This implementation is designed for simulation and learning purposes. Real-world deployment requires:
- Expert review by qualified control engineers
- Proper safety systems and emergency stops
- Hardware-specific testing and validation
- Compliance with relevant safety standards

## Features

### Adaptive Control Algorithms
- **Simple Adaptive Control**: Basic gain adaptation with PD control
- **Model Reference Adaptive Control (MRAC)**: Lyapunov-based parameter adaptation
- **Robust Adaptive Control**: Disturbance rejection and robustness
- **Learning-based Adaptive Control**: Neural network-based adaptation

### Simulation Environments
- **Double Integrator**: Simple second-order system
- **Simple Pendulum**: Nonlinear pendulum dynamics
- **Two-Link Arm**: Multi-DOF robotic manipulator
- **Quadrotor**: 6-DOF aerial vehicle

### Reference Trajectories
- **Step**: Step reference signals
- **Sinusoid**: Sinusoidal trajectories
- **Ramp**: Linear ramp trajectories
- **Chirp**: Frequency-swept signals

### Evaluation Metrics
- **Tracking Performance**: RMSE, MAE, max error
- **Transient Response**: Settling time, overshoot
- **Control Quality**: Control effort, smoothness
- **Adaptation**: Adaptation speed, parameter convergence
- **Stability**: Stability margins, robustness

## Installation

### Prerequisites
- Python 3.10+
- pip or conda

### Install Dependencies

```bash
# Install core dependencies
pip install -r requirements.txt

# For ROS 2 support (optional)
pip install -e ".[ros2]"

# For development
pip install -e ".[dev]"
```

### Verify Installation

```bash
python -c "import adaptive_control; print('Installation successful!')"
```

## Quick Start

### Command Line Interface

```bash
# Run simple adaptive control experiment
python adaptive_control_demo.py --controller simple --environment double_integrator --reference step

# Run benchmark comparing all controllers
python adaptive_control_demo.py --benchmark --environment pendulum --num_trials 20

# Run with custom configuration
python adaptive_control_demo.py --config config/learning.yaml
```

### Python API

```python
from adaptive_control.controllers.adaptive_controllers import create_controller
from adaptive_control.utils.simulation import create_environment
from adaptive_control.utils.evaluation import create_reference_trajectory

# Create controller and environment
controller = create_controller("simple", state_dim=2, control_dim=1)
environment = create_environment("double_integrator")

# Create reference trajectory
reference_func = create_reference_trajectory("step", amplitude=1.0)

# Run simulation
time = np.arange(0, 10, 0.01)
reference = reference_func(time)

for i, t in enumerate(time):
    state = environment.state
    ref = reference[i]
    
    control = controller.compute_control(state, ref)
    error = ref - state
    controller.update_parameters(state, control, error)
    
    environment.step(control)
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo_app.py
```

## Configuration

The system uses YAML configuration files for easy experimentation:

```yaml
# config/default.yaml
controller:
  type: "simple"
  initial_gain: 1.0
  adaptation_rate: 0.01

environment:
  type: "double_integrator"
  mass: 1.0

reference:
  type: "step"
  amplitude: 1.0
```

## Project Structure

```
adaptive-control-implementation/
├── src/adaptive_control/           # Core implementation
│   ├── controllers/                # Adaptive control algorithms
│   ├── planners/                   # Motion planning (future)
│   ├── estimators/                 # State estimation (future)
│   ├── learning/                   # Learning algorithms (future)
│   └── utils/                      # Utilities and tools
├── config/                         # Configuration files
├── data/                          # Data storage
├── results/                       # Experiment results
├── assets/                        # Generated assets
├── tests/                         # Unit tests
├── notebooks/                     # Jupyter notebooks
├── scripts/                       # Utility scripts
└── demo/                         # Demo applications
```

## Examples

### Basic Adaptive Control

```python
# Simple gain adaptation
controller = create_controller("simple", state_dim=2, control_dim=1)
environment = create_environment("double_integrator")

# Run simulation with step reference
reference_func = create_reference_trajectory("step", amplitude=2.0)
# ... simulation code ...
```

### Model Reference Adaptive Control

```python
# MRAC with custom reference model
controller = create_controller("mrac", state_dim=2, control_dim=1)
environment = create_environment("pendulum")

# Custom reference model (stable second-order system)
reference_model = [[-2.0, -1.0], [1.0, 0.0]]
controller.Am = np.array(reference_model)
# ... simulation code ...
```

### Benchmark Comparison

```python
from adaptive_control.utils.evaluation import BenchmarkSuite

# Compare all controllers
controllers = [
    create_controller("simple"),
    create_controller("mrac"),
    create_controller("robust"),
    create_controller("learning")
]

benchmark = BenchmarkSuite(num_trials=10)
results = benchmark.compare_controllers(controllers, environment, reference_func)
```

## Evaluation and Metrics

### Performance Metrics

- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **Settling Time**: Time to reach steady state
- **Overshoot**: Maximum overshoot percentage
- **Control Effort**: Integral of squared control
- **Control Smoothness**: Integral of squared control derivative
- **Stability Margin**: Inverse of error growth rate
- **Tracking Performance**: Inverse of RMSE
- **Adaptation Speed**: Rate of parameter change

### Benchmarking

```python
# Run comprehensive benchmark
benchmark = BenchmarkSuite(num_trials=20)
results = benchmark.run_benchmark(controller, environment, reference_func)

# Access statistical results
metrics = results["metrics"]
print(f"RMSE: {metrics['rmse']['mean']:.4f} ± {metrics['rmse']['std']:.4f}")
```

## Advanced Usage

### Custom Controllers

```python
from adaptive_control.controllers.adaptive_controllers import AdaptiveController

class CustomController(AdaptiveController):
    def compute_control(self, state, reference, **kwargs):
        # Custom control law
        error = reference - state
        control = self.custom_gain * error
        return control
    
    def update_parameters(self, state, control, error):
        # Custom parameter update
        self.custom_gain += self.adaptation_rate * np.linalg.norm(error)
```

### Custom Environments

```python
from adaptive_control.utils.simulation import SimulationEnvironment

class CustomEnvironment(SimulationEnvironment):
    def dynamics(self, state, control, t):
        # Custom system dynamics
        x, v = state
        u = control[0]
        return np.array([v, u])  # Simple integrator
```

### ROS 2 Integration

```python
# ROS 2 node for real-time control
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState

class AdaptiveControlNode(Node):
    def __init__(self):
        super().__init__('adaptive_control_node')
        self.controller = create_controller("mrac", state_dim=6, control_dim=6)
        # ... ROS 2 setup ...
```

## Testing

```bash
# Run unit tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test
pytest tests/test_controllers.py::test_simple_controller
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run linting and tests
6. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Set up pre-commit hooks
pre-commit install

# Run linting
black src/ tests/
ruff check src/ tests/
mypy src/
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{adaptive_control_implementation,
  title={Adaptive Control Implementation},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Adaptive-Control-Implementation}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Control theory foundations from classical adaptive control literature
- Implementation inspired by modern robotics control frameworks
- Evaluation metrics based on control system performance standards

## Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the examples and tutorials

## Roadmap

- [ ] ROS 2 integration improvements
- [ ] Additional control algorithms (sliding mode, backstepping)
- [ ] Real-time hardware interface
- [ ] Advanced learning algorithms (RL, imitation learning)
- [ ] Multi-robot coordination
- [ ] Sim-to-real transfer capabilities
# Adaptive-Control-Implementation
