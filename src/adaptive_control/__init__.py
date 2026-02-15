"""Adaptive Control Implementation Package.

A comprehensive implementation of adaptive control algorithms for robotics applications.
"""

__version__ = "1.0.0"
__author__ = "Robotics Research Team"
__email__ = "research@example.com"

from .controllers.adaptive_controllers import (
    AdaptiveController,
    SimpleAdaptiveController,
    MRACController,
    RobustAdaptiveController,
    LearningAdaptiveController,
    create_controller,
)

from .utils.simulation import (
    SimulationEnvironment,
    SimplePendulum,
    DoubleIntegrator,
    TwoLinkArm,
    Quadrotor,
    create_environment,
)

from .utils.evaluation import (
    ControlMetrics,
    ControlEvaluator,
    BenchmarkSuite,
    Leaderboard,
    create_reference_trajectory,
)

from .utils.config import (
    ControllerConfig,
    EnvironmentConfig,
    EvaluationConfig,
    ReferenceConfig,
    ExperimentConfig,
    ConfigManager,
    load_config_from_file,
    save_config_to_file,
    create_config_from_cli,
)

__all__ = [
    # Controllers
    "AdaptiveController",
    "SimpleAdaptiveController", 
    "MRACController",
    "RobustAdaptiveController",
    "LearningAdaptiveController",
    "create_controller",
    
    # Environments
    "SimulationEnvironment",
    "SimplePendulum",
    "DoubleIntegrator", 
    "TwoLinkArm",
    "Quadrotor",
    "create_environment",
    
    # Evaluation
    "ControlMetrics",
    "ControlEvaluator",
    "BenchmarkSuite",
    "Leaderboard",
    "create_reference_trajectory",
    
    # Configuration
    "ControllerConfig",
    "EnvironmentConfig",
    "EvaluationConfig",
    "ReferenceConfig",
    "ExperimentConfig",
    "ConfigManager",
    "load_config_from_file",
    "save_config_to_file",
    "create_config_from_cli",
]
