"""Configuration management for adaptive control systems."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


@dataclass
class ControllerConfig:
    """Configuration for adaptive controllers."""

    type: str = "simple"
    state_dim: int = 2
    control_dim: int = 1
    dt: float = 0.01
    device: str = "cpu"
    seed: Optional[int] = None

    # Simple controller parameters
    initial_gain: float = 1.0
    adaptation_rate: float = 0.01
    damping: float = 0.1

    # MRAC parameters
    reference_model: Optional[List[List[float]]] = None
    mrac_adaptation_rate: float = 0.1

    # Robust controller parameters
    robustness_param: float = 0.1

    # Learning controller parameters
    hidden_dim: int = 64
    learning_rate: float = 0.001


@dataclass
class EnvironmentConfig:
    """Configuration for simulation environments."""

    type: str = "double_integrator"
    dt: float = 0.01
    device: str = "cpu"
    seed: Optional[int] = None

    # Pendulum parameters
    mass: float = 1.0
    length: float = 1.0
    gravity: float = 9.81
    damping: float = 0.1

    # Two-link arm parameters
    m1: float = 1.0
    m2: float = 1.0
    l1: float = 1.0
    l2: float = 1.0

    # Quadrotor parameters
    quad_mass: float = 1.0
    Ixx: float = 0.1
    Iyy: float = 0.1
    Izz: float = 0.2


@dataclass
class EvaluationConfig:
    """Configuration for evaluation and benchmarking."""

    dt: float = 0.01
    settling_threshold: float = 0.02
    overshoot_threshold: float = 0.05
    num_trials: int = 10
    trial_duration: float = 10.0
    seed: Optional[int] = None


@dataclass
class ReferenceConfig:
    """Configuration for reference trajectories."""

    type: str = "step"
    amplitude: float = 1.0
    frequency: float = 0.5
    step_time: float = 2.0
    slope: float = 0.1
    start_time: float = 1.0
    f0: float = 0.1
    f1: float = 2.0


@dataclass
class ExperimentConfig:
    """Configuration for complete experiments."""

    controller: ControllerConfig = field(default_factory=ControllerConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)

    # Experiment metadata
    name: str = "adaptive_control_experiment"
    description: str = "Adaptive control experiment"
    tags: List[str] = field(default_factory=list)

    # Output configuration
    output_dir: str = "results"
    save_results: bool = True
    save_plots: bool = True
    save_videos: bool = False

    # Logging configuration
    log_level: str = "INFO"
    log_file: Optional[str] = None


class ConfigManager:
    """Manager for configuration files and settings."""

    def __init__(self, config_dir: str = "config") -> None:
        """Initialize configuration manager.

        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = config_dir
        self.configs: Dict[str, ExperimentConfig] = {}

    def load_config(self, config_file: str) -> ExperimentConfig:
        """Load configuration from file.

        Args:
            config_file: Path to configuration file

        Returns:
            Loaded configuration
        """
        try:
            with open(config_file, "r") as f:
                config_dict = yaml.safe_load(f)

            config = self._dict_to_config(config_dict)
            self.configs[config.name] = config

            logger.info(f"Loaded configuration from {config_file}")
            return config

        except Exception as e:
            logger.error(f"Failed to load configuration from {config_file}: {e}")
            raise

    def save_config(self, config: ExperimentConfig, config_file: str) -> None:
        """Save configuration to file.

        Args:
            config: Configuration to save
            config_file: Path to output file
        """
        try:
            config_dict = self._config_to_dict(config)

            with open(config_file, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False)

            logger.info(f"Saved configuration to {config_file}")

        except Exception as e:
            logger.error(f"Failed to save configuration to {config_file}: {e}")
            raise

    def get_default_config(self) -> ExperimentConfig:
        """Get default configuration.

        Returns:
            Default configuration
        """
        return ExperimentConfig()

    def create_config_from_dict(self, config_dict: Dict[str, Any]) -> ExperimentConfig:
        """Create configuration from dictionary.

        Args:
            config_dict: Configuration dictionary

        Returns:
            Created configuration
        """
        return self._dict_to_config(config_dict)

    def _dict_to_config(self, config_dict: Dict[str, Any]) -> ExperimentConfig:
        """Convert dictionary to configuration object."""
        # Extract sub-configurations
        controller_config = ControllerConfig(**config_dict.get("controller", {}))
        environment_config = EnvironmentConfig(**config_dict.get("environment", {}))
        evaluation_config = EvaluationConfig(**config_dict.get("evaluation", {}))
        reference_config = ReferenceConfig(**config_dict.get("reference", {}))

        # Create main configuration
        experiment_config = ExperimentConfig(
            controller=controller_config,
            environment=environment_config,
            evaluation=evaluation_config,
            reference=reference_config,
            name=config_dict.get("name", "adaptive_control_experiment"),
            description=config_dict.get("description", "Adaptive control experiment"),
            tags=config_dict.get("tags", []),
            output_dir=config_dict.get("output_dir", "results"),
            save_results=config_dict.get("save_results", True),
            save_plots=config_dict.get("save_plots", True),
            save_videos=config_dict.get("save_videos", False),
            log_level=config_dict.get("log_level", "INFO"),
            log_file=config_dict.get("log_file"),
        )

        return experiment_config

    def _config_to_dict(self, config: ExperimentConfig) -> Dict[str, Any]:
        """Convert configuration object to dictionary."""
        return {
            "controller": {
                "type": config.controller.type,
                "state_dim": config.controller.state_dim,
                "control_dim": config.controller.control_dim,
                "dt": config.controller.dt,
                "device": config.controller.device,
                "seed": config.controller.seed,
                "initial_gain": config.controller.initial_gain,
                "adaptation_rate": config.controller.adaptation_rate,
                "damping": config.controller.damping,
                "reference_model": config.controller.reference_model,
                "mrac_adaptation_rate": config.controller.mrac_adaptation_rate,
                "robustness_param": config.controller.robustness_param,
                "hidden_dim": config.controller.hidden_dim,
                "learning_rate": config.controller.learning_rate,
            },
            "environment": {
                "type": config.environment.type,
                "dt": config.environment.dt,
                "device": config.environment.device,
                "seed": config.environment.seed,
                "mass": config.environment.mass,
                "length": config.environment.length,
                "gravity": config.environment.gravity,
                "damping": config.environment.damping,
                "m1": config.environment.m1,
                "m2": config.environment.m2,
                "l1": config.environment.l1,
                "l2": config.environment.l2,
                "quad_mass": config.environment.quad_mass,
                "Ixx": config.environment.Ixx,
                "Iyy": config.environment.Iyy,
                "Izz": config.environment.Izz,
            },
            "evaluation": {
                "dt": config.evaluation.dt,
                "settling_threshold": config.evaluation.settling_threshold,
                "overshoot_threshold": config.evaluation.overshoot_threshold,
                "num_trials": config.evaluation.num_trials,
                "trial_duration": config.evaluation.trial_duration,
                "seed": config.evaluation.seed,
            },
            "reference": {
                "type": config.reference.type,
                "amplitude": config.reference.amplitude,
                "frequency": config.reference.frequency,
                "step_time": config.reference.step_time,
                "slope": config.reference.slope,
                "start_time": config.reference.start_time,
                "f0": config.reference.f0,
                "f1": config.reference.f1,
            },
            "name": config.name,
            "description": config.description,
            "tags": config.tags,
            "output_dir": config.output_dir,
            "save_results": config.save_results,
            "save_plots": config.save_plots,
            "save_videos": config.save_videos,
            "log_level": config.log_level,
            "log_file": config.log_file,
        }


def load_config_from_file(config_file: str) -> ExperimentConfig:
    """Load configuration from file.

    Args:
        config_file: Path to configuration file

    Returns:
        Loaded configuration
    """
    manager = ConfigManager()
    return manager.load_config(config_file)


def save_config_to_file(config: ExperimentConfig, config_file: str) -> None:
    """Save configuration to file.

    Args:
        config: Configuration to save
        config_file: Path to output file
    """
    manager = ConfigManager()
    manager.save_config(config, config_file)


def create_config_from_cli(args: Dict[str, Any]) -> ExperimentConfig:
    """Create configuration from command line arguments.

    Args:
        args: Command line arguments

    Returns:
        Created configuration
    """
    config = ExperimentConfig()

    # Update configuration based on arguments
    if "controller_type" in args:
        config.controller.type = args["controller_type"]
    if "environment_type" in args:
        config.environment.type = args["environment_type"]
    if "reference_type" in args:
        config.reference.type = args["reference_type"]
    if "num_trials" in args:
        config.evaluation.num_trials = args["num_trials"]
    if "trial_duration" in args:
        config.evaluation.trial_duration = args["trial_duration"]
    if "output_dir" in args:
        config.output_dir = args["output_dir"]
    if "seed" in args:
        config.controller.seed = args["seed"]
        config.environment.seed = args["seed"]
        config.evaluation.seed = args["seed"]

    return config
