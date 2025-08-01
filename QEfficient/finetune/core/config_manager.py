"""
Configuration manager for handling all training configurations.
Provides centralized configuration loading, validation, and management.
"""

import os
import yaml
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional, Union
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class OptimizerConfig:
    """Configuration for optimizers."""
    name: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    amsgrad: bool = False
    # Additional optimizer-specific parameters
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulerConfig:
    """Configuration for learning rate schedulers."""
    name: str = "step"
    step_size: int = 1
    gamma: float = 0.85
    # Additional scheduler-specific parameters
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetConfig:
    """Configuration for datasets."""
    name: str = "alpaca_dataset"
    data_path: str = ""
    train_split: float = 0.95
    val_split: float = 0.05
    max_length: Optional[int] = None
    # Additional dataset-specific parameters
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    """Configuration for models."""
    name: str = "meta-llama/Llama-3.2-1B"
    tokenizer_name: Optional[str] = None
    torch_dtype: str = "float16"
    use_cache: bool = False
    attn_implementation: str = "sdpa"
    device_map: Optional[str] = None
    # Additional model-specific parameters
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    """Main training configuration."""
    # Model configuration
    model: ModelConfig = field(default_factory=ModelConfig)
    
    # Dataset configuration
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    
    # Optimizer configuration
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    
    # Scheduler configuration
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    
    # Training parameters
    train_batch_size: int = 1
    val_batch_size: int = 1
    num_epochs: int = 1
    max_train_steps: int = 0
    max_eval_steps: int = 0
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = False
    context_length: Optional[int] = None
    
    # Mixed precision
    use_autocast: bool = True
    grad_scaler: bool = True
    
    # Device and distributed training
    device: str = "qaic"
    enable_ddp: bool = False
    enable_pp: bool = False
    num_pp_stages: int = 1
    num_workers_dataloader: int = 1
    
    # Validation
    run_validation: bool = True
    validation_steps: int = 100
    
    # Logging and saving
    output_dir: str = "training_results"
    save_model: bool = True
    save_metrics: bool = True
    intermediate_step_save: int = 1000
    log_level: str = "INFO"
    
    # Convergence
    convergence_counter: int = 5
    convergence_loss: float = 1e-4
    
    # PEFT configuration
    use_peft: bool = True
    peft_method: str = "lora"
    peft_config_file: Optional[str] = None
    from_peft_checkpoint: Optional[str] = None
    
    # Batching strategy
    batching_strategy: str = "packing"
    
    # Profiling
    use_profiler: bool = False
    
    # Reproducibility
    seed: int = 42
    
    # Additional parameters
    extra_params: Dict[str, Any] = field(default_factory=dict)


class ConfigManager:
    """Manages configuration loading, validation, and updates."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config = TrainingConfig()
        
        if config_path:
            self.load_config(config_path)
    
    def load_config(self, config_path: str) -> None:
        """Load configuration from file."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        if config_path.suffix.lower() in ['.yaml', '.yml']:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
        
        self.update_config(config_dict)
    
    def update_config(self, config_dict: Dict[str, Any]) -> None:
        """Update configuration with dictionary values."""
        for key, value in config_dict.items():
            if hasattr(self.config, key):
                if isinstance(value, dict) and hasattr(getattr(self.config, key), '__dataclass_fields__'):
                    # Update nested dataclass
                    nested_config = getattr(self.config, key)
                    for nested_key, nested_value in value.items():
                        if hasattr(nested_config, nested_key):
                            setattr(nested_config, nested_key, nested_value)
                else:
                    setattr(self.config, key, value)
            else:
                # Store unknown parameters in extra_params
                self.config.extra_params[key] = value
    
    def save_config(self, output_path: str) -> None:
        """Save current configuration to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = asdict(self.config)
        
        if output_path.suffix.lower() in ['.yaml', '.yml']:
            with open(output_path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        elif output_path.suffix.lower() == '.json':
            with open(output_path, 'w') as f:
                json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported output file format: {output_path.suffix}")
    
    def validate_config(self) -> None:
        """Validate configuration parameters."""
        errors = []
        
        # Validate model configuration
        if not self.config.model.name:
            errors.append("Model name is required")
        
        # Validate dataset configuration
        if not self.config.dataset.name:
            errors.append("Dataset name is required")
        
        # Validate training parameters
        if self.config.train_batch_size <= 0:
            errors.append("Train batch size must be positive")
        
        if self.config.val_batch_size <= 0:
            errors.append("Validation batch size must be positive")
        
        if self.config.num_epochs <= 0:
            errors.append("Number of epochs must be positive")
        
        if self.config.gradient_accumulation_steps <= 0:
            errors.append("Gradient accumulation steps must be positive")
        
        # Validate optimizer configuration
        if self.config.optimizer.lr <= 0:
            errors.append("Learning rate must be positive")
        
        if self.config.optimizer.weight_decay < 0:
            errors.append("Weight decay must be non-negative")
        
        # Validate scheduler configuration
        if self.config.scheduler.gamma <= 0:
            errors.append("Scheduler gamma must be positive")
        
        if self.config.scheduler.step_size <= 0:
            errors.append("Scheduler step size must be positive")
        
        # Validate device configuration
        valid_devices = ['cpu', 'cuda', 'qaic']
        if self.config.device not in valid_devices:
            errors.append(f"Device must be one of {valid_devices}")
        
        # Validate distributed training
        if self.config.enable_pp and self.config.num_pp_stages <= 1:
            errors.append("Pipeline parallelism requires num_pp_stages > 1")
        
        if errors:
            raise ValueError(f"Configuration validation failed:\n" + "\n".join(f"- {error}" for error in errors))
    
    def get_optimizer_config(self) -> Dict[str, Any]:
        """Get optimizer configuration as dictionary."""
        optimizer_dict = asdict(self.config.optimizer)
        # Remove name from extra_params to avoid duplication
        optimizer_dict.pop('extra_params', None)
        return optimizer_dict
    
    def get_scheduler_config(self) -> Dict[str, Any]:
        """Get scheduler configuration as dictionary."""
        scheduler_dict = asdict(self.config.scheduler)
        # Remove name from extra_params to avoid duplication
        scheduler_dict.pop('extra_params', None)
        return scheduler_dict
    
    def get_dataset_config(self) -> Dict[str, Any]:
        """Get dataset configuration as dictionary."""
        dataset_dict = asdict(self.config.dataset)
        # Remove name from extra_params to avoid duplication
        dataset_dict.pop('extra_params', None)
        return dataset_dict
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration as dictionary."""
        model_dict = asdict(self.config.model)
        # Remove name from extra_params to avoid duplication
        model_dict.pop('extra_params', None)
        return model_dict
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self.config)
    
    def __getattr__(self, name: str) -> Any:
        """Allow direct access to config attributes."""
        if hasattr(self.config, name):
            return getattr(self.config, name)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'") 