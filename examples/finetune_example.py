#!/usr/bin/env python3
"""
Example script demonstrating the new modular finetuning system.
This shows how to use the system programmatically.
"""

import os
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from QEfficient.finetune.core import Trainer, ConfigManager
from QEfficient.finetune.utils.logging_utils import logger


def create_basic_config():
    """Create a basic configuration for demonstration."""
    config = {
        "model": {
            "name": "meta-llama/Llama-3.2-1B",
            "torch_dtype": "float16",
            "use_cache": False,
            "attn_implementation": "sdpa"
        },
        "dataset": {
            "name": "alpaca_dataset",
            "data_path": "alpaca_data.json",
            "train_split": 0.95,
            "val_split": 0.05
        },
        "optimizer": {
            "name": "adamw",
            "lr": 3e-4,
            "weight_decay": 0.0,
            "betas": [0.9, 0.999],
            "eps": 1e-8
        },
        "scheduler": {
            "name": "step",
            "step_size": 1,
            "gamma": 0.85
        },
        "train_batch_size": 1,
        "val_batch_size": 1,
        "num_epochs": 1,
        "gradient_accumulation_steps": 4,
        "context_length": 2048,
        "device": "qaic",
        "output_dir": "example_training_results",
        "save_model": True,
        "save_metrics": True,
        "run_validation": True,
        "use_peft": True,
        "peft_method": "lora",
        "seed": 42
    }
    return config


def create_advanced_config():
    """Create an advanced configuration with custom components."""
    config = {
        "model": {
            "name": "meta-llama/Llama-3.2-1B",
            "torch_dtype": "float16",
            "use_cache": False,
            "attn_implementation": "sdpa"
        },
        "dataset": {
            "name": "gsm8k_dataset",
            "data_path": "gsm8k_data.json",
            "train_split": 0.9,
            "val_split": 0.1
        },
        "optimizer": {
            "name": "lion",
            "lr": 1e-4,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999]
        },
        "scheduler": {
            "name": "custom_cosine",
            "warmup_steps": 100,
            "total_steps": 1000,
            "min_lr": 1e-6
        },
        "train_batch_size": 2,
        "val_batch_size": 2,
        "num_epochs": 2,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "context_length": 4096,
        "device": "cuda",
        "output_dir": "advanced_training_results",
        "save_model": True,
        "save_metrics": True,
        "run_validation": True,
        "validation_steps": 50,
        "use_peft": True,
        "peft_method": "lora",
        "seed": 12345
    }
    return config


def demonstrate_component_registry():
    """Demonstrate the component registry functionality."""
    from QEfficient.finetune.core.component_registry import registry
    
    print("=== Component Registry Demonstration ===")
    
    # List available components
    print(f"Available optimizers: {registry.list_optimizers()}")
    print(f"Available schedulers: {registry.list_schedulers()}")
    print(f"Available datasets: {registry.list_datasets()}")
    print(f"Available metrics: {registry.list_metrics()}")
    
    # Get specific components
    optimizer_class = registry.get_optimizer("adamw")
    scheduler_class = registry.get_scheduler("step")
    dataset_class = registry.get_dataset("alpaca_dataset")
    
    print(f"AdamW optimizer class: {optimizer_class}")
    print(f"Step scheduler class: {scheduler_class}")
    print(f"Alpaca dataset class: {dataset_class}")
    print()


def demonstrate_config_manager():
    """Demonstrate the configuration manager functionality."""
    print("=== Configuration Manager Demonstration ===")
    
    # Create configuration manager
    config_manager = ConfigManager()
    
    # Load configuration
    config = create_basic_config()
    config_manager.update_config(config)
    
    # Validate configuration
    try:
        config_manager.validate_config()
        print("Configuration validation passed!")
    except ValueError as e:
        print(f"Configuration validation failed: {e}")
    
    # Access configuration
    print(f"Model name: {config_manager.model.name}")
    print(f"Dataset name: {config_manager.dataset.name}")
    print(f"Optimizer name: {config_manager.optimizer.name}")
    print(f"Learning rate: {config_manager.optimizer.lr}")
    
    # Get component configurations
    optimizer_config = config_manager.get_optimizer_config()
    scheduler_config = config_manager.get_scheduler_config()
    dataset_config = config_manager.get_dataset_config()
    
    print(f"Optimizer config: {optimizer_config}")
    print(f"Scheduler config: {scheduler_config}")
    print(f"Dataset config: {dataset_config}")
    print()


def demonstrate_trainer_setup():
    """Demonstrate trainer setup (without actual training)."""
    print("=== Trainer Setup Demonstration ===")
    
    # Create configuration
    config_manager = ConfigManager()
    config = create_basic_config()
    config_manager.update_config(config)
    
    # Create trainer
    try:
        trainer = Trainer(config_manager)
        print("Trainer created successfully!")
        print(f"Trainer configuration: {trainer.config.to_dict()}")
    except Exception as e:
        print(f"Failed to create trainer: {e}")
    
    print()


def demonstrate_custom_component():
    """Demonstrate how to add a custom component."""
    print("=== Custom Component Demonstration ===")
    
    from QEfficient.finetune.components.optimizers import BaseOptimizer
    from QEfficient.finetune.core.component_registry import registry
    import torch.optim as optim
    
    # Define a custom optimizer
    class CustomAdamOptimizer(BaseOptimizer):
        """Custom Adam optimizer with additional features."""
        
        def _create_optimizer(self):
            return optim.Adam(
                self.model_params,
                lr=self.kwargs.get('lr', 1e-3),
                weight_decay=self.kwargs.get('weight_decay', 0.0),
                betas=self.kwargs.get('betas', (0.9, 0.999)),
                eps=self.kwargs.get('eps', 1e-8),
                amsgrad=self.kwargs.get('amsgrad', False)
            )
    
    # Register the custom optimizer
    registry.register_optimizer("custom_adam", CustomAdamOptimizer)
    
    # Verify registration
    print(f"Available optimizers after registration: {registry.list_optimizers()}")
    
    # Test creating the custom optimizer
    try:
        from QEfficient.finetune.core.component_registry import ComponentFactory
        
        # This would normally be done with actual model parameters
        # For demonstration, we'll just show the concept
        print("Custom optimizer registered successfully!")
        print("You can now use 'custom_adam' in your configuration files.")
    except Exception as e:
        print(f"Failed to register custom optimizer: {e}")
    
    print()


def main():
    """Main demonstration function."""
    print("Modular Fine-tuning System Demonstration")
    print("=" * 50)
    print()
    
    # Check if required data files exist
    alpaca_data_path = "alpaca_data.json"
    gsm8k_data_path = "gsm8k_data.json"
    
    if not os.path.exists(alpaca_data_path):
        print(f"Warning: {alpaca_data_path} not found. Please download the Alpaca dataset.")
        print("You can download it with:")
        print("wget -c https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/refs/heads/main/alpaca_data.json")
        print()
    
    if not os.path.exists(gsm8k_data_path):
        print(f"Warning: {gsm8k_data_path} not found. Please download the GSM8K dataset.")
        print()
    
    # Demonstrate each component
    demonstrate_component_registry()
    demonstrate_config_manager()
    demonstrate_trainer_setup()
    demonstrate_custom_component()
    
    print("=== Usage Examples ===")
    print("To run training with the new system:")
    print()
    print("1. Using configuration file:")
    print("   python -m QEfficient.cloud.finetune_v2 --config configs/finetune_example.yaml")
    print()
    print("2. Using command-line arguments:")
    print("   python -m QEfficient.cloud.finetune_v2 \\")
    print("       --model.name 'meta-llama/Llama-3.2-1B' \\")
    print("       --dataset.name 'alpaca_dataset' \\")
    print("       --optimizer.name 'adamw' \\")
    print("       --optimizer.lr 3e-4")
    print()
    print("3. Programmatically:")
    print("   from QEfficient.finetune.core import Trainer, ConfigManager")
    print("   config_manager = ConfigManager()")
    print("   config_manager.update_config(your_config_dict)")
    print("   trainer = Trainer(config_manager)")
    print("   results = trainer.train()")
    print()
    
    print("Demonstration completed!")
    print("For more information, see the README.md file in the finetune directory.")


if __name__ == "__main__":
    main() 