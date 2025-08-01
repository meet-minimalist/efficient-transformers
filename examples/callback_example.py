"""
Example script demonstrating the callback system usage.
This script shows how to create and use callbacks programmatically.
"""

import logging
from pathlib import Path

from QEfficient.finetune.core import (
    ConfigManager, TrainerFactory, 
    CheckpointCallback, ConvergenceCallback, MaxStepCallback, 
    LoggingCallback, LearningRateCallback, CallbackManager
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_custom_callback_example():
    """Example of creating and using callbacks programmatically."""
    
    # Create a basic configuration
    config = ConfigManager()
    config.model = {"name": "meta-llama/Llama-3.2-1B", "type": "hf"}
    config.dataset = {"name": "alpaca_dataset", "data_path": "path/to/data.json"}
    config.optimizer = {"name": "adamw", "lr": 3e-4}
    config.scheduler = {"name": "cosine", "warmup_steps": 100}
    config.loss = {"name": "cross_entropy"}
    config.training_method = "sft"
    config.output_dir = "callback_example_results"
    config.train_batch_size = 4
    config.num_epochs = 3
    config.max_train_steps = 100
    config.run_validation = True
    config.save_model = True
    
    # Create custom callbacks
    callbacks = [
        # Enhanced logging
        LoggingCallback(
            log_every_n_steps=5,
            log_every_n_epochs=1,
            log_metrics=True
        ),
        
        # Checkpoint saving
        CheckpointCallback(
            save_every_n_epochs=1,
            save_every_n_steps=20,
            save_best_only=True,
            max_checkpoints=3
        ),
        
        # Convergence monitoring
        ConvergenceCallback(
            patience=2,
            min_delta=1e-4,
            monitor="val_loss",
            mode="min",
            window_size=3
        ),
        
        # Max step control
        MaxStepCallback(
            max_steps=100,
            max_epochs=3
        ),
        
        # Learning rate monitoring
        LearningRateCallback(
            log_lr=True
        )
    ]
    
    # Create callback manager
    callback_manager = CallbackManager(callbacks)
    
    logger.info(f"Created {len(callbacks)} callbacks")
    
    # Create trainer
    trainer = TrainerFactory.create_trainer(config)
    
    # Replace trainer's callback manager with our custom one
    trainer.callback_manager = callback_manager
    
    logger.info("Trainer created with custom callbacks")
    
    return trainer


def create_callback_from_config_example():
    """Example of creating callbacks from configuration."""
    
    # Configuration with callbacks
    config_dict = {
        "training_method": "sft",
        "model": {"name": "meta-llama/Llama-3.2-1B", "type": "hf"},
        "dataset": {"name": "alpaca_dataset", "data_path": "path/to/data.json"},
        "optimizer": {"name": "adamw", "lr": 3e-4},
        "scheduler": {"name": "cosine", "warmup_steps": 100},
        "loss": {"name": "cross_entropy"},
        "output_dir": "callback_config_example",
        "train_batch_size": 4,
        "num_epochs": 3,
        "max_train_steps": 100,
        "run_validation": True,
        "save_model": True,
        "callbacks": [
            {
                "name": "logging",
                "enabled": True,
                "log_every_n_steps": 10,
                "log_metrics": True
            },
            {
                "name": "checkpoint",
                "enabled": True,
                "save_every_n_epochs": 1,
                "save_best_only": True
            },
            {
                "name": "convergence",
                "enabled": True,
                "patience": 3,
                "monitor": "val_loss"
            },
            {
                "name": "max_step",
                "enabled": True,
                "max_steps": 100
            }
        ]
    }
    
    # Create config manager
    config = ConfigManager()
    config.from_dict(config_dict)
    
    # Create trainer (callbacks will be created automatically)
    trainer = TrainerFactory.create_trainer(config)
    
    logger.info("Trainer created with callbacks from configuration")
    
    return trainer


def custom_callback_example():
    """Example of creating a custom callback."""
    
    from QEfficient.finetune.core import BaseCallback, CallbackState
    
    class CustomMetricCallback(BaseCallback):
        """Custom callback to track specific metrics."""
        
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.metric_name = kwargs.get('metric_name', 'custom_metric')
            self.threshold = kwargs.get('threshold', 0.5)
            self.metric_history = []
        
        def on_train_start(self, trainer, state):
            self.logger.info(f"Starting custom metric tracking: {self.metric_name}")
        
        def on_train_end(self, trainer, state):
            self.logger.info(f"Final {self.metric_name}: {self.metric_history[-1] if self.metric_history else 'N/A'}")
        
        def on_epoch_start(self, trainer, state):
            pass
        
        def on_epoch_end(self, trainer, state):
            # Calculate custom metric (example: perplexity)
            if 'perplexity' in state.train_metrics:
                metric_value = state.train_metrics['perplexity']
                self.metric_history.append(metric_value)
                
                if metric_value < self.threshold:
                    self.logger.info(f"Custom metric {self.metric_name} below threshold: {metric_value:.4f}")
        
        def on_step_start(self, trainer, state):
            pass
        
        def on_step_end(self, trainer, state):
            pass
        
        def on_validation_start(self, trainer, state):
            pass
        
        def on_validation_end(self, trainer, state):
            pass
    
    # Create configuration with custom callback
    config = ConfigManager()
    config.model = {"name": "meta-llama/Llama-3.2-1B", "type": "hf"}
    config.dataset = {"name": "alpaca_dataset", "data_path": "path/to/data.json"}
    config.optimizer = {"name": "adamw", "lr": 3e-4}
    config.scheduler = {"name": "cosine", "warmup_steps": 100}
    config.loss = {"name": "cross_entropy"}
    config.training_method = "sft"
    config.output_dir = "custom_callback_example"
    config.train_batch_size = 4
    config.num_epochs = 3
    config.max_train_steps = 100
    config.run_validation = True
    config.save_model = True
    
    # Create custom callback
    custom_callback = CustomMetricCallback(
        metric_name="perplexity_threshold",
        threshold=2.0
    )
    
    # Create callback manager with custom callback
    callbacks = [
        LoggingCallback(log_every_n_steps=10),
        CheckpointCallback(save_every_n_epochs=1),
        custom_callback
    ]
    
    callback_manager = CallbackManager(callbacks)
    
    # Create trainer
    trainer = TrainerFactory.create_trainer(config)
    trainer.callback_manager = callback_manager
    
    logger.info("Trainer created with custom callback")
    
    return trainer


def main():
    """Main function demonstrating different callback usage patterns."""
    
    logger.info("=== Callback System Examples ===")
    
    # Example 1: Programmatic callback creation
    logger.info("\n1. Creating callbacks programmatically...")
    trainer1 = create_custom_callback_example()
    
    # Example 2: Configuration-based callback creation
    logger.info("\n2. Creating callbacks from configuration...")
    trainer2 = create_callback_from_config_example()
    
    # Example 3: Custom callback creation
    logger.info("\n3. Creating custom callback...")
    trainer3 = custom_callback_example()
    
    logger.info("\n=== Examples completed ===")
    logger.info("Note: These are setup examples. Actual training would require proper data and model setup.")
    
    return trainer1, trainer2, trainer3


if __name__ == "__main__":
    main() 