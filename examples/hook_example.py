"""
Example script demonstrating the PyTorch hooks system usage.
This script shows how to create and use hooks programmatically.
"""

import logging
import torch
import torch.nn as nn
from pathlib import Path

from QEfficient.finetune.core import (
    ConfigManager, TrainerFactory, 
    GradClipHook, InputTracingHook, MemoryManagementHook,
    LayerMonitoringHook, CustomHook, HookManager, HookState
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_custom_hook_example():
    """Example of creating and using hooks programmatically."""
    
    # Create a basic configuration
    config = ConfigManager()
    config.model = {"name": "meta-llama/Llama-3.2-1B", "type": "hf"}
    config.dataset = {"name": "alpaca_dataset", "data_path": "path/to/data.json"}
    config.optimizer = {"name": "adamw", "lr": 3e-4}
    config.scheduler = {"name": "cosine", "warmup_steps": 100}
    config.loss = {"name": "cross_entropy"}
    config.training_method = "sft"
    config.output_dir = "hook_example_results"
    config.train_batch_size = 4
    config.num_epochs = 3
    config.max_train_steps = 100
    config.run_validation = True
    config.save_model = True
    config.max_grad_norm = 1.0
    config.gradient_accumulation_steps = 2
    
    # Create custom hooks
    hooks = [
        # Gradient clipping hook
        GradClipHook(
            max_norm=1.0,
            norm_type=2.0,
            clip_gradients=True,
            log_clipping=True,
            clip_every_n_steps=1
        ),
        
        # Input tracing hook
        InputTracingHook(
            trace_every_n_steps=25,
            save_traces=False,
            max_traces=3
        ),
        
        # Memory management hook
        MemoryManagementHook(
            accumulate_gradients=True,
            accumulation_steps=2,
            clear_cache_every_n_steps=5,
            memory_monitoring=True,
            optimizer_step_in_backward=False
        ),
        
        # Layer monitoring hook
        LayerMonitoringHook(
            monitor_layers=["model.layers.0", "model.layers.1"],
            monitor_every_n_steps=10,
            track_activations=True,
            track_gradients=True
        )
    ]
    
    # Create hook manager
    hook_manager = HookManager(hooks)
    
    logger.info(f"Created {len(hooks)} hooks")
    
    # Create trainer
    trainer = TrainerFactory.create_trainer(config)
    
    # Replace trainer's hook manager with our custom one
    trainer.hook_manager = hook_manager
    
    logger.info("Trainer created with custom hooks")
    
    return trainer


def create_hook_from_config_example():
    """Example of creating hooks from configuration."""
    
    # Configuration with hooks
    config_dict = {
        "training_method": "sft",
        "model": {"name": "meta-llama/Llama-3.2-1B", "type": "hf"},
        "dataset": {"name": "alpaca_dataset", "data_path": "path/to/data.json"},
        "optimizer": {"name": "adamw", "lr": 3e-4},
        "scheduler": {"name": "cosine", "warmup_steps": 100},
        "loss": {"name": "cross_entropy"},
        "output_dir": "hook_config_example",
        "train_batch_size": 4,
        "num_epochs": 3,
        "max_train_steps": 100,
        "run_validation": True,
        "save_model": True,
        "max_grad_norm": 1.0,
        "gradient_accumulation_steps": 2,
        "hooks": [
            {
                "name": "grad_clip",
                "enabled": True,
                "max_norm": 1.0,
                "norm_type": 2.0,
                "clip_gradients": True,
                "log_clipping": True
            },
            {
                "name": "input_tracing",
                "enabled": True,
                "trace_every_n_steps": 50,
                "max_traces": 3
            },
            {
                "name": "memory_management",
                "enabled": True,
                "accumulate_gradients": True,
                "accumulation_steps": 2,
                "memory_monitoring": True
            },
            {
                "name": "layer_monitoring",
                "enabled": True,
                "monitor_layers": ["model.layers.0"],
                "monitor_every_n_steps": 25,
                "track_activations": True,
                "track_gradients": True
            }
        ]
    }
    
    # Create config manager
    config = ConfigManager()
    config.from_dict(config_dict)
    
    # Create trainer (hooks will be created automatically)
    trainer = TrainerFactory.create_trainer(config)
    
    logger.info("Trainer created with hooks from configuration")
    
    return trainer


def custom_hook_example():
    """Example of creating a custom hook."""
    
    def custom_forward_callback(module, input, output, hook_state):
        """Custom forward callback to track activation statistics."""
        if hook_state and hook_state.global_step % 10 == 0:
            if isinstance(output, torch.Tensor):
                logger.info(f"Custom hook - Step {hook_state.global_step}: "
                           f"Output mean={output.mean().item():.4f}, "
                           f"std={output.std().item():.4f}")
    
    def custom_gradient_callback(grad, hook_state):
        """Custom gradient callback to apply gradient scaling."""
        if grad is not None and hook_state:
            # Apply custom gradient scaling
            scale_factor = 1.0 + 0.1 * torch.sin(torch.tensor(hook_state.global_step * 0.1))
            return grad * scale_factor
        return grad
    
    # Create configuration with custom hook
    config = ConfigManager()
    config.model = {"name": "meta-llama/Llama-3.2-1B", "type": "hf"}
    config.dataset = {"name": "alpaca_dataset", "data_path": "path/to/data.json"}
    config.optimizer = {"name": "adamw", "lr": 3e-4}
    config.scheduler = {"name": "cosine", "warmup_steps": 100}
    config.loss = {"name": "cross_entropy"}
    config.training_method = "sft"
    config.output_dir = "custom_hook_example"
    config.train_batch_size = 4
    config.num_epochs = 3
    config.max_train_steps = 100
    config.run_validation = True
    config.save_model = True
    
    # Create custom hook
    custom_forward_hook = CustomHook(
        forward_callback=custom_forward_callback,
        hook_type="forward"
    )
    
    custom_gradient_hook = CustomHook(
        gradient_callback=custom_gradient_callback,
        hook_type="gradient"
    )
    
    # Create hook manager with custom hooks
    hooks = [
        GradClipHook(max_norm=1.0, log_clipping=True),
        custom_forward_hook,
        custom_gradient_hook
    ]
    
    hook_manager = HookManager(hooks)
    
    # Create trainer
    trainer = TrainerFactory.create_trainer(config)
    trainer.hook_manager = hook_manager
    
    logger.info("Trainer created with custom hooks")
    
    return trainer


def hook_context_manager_example():
    """Example of using the hook context manager."""
    
    from QEfficient.finetune.core import hook_context
    
    # Create a simple model for demonstration
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 1)
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Create hooks
    hooks = [
        GradClipHook(max_norm=1.0),
        InputTracingHook(trace_every_n_steps=1, max_traces=2)
    ]
    
    hook_manager = HookManager(hooks)
    
    # Use context manager for automatic registration and cleanup
    with hook_context(hook_manager, model, optimizer) as hm:
        # Simulate some training steps
        for step in range(5):
            hm.update_state(global_step=step)
            
            # Forward pass
            x = torch.randn(1, 10)
            y = model(x)
            
            # Backward pass
            loss = y.sum()
            loss.backward()
            
            optimizer.step()
            optimizer.zero_grad()
            
            logger.info(f"Step {step}: Loss = {loss.item():.4f}")
    
    logger.info("Hook context manager example completed")


def hook_state_sharing_example():
    """Example of sharing state between hooks."""
    
    # Create hook state
    hook_state = HookState()
    
    # Create hooks that share state
    grad_clip_hook = GradClipHook(max_norm=1.0)
    memory_hook = MemoryManagementHook(memory_monitoring=True)
    
    # Set shared state
    grad_clip_hook.set_hook_state(hook_state)
    memory_hook.set_hook_state(hook_state)
    
    # Create a simple model
    model = nn.Linear(10, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Register hooks
    grad_clip_hook.register(model, optimizer)
    memory_hook.register(model, optimizer)
    
    # Simulate training with state updates
    for step in range(3):
        hook_state.global_step = step
        hook_state.step = step
        
        # Forward pass
        x = torch.randn(1, 10)
        y = model(x)
        
        # Backward pass
        loss = y.sum()
        loss.backward()
        
        optimizer.step()
        optimizer.zero_grad()
        
        # Check shared state
        logger.info(f"Step {step}: "
                   f"Gradient norm = {hook_state.gradient_stats.get('current_grad_norm', 'N/A')}, "
                   f"Memory = {hook_state.memory_stats.get('current_memory', 'N/A'):.2f} GB")
    
    # Cleanup
    grad_clip_hook.unregister()
    memory_hook.unregister()
    
    logger.info("Hook state sharing example completed")


def main():
    """Main function demonstrating different hook usage patterns."""
    
    logger.info("=== PyTorch Hooks System Examples ===")
    
    # Example 1: Programmatic hook creation
    logger.info("\n1. Creating hooks programmatically...")
    trainer1 = create_custom_hook_example()
    
    # Example 2: Configuration-based hook creation
    logger.info("\n2. Creating hooks from configuration...")
    trainer2 = create_hook_from_config_example()
    
    # Example 3: Custom hook creation
    logger.info("\n3. Creating custom hooks...")
    trainer3 = custom_hook_example()
    
    # Example 4: Hook context manager
    logger.info("\n4. Using hook context manager...")
    hook_context_manager_example()
    
    # Example 5: Hook state sharing
    logger.info("\n5. Sharing state between hooks...")
    hook_state_sharing_example()
    
    logger.info("\n=== Examples completed ===")
    logger.info("Note: These are setup examples. Actual training would require proper data and model setup.")
    
    return trainer1, trainer2, trainer3


if __name__ == "__main__":
    main() 