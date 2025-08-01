# Callback System Documentation

The callback system provides a modular and extensible way to add custom behavior during training. It's inspired by PyTorch Lightning's callback system but tailored for the QEfficient training framework.

## Overview

Callbacks are objects that can be called at specific points during training to perform custom actions. They provide a clean way to separate concerns and make the training loop more modular.

## Architecture

### Core Components

1. **BaseCallback**: Abstract base class that defines the callback interface
2. **CallbackState**: Dataclass that holds training state information
3. **CallbackManager**: Manages multiple callbacks and calls them at appropriate times
4. **CallbackFactory**: Factory for creating callbacks from configuration

### Callback Lifecycle

Callbacks are called at the following points during training:

- `on_train_start`: Called at the beginning of training
- `on_train_end`: Called at the end of training
- `on_epoch_start`: Called at the beginning of each epoch
- `on_epoch_end`: Called at the end of each epoch
- `on_step_start`: Called at the beginning of each training step
- `on_step_end`: Called at the end of each training step
- `on_validation_start`: Called at the beginning of validation
- `on_validation_end`: Called at the end of validation

## Built-in Callbacks

### 1. CheckpointCallback

Saves model checkpoints at specified intervals.

**Configuration:**
```yaml
callbacks:
  - name: "checkpoint"
    enabled: true
    save_every_n_epochs: 1
    save_every_n_steps: 100
    save_best_only: true
    save_last: true
    max_checkpoints: 5
    checkpoint_dir: "checkpoints"
```

**Parameters:**
- `save_every_n_epochs`: Save checkpoint every N epochs (0 to disable)
- `save_every_n_steps`: Save checkpoint every N steps (0 to disable)
- `save_best_only`: Only save when validation loss improves
- `save_last`: Save final checkpoint at end of training
- `max_checkpoints`: Maximum number of checkpoints to keep
- `checkpoint_dir`: Directory to save checkpoints

### 2. ConvergenceCallback

Monitors training convergence and can trigger early stopping.

**Configuration:**
```yaml
callbacks:
  - name: "convergence"
    enabled: true
    patience: 5
    min_delta: 1e-4
    monitor: "val_loss"
    mode: "min"
    window_size: 10
    convergence_threshold: 1e-6
```

**Parameters:**
- `patience`: Number of epochs to wait before early stopping
- `min_delta`: Minimum change to consider as improvement
- `monitor`: Metric to monitor ("val_loss", "train_loss", or custom metric)
- `mode`: "min" or "max" depending on whether lower or higher is better
- `window_size`: Number of recent values to consider for convergence
- `convergence_threshold`: Threshold for considering training converged

### 3. MaxStepCallback

Stops training after a maximum number of steps or epochs.

**Configuration:**
```yaml
callbacks:
  - name: "max_step"
    enabled: true
    max_steps: 1000
    max_epochs: 10
```

**Parameters:**
- `max_steps`: Maximum number of training steps (0 to disable)
- `max_epochs`: Maximum number of epochs (0 to disable)

### 4. LoggingCallback

Provides enhanced logging during training.

**Configuration:**
```yaml
callbacks:
  - name: "logging"
    enabled: true
    log_every_n_steps: 10
    log_every_n_epochs: 1
    log_metrics: true
    log_gradients: false
```

**Parameters:**
- `log_every_n_steps`: Log every N steps
- `log_every_n_epochs`: Log every N epochs
- `log_metrics`: Whether to log training metrics
- `log_gradients`: Whether to log gradient information

### 5. LearningRateCallback

Monitors and logs learning rate changes.

**Configuration:**
```yaml
callbacks:
  - name: "learning_rate"
    enabled: true
    log_lr: true
    lr_scheduler_patience: 3
    lr_scheduler_factor: 0.5
    min_lr: 1e-7
```

**Parameters:**
- `log_lr`: Whether to log learning rate changes
- `lr_scheduler_patience`: Patience for learning rate scheduling
- `lr_scheduler_factor`: Factor for learning rate reduction
- `min_lr`: Minimum learning rate

## Usage

### 1. Configuration-Based Usage

Add callbacks to your YAML configuration:

```yaml
# training_config.yaml
training_method: "sft"
model:
  name: "meta-llama/Llama-3.2-1B"
  type: "hf"

# ... other configuration ...

callbacks:
  - name: "logging"
    enabled: true
    log_every_n_steps: 10
  
  - name: "checkpoint"
    enabled: true
    save_every_n_epochs: 1
    save_best_only: true
  
  - name: "convergence"
    enabled: true
    patience: 3
    monitor: "val_loss"
```

### 2. Programmatic Usage

Create callbacks programmatically:

```python
from QEfficient.finetune.core import (
    ConfigManager, TrainerFactory,
    CheckpointCallback, ConvergenceCallback, LoggingCallback,
    CallbackManager
)

# Create configuration
config = ConfigManager()
config.model = {"name": "meta-llama/Llama-3.2-1B", "type": "hf"}
# ... set other config values ...

# Create callbacks
callbacks = [
    LoggingCallback(log_every_n_steps=10),
    CheckpointCallback(save_every_n_epochs=1, save_best_only=True),
    ConvergenceCallback(patience=3, monitor="val_loss")
]

# Create callback manager
callback_manager = CallbackManager(callbacks)

# Create trainer
trainer = TrainerFactory.create_trainer(config)
trainer.callback_manager = callback_manager

# Start training
trainer.train()
```

### 3. Custom Callbacks

Create your own custom callbacks by inheriting from `BaseCallback`:

```python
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
    
    def on_epoch_end(self, trainer, state):
        # Calculate custom metric
        if 'perplexity' in state.train_metrics:
            metric_value = state.train_metrics['perplexity']
            self.metric_history.append(metric_value)
            
            if metric_value < self.threshold:
                self.logger.info(f"Custom metric below threshold: {metric_value:.4f}")
    
    # Implement other required methods...
    def on_train_end(self, trainer, state): pass
    def on_epoch_start(self, trainer, state): pass
    def on_step_start(self, trainer, state): pass
    def on_step_end(self, trainer, state): pass
    def on_validation_start(self, trainer, state): pass
    def on_validation_end(self, trainer, state): pass

# Use custom callback
custom_callback = CustomMetricCallback(
    metric_name="perplexity_threshold",
    threshold=2.0
)

callbacks = [LoggingCallback(), custom_callback]
callback_manager = CallbackManager(callbacks)
```

## Callback State

The `CallbackState` object contains information about the current training state:

```python
@dataclass
class CallbackState:
    epoch: int = 0
    step: int = 0
    global_step: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    train_metrics: Dict[str, float] = field(default_factory=dict)
    val_metrics: Dict[str, float] = field(default_factory=dict)
    best_val_loss: float = float('inf')
    should_stop: bool = False
    should_save: bool = False
    should_log: bool = True
```

Callbacks can modify the state to control training behavior:
- Set `should_stop = True` to stop training
- Set `should_save = True` to trigger checkpoint saving
- Set `should_log = False` to disable logging

## Best Practices

1. **Keep callbacks focused**: Each callback should have a single responsibility
2. **Use configuration**: Prefer configuration-based callback creation for reproducibility
3. **Handle errors gracefully**: Callbacks should not crash training
4. **Log appropriately**: Use the callback's logger for consistent logging
5. **Check enabled state**: Always check if the callback is enabled before performing actions
6. **Update state properly**: Use the callback manager's `update_state` method to update training state

## Examples

See the following files for complete examples:

- `examples/callback_example.py`: Programmatic callback usage
- `configs/sft_with_callbacks.yaml`: Configuration-based callback usage
- `configs/sft_example.yaml`: Basic configuration without explicit callbacks

## Migration from Legacy Code

The callback system is designed to be backward compatible. If you don't specify callbacks in your configuration, the system will create default callbacks based on your existing configuration parameters:

- `save_model` → CheckpointCallback
- `convergence_counter` → ConvergenceCallback  
- `max_train_steps` → MaxStepCallback
- Always includes LoggingCallback and LearningRateCallback

This ensures that existing configurations continue to work while providing the flexibility to customize callback behavior. 