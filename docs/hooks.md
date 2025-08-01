# PyTorch Hooks System Documentation

The PyTorch hooks system provides a scalable infrastructure for advanced use cases during model training. It allows users to intercept and modify behavior at different points in the computation graph, enabling fine-grained control over training dynamics, memory management, and monitoring.

## Overview

PyTorch hooks are mechanisms that allow you to register functions that will be called at specific points during the forward and backward passes. The hooks system in QEfficient provides a modular and extensible framework for implementing various advanced training features.

## Architecture

### Core Components

1. **BaseHook**: Abstract base class that defines the hook interface
2. **HookState**: Dataclass that holds training state information shared between hooks
3. **HookManager**: Manages multiple hooks and handles registration/cleanup
4. **HookFactory**: Factory for creating hook instances from configuration

### Hook Types

The system supports three main types of PyTorch hooks:

- **Forward Hooks**: Called after the forward pass of a module
- **Backward Hooks**: Called after the backward pass of a module  
- **Gradient Hooks**: Called on gradients during the backward pass

## Built-in Hooks

### 1. GradClipHook

Automatically clips gradients during training to prevent gradient explosion.

**Configuration:**
```yaml
hooks:
  - name: "grad_clip"
    enabled: true
    max_norm: 1.0
    norm_type: 2.0
    clip_gradients: true
    log_clipping: true
    clip_every_n_steps: 1
```

**Parameters:**
- `max_norm`: Maximum gradient norm before clipping
- `norm_type`: Type of norm to use (1.0 for L1, 2.0 for L2, etc.)
- `clip_gradients`: Whether to actually clip gradients
- `log_clipping`: Whether to log when gradients are clipped
- `clip_every_n_steps`: Clip gradients every N steps

**Usage:**
```python
from QEfficient.finetune.core import GradClipHook

hook = GradClipHook(
    max_norm=1.0,
    norm_type=2.0,
    clip_gradients=True,
    log_clipping=True
)
```

### 2. InputTracingHook

Traces model inputs during forward pass for debugging and analysis.

**Configuration:**
```yaml
hooks:
  - name: "input_tracing"
    enabled: true
    trace_every_n_steps: 100
    save_traces: false
    trace_dir: null
    max_traces: 10
```

**Parameters:**
- `trace_every_n_steps`: Trace inputs every N steps
- `save_traces`: Whether to save traces to disk
- `trace_dir`: Directory to save traces
- `max_traces`: Maximum number of traces to keep in memory

**Usage:**
```python
from QEfficient.finetune.core import InputTracingHook

hook = InputTracingHook(
    trace_every_n_steps=50,
    save_traces=False,
    max_traces=5
)
```

### 3. MemoryManagementHook

Manages memory usage and provides gradient accumulation capabilities.

**Configuration:**
```yaml
hooks:
  - name: "memory_management"
    enabled: true
    accumulate_gradients: true
    accumulation_steps: 2
    clear_cache_every_n_steps: 10
    memory_monitoring: true
    optimizer_step_in_backward: false
```

**Parameters:**
- `accumulate_gradients`: Whether to accumulate gradients
- `accumulation_steps`: Number of steps to accumulate gradients
- `clear_cache_every_n_steps`: Clear CUDA cache every N steps
- `memory_monitoring`: Whether to monitor memory usage
- `optimizer_step_in_backward`: Perform optimizer step in backward hook

**Usage:**
```python
from QEfficient.finetune.core import MemoryManagementHook

hook = MemoryManagementHook(
    accumulate_gradients=True,
    accumulation_steps=2,
    clear_cache_every_n_steps=5,
    memory_monitoring=True
)
```

### 4. LayerMonitoringHook

Monitors specific layers during training, tracking activations and gradients.

**Configuration:**
```yaml
hooks:
  - name: "layer_monitoring"
    enabled: true
    monitor_layers: ["model.layers.0", "model.layers.1"]
    monitor_every_n_steps: 100
    track_activations: true
    track_gradients: true
```

**Parameters:**
- `monitor_layers`: List of layer names to monitor
- `monitor_every_n_steps`: Monitor layers every N steps
- `track_activations`: Whether to track activation statistics
- `track_gradients`: Whether to track gradient statistics

**Usage:**
```python
from QEfficient.finetune.core import LayerMonitoringHook

hook = LayerMonitoringHook(
    monitor_layers=["model.layers.0", "model.layers.1"],
    monitor_every_n_steps=25,
    track_activations=True,
    track_gradients=True
)
```

### 5. CustomHook

Allows users to define custom hook behavior using callback functions.

**Configuration:**
```yaml
hooks:
  - name: "custom"
    enabled: true
    hook_type: "forward"  # "forward", "backward", or "gradient"
    # Custom parameters can be added here
```

**Usage:**
```python
from QEfficient.finetune.core import CustomHook

def custom_forward_callback(module, input, output, hook_state):
    """Custom forward callback."""
    if hook_state and hook_state.global_step % 10 == 0:
        print(f"Step {hook_state.global_step}: Output shape = {output.shape}")

hook = CustomHook(
    forward_callback=custom_forward_callback,
    hook_type="forward"
)
```

## Usage

### 1. Configuration-Based Usage

Add hooks to your YAML configuration:

```yaml
# training_config.yaml
training_method: "sft"
model:
  name: "meta-llama/Llama-3.2-1B"
  type: "hf"

# ... other configuration ...

hooks:
  - name: "grad_clip"
    enabled: true
    max_norm: 1.0
    log_clipping: true
  
  - name: "input_tracing"
    enabled: true
    trace_every_n_steps: 100
    max_traces: 5
  
  - name: "memory_management"
    enabled: true
    accumulate_gradients: true
    accumulation_steps: 2
    memory_monitoring: true
```

### 2. Programmatic Usage

Create hooks programmatically:

```python
from QEfficient.finetune.core import (
    ConfigManager, TrainerFactory,
    GradClipHook, InputTracingHook, MemoryManagementHook,
    HookManager
)

# Create configuration
config = ConfigManager()
config.model = {"name": "meta-llama/Llama-3.2-1B", "type": "hf"}
# ... set other config values ...

# Create hooks
hooks = [
    GradClipHook(max_norm=1.0, log_clipping=True),
    InputTracingHook(trace_every_n_steps=50, max_traces=3),
    MemoryManagementHook(accumulate_gradients=True, accumulation_steps=2)
]

# Create hook manager
hook_manager = HookManager(hooks)

# Create trainer
trainer = TrainerFactory.create_trainer(config)
trainer.hook_manager = hook_manager

# Start training
trainer.train()
```

### 3. Context Manager Usage

Use the context manager for automatic registration and cleanup:

```python
from QEfficient.finetune.core import hook_context, HookManager, GradClipHook

# Create hooks
hooks = [GradClipHook(max_norm=1.0)]
hook_manager = HookManager(hooks)

# Use context manager
with hook_context(hook_manager, model, optimizer) as hm:
    # Training loop
    for step in range(num_steps):
        hm.update_state(global_step=step)
        # ... training code ...
```

## Hook State

The `HookState` object contains information about the current training state:

```python
@dataclass
class HookState:
    model: Optional[nn.Module] = None
    optimizer: Optional[torch.optim.Optimizer] = None
    device: Optional[torch.device] = None
    step: int = 0
    epoch: int = 0
    global_step: int = 0
    hook_data: Dict[str, Any] = field(default_factory=dict)
    memory_stats: Dict[str, float] = field(default_factory=dict)
    gradient_stats: Dict[str, float] = field(default_factory=dict)
```

Hooks can access and modify this state to share information:

```python
def custom_hook_callback(module, input, output, hook_state):
    if hook_state:
        # Access training state
        current_step = hook_state.global_step
        current_loss = hook_state.hook_data.get('current_loss', 0.0)
        
        # Update state
        hook_state.hook_data['custom_metric'] = some_value
```

## Advanced Features

### 1. State Sharing Between Hooks

Hooks can share state through the `HookState` object:

```python
# Create shared state
hook_state = HookState()

# Create hooks that share state
grad_clip_hook = GradClipHook(max_norm=1.0)
memory_hook = MemoryManagementHook(memory_monitoring=True)

# Set shared state
grad_clip_hook.set_hook_state(hook_state)
memory_hook.set_hook_state(hook_state)

# Register hooks
grad_clip_hook.register(model, optimizer)
memory_hook.register(model, optimizer)

# During training, both hooks can access and modify the same state
```

### 2. Custom Hook Implementation

Create custom hooks by inheriting from `BaseHook`:

```python
from QEfficient.finetune.core import BaseHook, HookState

class CustomActivationHook(BaseHook):
    """Custom hook to track activation statistics."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.activation_stats = []
    
    def register(self, model, optimizer=None):
        def forward_hook(module, input, output):
            if self.hook_state and self.hook_state.global_step % 10 == 0:
                if isinstance(output, torch.Tensor):
                    stats = {
                        'step': self.hook_state.global_step,
                        'mean': output.mean().item(),
                        'std': output.std().item(),
                        'shape': list(output.shape)
                    }
                    self.activation_stats.append(stats)
        
        handle = model.register_forward_hook(forward_hook)
        self.handles.append(handle)
    
    def unregister(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
```

### 3. Integration with Callbacks

Hooks and callbacks can work together:

```python
# Hooks handle low-level PyTorch operations
hooks = [
    GradClipHook(max_norm=1.0),
    MemoryManagementHook(memory_monitoring=True)
]

# Callbacks handle high-level training logic
callbacks = [
    CheckpointCallback(save_every_n_epochs=1),
    ConvergenceCallback(patience=3)
]

# Both are managed by the trainer
trainer.hook_manager = HookManager(hooks)
trainer.callback_manager = CallbackManager(callbacks)
```

## Best Practices

1. **Use hooks for low-level operations**: Hooks are best for operations that need to intercept PyTorch's computation graph
2. **Use callbacks for high-level logic**: Callbacks are better for training orchestration and logging
3. **Share state efficiently**: Use the `HookState` object to share information between hooks
4. **Clean up properly**: Always unregister hooks when done, or use the context manager
5. **Monitor performance**: Be aware that hooks add overhead, so use them judiciously
6. **Test thoroughly**: Custom hooks can affect training dynamics, so test them carefully

## Performance Considerations

- **Hook overhead**: Each hook adds some computational overhead
- **Memory usage**: Hooks that store data can increase memory usage
- **Frequency**: Consider how often hooks are called (every step vs. every N steps)
- **Selective application**: Only apply hooks to modules that need them

## Examples

See the following files for complete examples:

- `examples/hook_example.py`: Programmatic hook usage
- `configs/sft_with_hooks.yaml`: Configuration-based hook usage
- `configs/sft_with_callbacks.yaml`: Combined hooks and callbacks usage

## Migration from Legacy Code

The hook system is designed to be backward compatible. If you don't specify hooks in your configuration, the system will create default hooks based on your existing configuration parameters:

- `max_grad_norm` → GradClipHook
- `gradient_accumulation_steps` → MemoryManagementHook
- `debug_mode` → InputTracingHook
- `monitor_layers` → LayerMonitoringHook

This ensures that existing configurations continue to work while providing the flexibility to customize hook behavior.

## Troubleshooting

### Common Issues

1. **Hooks not being called**: Ensure hooks are registered after the model is created
2. **Memory leaks**: Always unregister hooks or use the context manager
3. **Performance degradation**: Reduce hook frequency or optimize hook logic
4. **State synchronization**: Use the `HookState` object for consistent state management

### Debugging Tips

1. **Enable logging**: Set `log_clipping=True` or similar parameters
2. **Use simple hooks first**: Start with basic hooks before creating complex ones
3. **Monitor hook state**: Check the `HookState` object during training
4. **Test in isolation**: Test custom hooks on simple models first 