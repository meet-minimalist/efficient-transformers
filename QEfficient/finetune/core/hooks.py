"""
PyTorch Hooks infrastructure for the modular training system.
Provides BaseHook abstract class and concrete hook implementations for advanced use cases.
"""

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union, Callable, Tuple
from dataclasses import dataclass, field
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from .config_manager import ConfigManager
from ..utils.logging_utils import logger
from ..utils.helper import is_rank_zero


@dataclass
class HookState:
    """State object for hooks to track and share information."""
    model: Optional[nn.Module] = None
    optimizer: Optional[torch.optim.Optimizer] = None
    device: Optional[torch.device] = None
    step: int = 0
    epoch: int = 0
    global_step: int = 0
    hook_data: Dict[str, Any] = field(default_factory=dict)
    memory_stats: Dict[str, float] = field(default_factory=dict)
    gradient_stats: Dict[str, float] = field(default_factory=dict)


class BaseHook(ABC):
    """
    Abstract base class for all PyTorch hooks in the training system.
    Provides common interface and functionality for different hook types.
    """

    def __init__(self, **kwargs):
        """
        Initialize the hook.
        
        Args:
            **kwargs: Hook-specific parameters
        """
        super().__init__()
        self.config = kwargs
        self.enabled = kwargs.get('enabled', True)
        self.logger = logging.getLogger(f"{self.__class__.__name__}")
        self.handles: List[RemovableHandle] = []
        self.hook_state: Optional[HookState] = None

    @abstractmethod
    def register(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """
        Register the hook with the model.
        
        Args:
            model: The model to attach hooks to
            optimizer: Optional optimizer for hooks that need it
        """
        pass

    @abstractmethod
    def unregister(self) -> None:
        """Remove all registered hooks."""
        pass

    def set_hook_state(self, hook_state: HookState) -> None:
        """Set the hook state for sharing information between hooks."""
        self.hook_state = hook_state

    def update_state(self, **kwargs) -> None:
        """Update the hook state."""
        if self.hook_state:
            for key, value in kwargs.items():
                if hasattr(self.hook_state, key):
                    setattr(self.hook_state, key, value)

    def should_apply(self) -> bool:
        """Check if the hook should be applied based on conditions."""
        return self.enabled


class GradClipHook(BaseHook):
    """
    Hook for gradient clipping during training.
    Supports different clipping strategies and monitoring.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_norm = kwargs.get('max_norm', 1.0)
        self.norm_type = kwargs.get('norm_type', 2.0)
        self.clip_gradients = kwargs.get('clip_gradients', True)
        self.log_clipping = kwargs.get('log_clipping', True)
        self.clip_every_n_steps = kwargs.get('clip_every_n_steps', 1)
        self.clipping_stats = {'total_clips': 0, 'max_grad_norm': 0.0}

    def register(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """Register gradient clipping hook."""
        if not self.should_apply():
            return

        def grad_clip_hook(grad):
            if grad is None:
                return grad
            
            if self.hook_state and self.hook_state.global_step % self.clip_every_n_steps == 0:
                grad_norm = torch.norm(grad, p=self.norm_type)
                
                if self.clip_gradients and grad_norm > self.max_norm:
                    grad = grad * (self.max_norm / grad_norm)
                    self.clipping_stats['total_clips'] += 1
                    
                    if self.log_clipping and is_rank_zero():
                        self.logger.info(f"Gradient clipped at step {self.hook_state.global_step}: "
                                        f"norm {grad_norm:.4f} -> {self.max_norm:.4f}")
                
                self.clipping_stats['max_grad_norm'] = max(self.clipping_stats['max_grad_norm'], grad_norm.item())
                
                if self.hook_state:
                    self.hook_state.gradient_stats['current_grad_norm'] = grad_norm.item()
                    self.hook_state.gradient_stats['max_grad_norm'] = self.clipping_stats['max_grad_norm']
            
            return grad

        # Register hook for all parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                handle = param.register_hook(grad_clip_hook)
                self.handles.append(handle)

        self.logger.info(f"Gradient clipping hook registered (max_norm={self.max_norm}, norm_type={self.norm_type})")

    def unregister(self) -> None:
        """Remove gradient clipping hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.logger.info("Gradient clipping hooks removed")


class InputTracingHook(BaseHook):
    """
    Hook for tracing model inputs during forward pass.
    Useful for debugging and monitoring input distributions.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.trace_every_n_steps = kwargs.get('trace_every_n_steps', 100)
        self.save_traces = kwargs.get('save_traces', False)
        self.trace_dir = kwargs.get('trace_dir', None)
        self.max_traces = kwargs.get('max_traces', 10)
        self.trace_stats = {'total_traces': 0, 'input_shapes': [], 'input_ranges': []}

    def register(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """Register input tracing hook."""
        if not self.should_apply():
            return

        def forward_hook(module, input, output):
            if self.hook_state and self.hook_state.global_step % self.trace_every_n_steps == 0:
                if self.trace_stats['total_traces'] < self.max_traces:
                    self._trace_inputs(module, input, output)

        # Register hook for the entire model
        handle = model.register_forward_hook(forward_hook)
        self.handles.append(handle)

        self.logger.info(f"Input tracing hook registered (trace_every_n_steps={self.trace_every_n_steps})")

    def _trace_inputs(self, module: nn.Module, input: Tuple[torch.Tensor], output: torch.Tensor) -> None:
        """Trace input statistics."""
        self.trace_stats['total_traces'] += 1
        
        # Trace input shapes
        input_shapes = [inp.shape if isinstance(inp, torch.Tensor) else str(type(inp)) for inp in input]
        self.trace_stats['input_shapes'].append(input_shapes)
        
        # Trace input ranges (for tensors)
        input_ranges = []
        for inp in input:
            if isinstance(inp, torch.Tensor):
                input_ranges.append({
                    'min': inp.min().item(),
                    'max': inp.max().item(),
                    'mean': inp.mean().item(),
                    'std': inp.std().item()
                })
            else:
                input_ranges.append(None)
        self.trace_stats['input_ranges'].append(input_ranges)
        
        if is_rank_zero():
            self.logger.info(f"Input trace {self.trace_stats['total_traces']} at step {self.hook_state.global_step}: "
                           f"shapes={input_shapes}")

    def unregister(self) -> None:
        """Remove input tracing hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.logger.info("Input tracing hooks removed")


class MemoryManagementHook(BaseHook):
    """
    Hook for memory management and optimization.
    Includes gradient accumulation and memory cleanup.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.accumulate_gradients = kwargs.get('accumulate_gradients', False)
        self.accumulation_steps = kwargs.get('accumulation_steps', 1)
        self.clear_cache_every_n_steps = kwargs.get('clear_cache_every_n_steps', 0)
        self.memory_monitoring = kwargs.get('memory_monitoring', True)
        self.optimizer_step_in_backward = kwargs.get('optimizer_step_in_backward', False)
        self.memory_stats = {'peak_memory': 0.0, 'current_memory': 0.0}

    def register(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """Register memory management hooks."""
        if not self.should_apply():
            return

        if self.optimizer_step_in_backward and optimizer is not None:
            self._register_optimizer_step_hook(model, optimizer)

        if self.memory_monitoring:
            self._register_memory_monitoring_hook(model)

        self.logger.info(f"Memory management hook registered (accumulate_gradients={self.accumulate_gradients}, "
                        f"optimizer_step_in_backward={self.optimizer_step_in_backward})")

    def _register_optimizer_step_hook(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        """Register hook to perform optimizer step in backward pass."""
        def backward_hook(module, grad_input, grad_output):
            if self.hook_state and self.hook_state.global_step % self.accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                
                # Clear cache if needed
                if (self.clear_cache_every_n_steps > 0 and 
                    self.hook_state.global_step % self.clear_cache_every_n_steps == 0):
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # Register hook for the entire model
        handle = model.register_backward_hook(backward_hook)
        self.handles.append(handle)

    def _register_memory_monitoring_hook(self, model: nn.Module) -> None:
        """Register hook for memory monitoring."""
        def memory_hook(module, input, output):
            if torch.cuda.is_available():
                current_memory = torch.cuda.memory_allocated() / 1024**3  # GB
                peak_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
                
                self.memory_stats['current_memory'] = current_memory
                self.memory_stats['peak_memory'] = max(self.memory_stats['peak_memory'], peak_memory)
                
                if self.hook_state:
                    self.hook_state.memory_stats.update(self.memory_stats)

        # Register hook for the entire model
        handle = model.register_forward_hook(memory_hook)
        self.handles.append(handle)

    def unregister(self) -> None:
        """Remove memory management hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.logger.info("Memory management hooks removed")


class LayerMonitoringHook(BaseHook):
    """
    Hook for monitoring specific layers during training.
    Tracks activations, gradients, and layer statistics.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.monitor_layers = kwargs.get('monitor_layers', [])
        self.monitor_every_n_steps = kwargs.get('monitor_every_n_steps', 100)
        self.track_activations = kwargs.get('track_activations', True)
        self.track_gradients = kwargs.get('track_gradients', True)
        self.layer_stats = {}

    def register(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """Register layer monitoring hooks."""
        if not self.should_apply():
            return

        # If no specific layers specified, monitor all named modules
        if not self.monitor_layers:
            self.monitor_layers = list(model.named_modules())

        for name, module in model.named_modules():
            if name in self.monitor_layers or not self.monitor_layers:
                self._register_layer_hooks(name, module)

        self.logger.info(f"Layer monitoring hook registered for {len(self.monitor_layers)} layers")

    def _register_layer_hooks(self, name: str, module: nn.Module) -> None:
        """Register hooks for a specific layer."""
        self.layer_stats[name] = {
            'activations': [],
            'gradients': [],
            'weight_norms': [],
            'bias_norms': []
        }

        if self.track_activations:
            def activation_hook(module, input, output):
                if self.hook_state and self.hook_state.global_step % self.monitor_every_n_steps == 0:
                    if isinstance(output, torch.Tensor):
                        self.layer_stats[name]['activations'].append({
                            'step': self.hook_state.global_step,
                            'mean': output.mean().item(),
                            'std': output.std().item(),
                            'shape': list(output.shape)
                        })

            handle = module.register_forward_hook(activation_hook)
            self.handles.append(handle)

        if self.track_gradients:
            def gradient_hook(module, grad_input, grad_output):
                if self.hook_state and self.hook_state.global_step % self.monitor_every_n_steps == 0:
                    if grad_output and isinstance(grad_output[0], torch.Tensor):
                        grad = grad_output[0]
                        self.layer_stats[name]['gradients'].append({
                            'step': self.hook_state.global_step,
                            'mean': grad.mean().item(),
                            'std': grad.std().item(),
                            'norm': grad.norm().item()
                        })

            handle = module.register_backward_hook(gradient_hook)
            self.handles.append(handle)

    def unregister(self) -> None:
        """Remove layer monitoring hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.logger.info("Layer monitoring hooks removed")


class CustomHook(BaseHook):
    """
    Hook for custom user-defined functionality.
    Allows users to define their own hook behavior.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.forward_callback = kwargs.get('forward_callback', None)
        self.backward_callback = kwargs.get('backward_callback', None)
        self.gradient_callback = kwargs.get('gradient_callback', None)
        self.hook_type = kwargs.get('hook_type', 'forward')  # 'forward', 'backward', 'gradient'

    def register(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """Register custom hooks based on callback functions."""
        if not self.should_apply():
            return

        if self.hook_type == 'forward' and self.forward_callback:
            def forward_hook(module, input, output):
                self.forward_callback(module, input, output, self.hook_state)
            
            handle = model.register_forward_hook(forward_hook)
            self.handles.append(handle)

        elif self.hook_type == 'backward' and self.backward_callback:
            def backward_hook(module, grad_input, grad_output):
                self.backward_callback(module, grad_input, grad_output, self.hook_state)
            
            handle = model.register_backward_hook(backward_hook)
            self.handles.append(handle)

        elif self.hook_type == 'gradient' and self.gradient_callback:
            def gradient_hook(grad):
                return self.gradient_callback(grad, self.hook_state)
            
            # Register for all parameters
            for name, param in model.named_parameters():
                if param.requires_grad:
                    handle = param.register_hook(gradient_hook)
                    self.handles.append(handle)

        self.logger.info(f"Custom hook registered (type={self.hook_type})")

    def unregister(self) -> None:
        """Remove custom hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.logger.info("Custom hooks removed")


class HookManager:
    """
    Manager for handling multiple hooks during training.
    Provides centralized hook registration and management.
    """

    def __init__(self, hooks: List[BaseHook]):
        """
        Initialize hook manager.
        
        Args:
            hooks: List of hook instances
        """
        self.hooks = [hook for hook in hooks if hook.enabled]
        self.hook_state = HookState()
        
        # Set hook state for all hooks
        for hook in self.hooks:
            hook.set_hook_state(self.hook_state)

    def register_all(self, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """
        Register all enabled hooks with the model.
        
        Args:
            model: The model to attach hooks to
            optimizer: Optional optimizer for hooks that need it
        """
        for hook in self.hooks:
            hook.register(model, optimizer)
        
        logger.info(f"Registered {len(self.hooks)} hooks")

    def unregister_all(self) -> None:
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.unregister()
        
        logger.info("All hooks unregistered")

    def update_state(self, **kwargs) -> None:
        """Update the hook state."""
        for key, value in kwargs.items():
            if hasattr(self.hook_state, key):
                setattr(self.hook_state, key, value)

    def get_hook_data(self, hook_name: str) -> Optional[Dict[str, Any]]:
        """Get data from a specific hook."""
        for hook in self.hooks:
            if hook.__class__.__name__ == hook_name:
                return hook.config
        return None

    def get_memory_stats(self) -> Dict[str, float]:
        """Get current memory statistics."""
        return self.hook_state.memory_stats

    def get_gradient_stats(self) -> Dict[str, float]:
        """Get current gradient statistics."""
        return self.hook_state.gradient_stats


@contextmanager
def hook_context(hook_manager: HookManager, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None):
    """
    Context manager for automatic hook registration and cleanup.
    
    Args:
        hook_manager: The hook manager instance
        model: The model to attach hooks to
        optimizer: Optional optimizer for hooks that need it
    
    Yields:
        The hook manager
    """
    try:
        hook_manager.register_all(model, optimizer)
        yield hook_manager
    finally:
        hook_manager.unregister_all() 