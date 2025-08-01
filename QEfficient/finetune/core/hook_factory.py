"""
Hook factory for creating hook instances from configuration.
"""

import logging
from typing import Dict, List, Any, Type

from .hooks import (
    BaseHook, GradClipHook, InputTracingHook, MemoryManagementHook,
    LayerMonitoringHook, CustomHook, HookManager
)
from .component_registry import registry

logger = logging.getLogger(__name__)


class HookFactory:
    """
    Factory for creating hook instances from configuration.
    """

    _HOOK_REGISTRY = {
        'grad_clip': GradClipHook,
        'input_tracing': InputTracingHook,
        'memory_management': MemoryManagementHook,
        'layer_monitoring': LayerMonitoringHook,
        'custom': CustomHook,
    }

    @classmethod
    def register_hook(cls, name: str, hook_class: Type[BaseHook]) -> None:
        """
        Register a new hook class.
        
        Args:
            name: Name of the hook
            hook_class: Hook class to register
        """
        cls._HOOK_REGISTRY[name] = hook_class
        logger.info(f"Registered hook: {name}")

    @classmethod
    def create_hook(cls, name: str, **kwargs) -> BaseHook:
        """
        Create a hook instance.
        
        Args:
            name: Name of the hook
            **kwargs: Hook-specific parameters
            
        Returns:
            Hook instance
        """
        if name not in cls._HOOK_REGISTRY:
            raise ValueError(f"Unknown hook: {name}. Available: {list(cls._HOOK_REGISTRY.keys())}")
        
        hook_class = cls._HOOK_REGISTRY[name]
        return hook_class(**kwargs)

    @classmethod
    def create_hooks_from_config(cls, hooks_config: List[Dict[str, Any]]) -> List[BaseHook]:
        """
        Create multiple hooks from configuration list.
        
        Args:
            hooks_config: List of hook configurations
            
        Returns:
            List of hook instances
        """
        hooks = []
        
        for hook_config in hooks_config:
            if isinstance(hook_config, dict):
                name = hook_config.pop('name', 'grad_clip')
                enabled = hook_config.pop('enabled', True)
                
                if enabled:
                    hook = cls.create_hook(name, **hook_config)
                    hooks.append(hook)
                    logger.info(f"Created hook: {name}")
            elif isinstance(hook_config, str):
                # Simple string configuration
                hook = cls.create_hook(hook_config)
                hooks.append(hook)
                logger.info(f"Created hook: {hook_config}")
        
        return hooks

    @classmethod
    def create_default_hooks(cls, config: Any) -> List[BaseHook]:
        """
        Create default hooks based on configuration.
        
        Args:
            config: Training configuration
            
        Returns:
            List of default hook instances
        """
        hooks = []
        
        # Add gradient clipping hook if specified
        if hasattr(config, 'max_grad_norm') and config.max_grad_norm > 0:
            grad_clip_hook = cls.create_hook(
                'grad_clip',
                max_norm=config.max_grad_norm,
                norm_type=getattr(config, 'grad_norm_type', 2.0),
                clip_gradients=True,
                log_clipping=True
            )
            hooks.append(grad_clip_hook)
        
        # Add memory management hook if using gradient accumulation
        if hasattr(config, 'gradient_accumulation_steps') and config.gradient_accumulation_steps > 1:
            memory_hook = cls.create_hook(
                'memory_management',
                accumulate_gradients=True,
                accumulation_steps=config.gradient_accumulation_steps,
                clear_cache_every_n_steps=getattr(config, 'clear_cache_every_n_steps', 0),
                memory_monitoring=True
            )
            hooks.append(memory_hook)
        
        # Add input tracing hook if debugging is enabled
        if getattr(config, 'debug_mode', False):
            input_tracing_hook = cls.create_hook(
                'input_tracing',
                trace_every_n_steps=getattr(config, 'trace_every_n_steps', 100),
                save_traces=getattr(config, 'save_traces', False),
                max_traces=getattr(config, 'max_traces', 10)
            )
            hooks.append(input_tracing_hook)
        
        # Add layer monitoring hook if specified
        if hasattr(config, 'monitor_layers') and config.monitor_layers:
            layer_monitoring_hook = cls.create_hook(
                'layer_monitoring',
                monitor_layers=config.monitor_layers,
                monitor_every_n_steps=getattr(config, 'monitor_every_n_steps', 100),
                track_activations=getattr(config, 'track_activations', True),
                track_gradients=getattr(config, 'track_gradients', True)
            )
            hooks.append(layer_monitoring_hook)
        
        return hooks

    @classmethod
    def create_hook_manager(cls, hooks: List[BaseHook]) -> HookManager:
        """
        Create a hook manager from a list of hooks.
        
        Args:
            hooks: List of hook instances
            
        Returns:
            HookManager instance
        """
        return HookManager(hooks)

    @classmethod
    def create_hook_manager_from_config(cls, hooks_config: List[Dict[str, Any]]) -> HookManager:
        """
        Create a hook manager from configuration.
        
        Args:
            hooks_config: List of hook configurations
            
        Returns:
            HookManager instance
        """
        hooks = cls.create_hooks_from_config(hooks_config)
        return cls.create_hook_manager(hooks)

    @classmethod
    def create_default_hook_manager(cls, config: Any) -> HookManager:
        """
        Create a default hook manager based on configuration.
        
        Args:
            config: Training configuration
            
        Returns:
            HookManager instance
        """
        hooks = cls.create_default_hooks(config)
        return cls.create_hook_manager(hooks)


# Register hook factory with component registry
registry.register_hook("HookFactory", HookFactory) 