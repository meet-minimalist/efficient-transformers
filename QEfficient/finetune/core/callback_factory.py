"""
Callback factory for creating callback instances from configuration.
"""

import logging
from typing import Dict, List, Any, Type

from .callbacks import (
    BaseCallback, CheckpointCallback, ConvergenceCallback, 
    MaxStepCallback, LoggingCallback, LearningRateCallback
)
from .component_registry import registry

logger = logging.getLogger(__name__)


class CallbackFactory:
    """
    Factory for creating callback instances from configuration.
    """

    _CALLBACK_REGISTRY = {
        'checkpoint': CheckpointCallback,
        'convergence': ConvergenceCallback,
        'max_step': MaxStepCallback,
        'logging': LoggingCallback,
        'learning_rate': LearningRateCallback,
    }

    @classmethod
    def register_callback(cls, name: str, callback_class: Type[BaseCallback]) -> None:
        """
        Register a new callback class.
        
        Args:
            name: Name of the callback
            callback_class: Callback class to register
        """
        cls._CALLBACK_REGISTRY[name] = callback_class
        logger.info(f"Registered callback: {name}")

    @classmethod
    def create_callback(cls, name: str, **kwargs) -> BaseCallback:
        """
        Create a callback instance.
        
        Args:
            name: Name of the callback
            **kwargs: Callback-specific parameters
            
        Returns:
            Callback instance
        """
        if name not in cls._CALLBACK_REGISTRY:
            raise ValueError(f"Unknown callback: {name}. Available: {list(cls._CALLBACK_REGISTRY.keys())}")
        
        callback_class = cls._CALLBACK_REGISTRY[name]
        return callback_class(**kwargs)

    @classmethod
    def create_callbacks_from_config(cls, callbacks_config: List[Dict[str, Any]]) -> List[BaseCallback]:
        """
        Create multiple callbacks from configuration list.
        
        Args:
            callbacks_config: List of callback configurations
            
        Returns:
            List of callback instances
        """
        callbacks = []
        
        for callback_config in callbacks_config:
            if isinstance(callback_config, dict):
                name = callback_config.pop('name', 'logging')
                enabled = callback_config.pop('enabled', True)
                
                if enabled:
                    callback = cls.create_callback(name, **callback_config)
                    callbacks.append(callback)
                    logger.info(f"Created callback: {name}")
            elif isinstance(callback_config, str):
                # Simple string configuration
                callback = cls.create_callback(callback_config)
                callbacks.append(callback)
                logger.info(f"Created callback: {callback_config}")
        
        return callbacks

    @classmethod
    def create_default_callbacks(cls, config: Any) -> List[BaseCallback]:
        """
        Create default callbacks based on configuration.
        
        Args:
            config: Training configuration
            
        Returns:
            List of default callback instances
        """
        callbacks = []
        
        # Always add logging callback
        logging_callback = cls.create_callback('logging', log_every_n_steps=10)
        callbacks.append(logging_callback)
        
        # Add checkpoint callback if saving is enabled
        if getattr(config, 'save_model', False):
            checkpoint_callback = cls.create_callback(
                'checkpoint',
                save_every_n_epochs=getattr(config, 'save_every_n_epochs', 1),
                save_every_n_steps=getattr(config, 'intermediate_step_save', 0),
                save_best_only=getattr(config, 'save_best_only', False),
                max_checkpoints=getattr(config, 'max_checkpoints', 5)
            )
            callbacks.append(checkpoint_callback)
        
        # Add convergence callback if convergence monitoring is enabled
        if hasattr(config, 'convergence_counter') and config.convergence_counter > 0:
            convergence_callback = cls.create_callback(
                'convergence',
                patience=getattr(config, 'convergence_patience', 5),
                min_delta=getattr(config, 'convergence_min_delta', 1e-4),
                monitor=getattr(config, 'convergence_monitor', 'val_loss'),
                convergence_threshold=getattr(config, 'convergence_threshold', 1e-6)
            )
            callbacks.append(convergence_callback)
        
        # Add max step callback if max steps are specified
        if hasattr(config, 'max_train_steps') and config.max_train_steps > 0:
            max_step_callback = cls.create_callback(
                'max_step',
                max_steps=config.max_train_steps,
                max_epochs=getattr(config, 'num_epochs', 0)
            )
            callbacks.append(max_step_callback)
        
        # Add learning rate callback
        lr_callback = cls.create_callback('learning_rate', log_lr=True)
        callbacks.append(lr_callback)
        
        return callbacks


# Register callback factory with component registry
registry.register_callback("CallbackFactory", CallbackFactory) 