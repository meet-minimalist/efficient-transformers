"""
Component registry for managing different training components.
This allows easy registration and retrieval of optimizers, schedulers, datasets, etc.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Type, Optional, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class ComponentRegistry:
    """Registry for managing different training components."""
    
    def __init__(self):
        self._optimizers: Dict[str, Type] = {}
        self._schedulers: Dict[str, Type] = {}
        self._datasets: Dict[str, Type] = {}
        self._models: Dict[str, Type] = {}
        self._tokenizers: Dict[str, Type] = {}
        self._data_collators: Dict[str, Type] = {}
        self._metrics: Dict[str, Type] = {}
        self._loss_functions: Dict[str, Type] = {}
        self._callbacks: Dict[str, Type] = {}
        self._hooks: Dict[str, Type] = {}
        
    def register_optimizer(self, name: str, optimizer_class: Type) -> None:
        """Register an optimizer class."""
        self._optimizers[name] = optimizer_class
        logger.info(f"Registered optimizer: {name}")
        
    def register_scheduler(self, name: str, scheduler_class: Type) -> None:
        """Register a scheduler class."""
        self._schedulers[name] = scheduler_class
        logger.info(f"Registered scheduler: {name}")
        
    def register_dataset(self, name: str, dataset_class: Type) -> None:
        """Register a dataset class."""
        self._datasets[name] = dataset_class
        logger.info(f"Registered dataset: {name}")
        
    def register_model(self, name: str, model_class: Type) -> None:
        """Register a model class."""
        self._models[name] = model_class
        logger.info(f"Registered model: {name}")
        
    def register_tokenizer(self, name: str, tokenizer_class: Type) -> None:
        """Register a tokenizer class."""
        self._tokenizers[name] = tokenizer_class
        logger.info(f"Registered tokenizer: {name}")
        
    def register_data_collator(self, name: str, collator_class: Type) -> None:
        """Register a data collator class."""
        self._data_collators[name] = collator_class
        logger.info(f"Registered data collator: {name}")
        
    def register_metric(self, name: str, metric_class: Type) -> None:
        """Register a metric class."""
        self._metrics[name] = metric_class
        logger.info(f"Registered metric: {name}")

    def register_loss_function(self, name: str, loss_function_class: Type) -> None:
        """Register a loss function class."""
        self._loss_functions[name] = loss_function_class
        logger.info(f"Registered loss function: {name}")

    def register_callback(self, name: str, callback_class: Type) -> None:
        """Register a callback class."""
        self._callbacks[name] = callback_class
        logger.info(f"Registered callback: {name}")

    def register_hook(self, name: str, hook_class: Type) -> None:
        """Register a hook class."""
        self._hooks[name] = hook_class
        logger.info(f"Registered hook: {name}")

    def get_optimizer(self, name: str) -> Optional[Type]:
        """Get optimizer class by name."""
        return self._optimizers.get(name)

    def get_scheduler(self, name: str) -> Optional[Type]:
        """Get scheduler class by name."""
        return self._schedulers.get(name)

    def get_dataset(self, name: str) -> Optional[Type]:
        """Get dataset class by name."""
        return self._datasets.get(name)

    def get_model(self, name: str) -> Optional[Type]:
        """Get model class by name."""
        return self._models.get(name)

    def get_tokenizer(self, name: str) -> Optional[Type]:
        """Get tokenizer class by name."""
        return self._tokenizers.get(name)

    def get_data_collator(self, name: str) -> Optional[Type]:
        """Get data collator class by name."""
        return self._data_collators.get(name)

    def get_metric(self, name: str) -> Optional[Type]:
        """Get metric class by name."""
        return self._metrics.get(name)

    def get_loss_function(self, name: str) -> Optional[Type]:
        """Get loss function class by name."""
        return self._loss_functions.get(name)

    def get_callback(self, name: str) -> Optional[Type]:
        """Get callback class by name."""
        return self._callbacks.get(name)

    def get_hook(self, name: str) -> Optional[Type]:
        """Get hook class by name."""
        return self._hooks.get(name)
        
    def list_optimizers(self) -> list[str]:
        """List all registered optimizers."""
        return list(self._optimizers.keys())
        
    def list_schedulers(self) -> list[str]:
        """List all registered schedulers."""
        return list(self._schedulers.keys())
        
    def list_datasets(self) -> list[str]:
        """List all registered datasets."""
        return list(self._datasets.keys())
        
    def list_models(self) -> list[str]:
        """List all registered models."""
        return list(self._models.keys())
        
    def list_tokenizers(self) -> list[str]:
        """List all registered tokenizers."""
        return list(self._tokenizers.keys())
        
    def list_data_collators(self) -> list[str]:
        """List all registered data collators."""
        return list(self._data_collators.keys())
        
    def list_metrics(self) -> list[str]:
        """List all registered metrics."""
        return list(self._metrics.keys())

    def list_loss_functions(self) -> list[str]:
        """List all registered loss functions."""
        return list(self._loss_functions.keys())

    def list_callbacks(self) -> list[str]:
        """List all registered callbacks."""
        return list(self._callbacks.keys())

    def list_hooks(self) -> list[str]:
        """List all registered hooks."""
        return list(self._hooks.keys())


# Global registry instance
registry = ComponentRegistry()


class ComponentFactory:
    """Factory for creating components using the registry."""
    
    @staticmethod
    def create_optimizer(name: str, model_params, **kwargs) -> Any:
        """Create an optimizer instance."""
        optimizer_class = registry.get_optimizer(name)
        if optimizer_class is None:
            raise ValueError(f"Unknown optimizer: {name}. Available: {registry.list_optimizers()}")
        return optimizer_class(model_params, **kwargs)
        
    @staticmethod
    def create_scheduler(name: str, optimizer, **kwargs) -> Any:
        """Create a scheduler instance."""
        scheduler_class = registry.get_scheduler(name)
        if scheduler_class is None:
            raise ValueError(f"Unknown scheduler: {name}. Available: {registry.list_schedulers()}")
        return scheduler_class(optimizer, **kwargs)
        
    @staticmethod
    def create_dataset(name: str, **kwargs) -> Any:
        """Create a dataset instance."""
        dataset_class = registry.get_dataset(name)
        if dataset_class is None:
            raise ValueError(f"Unknown dataset: {name}. Available: {registry.list_datasets()}")
        return dataset_class(**kwargs)
        
    @staticmethod
    def create_model(name: str, **kwargs) -> Any:
        """Create a model instance."""
        model_class = registry.get_model(name)
        if model_class is None:
            raise ValueError(f"Unknown model: {name}. Available: {registry.list_models()}")
        return model_class(**kwargs)
        
    @staticmethod
    def create_tokenizer(name: str, **kwargs) -> Any:
        """Create a tokenizer instance."""
        tokenizer_class = registry.get_tokenizer(name)
        if tokenizer_class is None:
            raise ValueError(f"Unknown tokenizer: {name}. Available: {registry.list_tokenizers()}")
        return tokenizer_class(**kwargs)
        
    @staticmethod
    def create_data_collator(name: str, **kwargs) -> Any:
        """Create a data collator instance."""
        collator_class = registry.get_data_collator(name)
        if collator_class is None:
            raise ValueError(f"Unknown data collator: {name}. Available: {registry.list_data_collators()}")
        return collator_class(**kwargs)
        
    @staticmethod
    def create_metric(name: str, **kwargs) -> Any:
        """Create a metric instance."""
        metric_class = registry.get_metric(name)
        if metric_class is None:
            raise ValueError(f"Unknown metric: {name}. Available: {registry.list_metrics()}")
        return metric_class(**kwargs)

    @staticmethod
    def create_loss_function(name: str, **kwargs) -> Any:
        """Create a loss function instance."""
        loss_function_class = registry.get_loss_function(name)
        if loss_function_class is None:
            raise ValueError(f"Unknown loss function: {name}. Available: {registry.list_loss_functions()}")
        return loss_function_class(**kwargs)

    @staticmethod
    def create_callback(name: str, **kwargs) -> Any:
        """Create a callback instance."""
        callback_class = registry.get_callback(name)
        if callback_class is None:
            raise ValueError(f"Unknown callback: {name}. Available: {registry.list_callbacks()}")
        return callback_class(**kwargs)

    @staticmethod
    def create_hook(name: str, **kwargs) -> Any:
        """Create a hook instance."""
        hook_class = registry.get_hook(name)
        if hook_class is None:
            raise ValueError(f"Unknown hook: {name}. Available: {registry.list_hooks()}")
        return hook_class(**kwargs) 