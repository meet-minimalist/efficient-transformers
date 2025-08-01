"""
Optimizer components for the training system.
"""

import torch
import torch.optim as optim
from typing import Any, Dict, List
from abc import ABC, abstractmethod


class BaseOptimizer(ABC):
    """Base class for all optimizers."""
    
    def __init__(self, model_params, **kwargs):
        self.model_params = model_params
        self.kwargs = kwargs
        self.optimizer = self._create_optimizer()
        
    @abstractmethod
    def _create_optimizer(self):
        """Create and return the optimizer instance."""
        pass
        
    def step(self):
        """Perform optimization step."""
        return self.optimizer.step()
        
    def zero_grad(self):
        """Zero gradients."""
        return self.optimizer.zero_grad()
        
    def state_dict(self):
        """Get optimizer state."""
        return self.optimizer.state_dict()
        
    def load_state_dict(self, state_dict):
        """Load optimizer state."""
        return self.optimizer.load_state_dict(state_dict)
        
    @property
    def param_groups(self):
        """Get parameter groups."""
        return self.optimizer.param_groups


class AdamWOptimizer(BaseOptimizer):
    """AdamW optimizer wrapper."""
    
    def _create_optimizer(self):
        return optim.AdamW(
            self.model_params,
            lr=self.kwargs.get('lr', 3e-4),
            weight_decay=self.kwargs.get('weight_decay', 0.0),
            betas=self.kwargs.get('betas', (0.9, 0.999)),
            eps=self.kwargs.get('eps', 1e-8),
            amsgrad=self.kwargs.get('amsgrad', False)
        )


class AdamOptimizer(BaseOptimizer):
    """Adam optimizer wrapper."""
    
    def _create_optimizer(self):
        return optim.Adam(
            self.model_params,
            lr=self.kwargs.get('lr', 3e-4),
            weight_decay=self.kwargs.get('weight_decay', 0.0),
            betas=self.kwargs.get('betas', (0.9, 0.999)),
            eps=self.kwargs.get('eps', 1e-8),
            amsgrad=self.kwargs.get('amsgrad', False)
        )


class SGDOptimizer(BaseOptimizer):
    """SGD optimizer wrapper."""
    
    def _create_optimizer(self):
        return optim.SGD(
            self.model_params,
            lr=self.kwargs.get('lr', 0.01),
            momentum=self.kwargs.get('momentum', 0.0),
            weight_decay=self.kwargs.get('weight_decay', 0.0),
            dampening=self.kwargs.get('dampening', 0.0),
            nesterov=self.kwargs.get('nesterov', False)
        )


class LionOptimizer(BaseOptimizer):
    """Lion optimizer wrapper (requires lion-pytorch package)."""
    
    def _create_optimizer(self):
        try:
            from lion_pytorch import Lion
            return Lion(
                self.model_params,
                lr=self.kwargs.get('lr', 3e-4),
                weight_decay=self.kwargs.get('weight_decay', 0.0),
                betas=self.kwargs.get('betas', (0.9, 0.999))
            )
        except ImportError:
            raise ImportError("Lion optimizer requires 'lion-pytorch' package. Install with: pip install lion-pytorch")


class AdaFactorOptimizer(BaseOptimizer):
    """AdaFactor optimizer wrapper."""
    
    def _create_optimizer(self):
        return optim.Adafactor(
            self.model_params,
            lr=self.kwargs.get('lr', 3e-4),
            weight_decay=self.kwargs.get('weight_decay', 0.0),
            scale_parameter=self.kwargs.get('scale_parameter', True),
            relative_step=self.kwargs.get('relative_step', True),
            warmup_init=self.kwargs.get('warmup_init', False)
        )


# Register optimizers with the registry
from ..core.component_registry import registry

registry.register_optimizer("adamw", AdamWOptimizer)
registry.register_optimizer("adam", AdamOptimizer)
registry.register_optimizer("sgd", SGDOptimizer)
registry.register_optimizer("lion", LionOptimizer)
registry.register_optimizer("adafactor", AdaFactorOptimizer) 