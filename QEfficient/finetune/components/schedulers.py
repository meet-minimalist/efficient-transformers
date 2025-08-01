"""
Learning rate scheduler components for the training system.
"""

import torch
import torch.optim.lr_scheduler as lr_scheduler
import math
from typing import Any, Dict, Optional
from abc import ABC, abstractmethod


class BaseScheduler(ABC):
    """Base class for all schedulers."""
    
    def __init__(self, optimizer, **kwargs):
        self.optimizer = optimizer
        self.kwargs = kwargs
        self.scheduler = self._create_scheduler()
        
    @abstractmethod
    def _create_scheduler(self):
        """Create and return the scheduler instance."""
        pass
        
    def step(self, metrics=None):
        """Step the scheduler."""
        return self.scheduler.step(metrics)
        
    def state_dict(self):
        """Get scheduler state."""
        return self.scheduler.state_dict()
        
    def load_state_dict(self, state_dict):
        """Load scheduler state."""
        return self.scheduler.load_state_dict(state_dict)
        
    def get_last_lr(self):
        """Get the last learning rate."""
        return self.scheduler.get_last_lr()


class StepScheduler(BaseScheduler):
    """Step learning rate scheduler."""
    
    def _create_scheduler(self):
        return lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.kwargs.get('step_size', 1),
            gamma=self.kwargs.get('gamma', 0.85)
        )


class CosineScheduler(BaseScheduler):
    """Cosine annealing learning rate scheduler."""
    
    def _create_scheduler(self):
        return lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.kwargs.get('T_max', 100),
            eta_min=self.kwargs.get('eta_min', 0)
        )


class LinearScheduler(BaseScheduler):
    """Linear learning rate scheduler."""
    
    def _create_scheduler(self):
        return lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=self.kwargs.get('start_factor', 1.0),
            end_factor=self.kwargs.get('end_factor', 0.1),
            total_iters=self.kwargs.get('total_iters', 100)
        )


class ExponentialScheduler(BaseScheduler):
    """Exponential learning rate scheduler."""
    
    def _create_scheduler(self):
        return lr_scheduler.ExponentialLR(
            self.optimizer,
            gamma=self.kwargs.get('gamma', 0.95)
        )


class MultiStepScheduler(BaseScheduler):
    """Multi-step learning rate scheduler."""
    
    def _create_scheduler(self):
        return lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=self.kwargs.get('milestones', [30, 60, 90]),
            gamma=self.kwargs.get('gamma', 0.1)
        )


class CosineAnnealingWarmRestartsScheduler(BaseScheduler):
    """Cosine annealing with warm restarts scheduler."""
    
    def _create_scheduler(self):
        return lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=self.kwargs.get('T_0', 10),
            T_mult=self.kwargs.get('T_mult', 1),
            eta_min=self.kwargs.get('eta_min', 0)
        )


class OneCycleScheduler(BaseScheduler):
    """One cycle learning rate scheduler."""
    
    def _create_scheduler(self):
        return lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.kwargs.get('max_lr', 0.1),
            total_steps=self.kwargs.get('total_steps', 100),
            pct_start=self.kwargs.get('pct_start', 0.3),
            anneal_strategy=self.kwargs.get('anneal_strategy', 'cos'),
            cycle_momentum=self.kwargs.get('cycle_momentum', True),
            base_momentum=self.kwargs.get('base_momentum', 0.85),
            max_momentum=self.kwargs.get('max_momentum', 0.95),
            div_factor=self.kwargs.get('div_factor', 25.0),
            final_div_factor=self.kwargs.get('final_div_factor', 1e4)
        )


class CustomCosineScheduler(BaseScheduler):
    """Custom cosine scheduler with warmup."""
    
    def __init__(self, optimizer, **kwargs):
        self.optimizer = optimizer
        self.kwargs = kwargs
        self.warmup_steps = kwargs.get('warmup_steps', 0)
        self.total_steps = kwargs.get('total_steps', 1000)
        self.min_lr = kwargs.get('min_lr', 0.0)
        self.current_step = 0
        
    def _create_scheduler(self):
        # This is a custom scheduler, so we don't use torch's built-in scheduler
        return None
        
    def step(self, metrics=None):
        """Custom step implementation."""
        self.current_step += 1
        
        if self.current_step <= self.warmup_steps:
            # Warmup phase
            lr_scale = self.current_step / self.warmup_steps
        else:
            # Cosine decay phase
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr_scale = 0.5 * (1 + math.cos(math.pi * progress))
            
        # Apply learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.kwargs.get('lr', 3e-4) * lr_scale
            
    def get_last_lr(self):
        """Get the last learning rate."""
        return [group['lr'] for group in self.optimizer.param_groups]


class PolynomialScheduler(BaseScheduler):
    """Polynomial learning rate scheduler."""
    
    def __init__(self, optimizer, **kwargs):
        self.optimizer = optimizer
        self.kwargs = kwargs
        self.total_steps = kwargs.get('total_steps', 1000)
        self.power = kwargs.get('power', 1.0)
        self.current_step = 0
        
    def _create_scheduler(self):
        # Custom polynomial scheduler
        return None
        
    def step(self, metrics=None):
        """Custom step implementation."""
        self.current_step += 1
        
        # Polynomial decay
        progress = self.current_step / self.total_steps
        lr_scale = (1 - progress) ** self.power
        
        # Apply learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.kwargs.get('lr', 3e-4) * lr_scale
            
    def get_last_lr(self):
        """Get the last learning rate."""
        return [group['lr'] for group in self.optimizer.param_groups]


# Register schedulers with the registry
from ..core.component_registry import registry

registry.register_scheduler("step", StepScheduler)
registry.register_scheduler("cosine", CosineScheduler)
registry.register_scheduler("linear", LinearScheduler)
registry.register_scheduler("exponential", ExponentialScheduler)
registry.register_scheduler("multistep", MultiStepScheduler)
registry.register_scheduler("cosine_warm_restarts", CosineAnnealingWarmRestartsScheduler)
registry.register_scheduler("onecycle", OneCycleScheduler)
registry.register_scheduler("custom_cosine", CustomCosineScheduler)
registry.register_scheduler("polynomial", PolynomialScheduler) 