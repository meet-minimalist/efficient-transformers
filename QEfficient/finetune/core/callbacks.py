"""
Callback system for the modular training system.
Provides BaseCallback abstract class and concrete callback implementations.
"""

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .config_manager import ConfigManager
from ..utils.logging_utils import logger
from ..utils.helper import is_rank_zero


@dataclass
class CallbackState:
    """State object passed to callbacks during training."""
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


class BaseCallback(ABC):
    """
    Abstract base class for all callbacks in the training system.
    Provides common interface and functionality for different callback types.
    """

    def __init__(self, **kwargs):
        """
        Initialize the callback.
        
        Args:
            **kwargs: Callback-specific parameters
        """
        self.config = kwargs
        self.enabled = kwargs.get('enabled', True)
        self.logger = logging.getLogger(f"{self.__class__.__name__}")

    @abstractmethod
    def on_train_start(self, trainer: Any, state: CallbackState) -> None:
        """Called at the beginning of training."""
        pass

    @abstractmethod
    def on_train_end(self, trainer: Any, state: CallbackState) -> None:
        """Called at the end of training."""
        pass

    @abstractmethod
    def on_epoch_start(self, trainer: Any, state: CallbackState) -> None:
        """Called at the beginning of each epoch."""
        pass

    @abstractmethod
    def on_epoch_end(self, trainer: Any, state: CallbackState) -> None:
        """Called at the end of each epoch."""
        pass

    @abstractmethod
    def on_step_start(self, trainer: Any, state: CallbackState) -> None:
        """Called at the beginning of each training step."""
        pass

    @abstractmethod
    def on_step_end(self, trainer: Any, state: CallbackState) -> None:
        """Called at the end of each training step."""
        pass

    @abstractmethod
    def on_validation_start(self, trainer: Any, state: CallbackState) -> None:
        """Called at the beginning of validation."""
        pass

    @abstractmethod
    def on_validation_end(self, trainer: Any, state: CallbackState) -> None:
        """Called at the end of validation."""
        pass

    def should_call(self, state: CallbackState) -> bool:
        """Check if the callback should be called based on conditions."""
        return self.enabled


class CheckpointCallback(BaseCallback):
    """
    Callback for saving model checkpoints.
    Supports saving at different intervals and conditions.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.save_every_n_epochs = kwargs.get('save_every_n_epochs', 1)
        self.save_every_n_steps = kwargs.get('save_every_n_steps', 0)
        self.save_best_only = kwargs.get('save_best_only', False)
        self.save_last = kwargs.get('save_last', True)
        self.max_checkpoints = kwargs.get('max_checkpoints', 5)
        self.checkpoint_dir = kwargs.get('checkpoint_dir', None)
        self.saved_checkpoints = []

    def on_train_start(self, trainer: Any, state: CallbackState) -> None:
        """Setup checkpoint directory."""
        if self.checkpoint_dir is None:
            self.checkpoint_dir = Path(trainer.config.output_dir) / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Checkpoint directory: {self.checkpoint_dir}")

    def on_train_end(self, trainer: Any, state: CallbackState) -> None:
        """Save final checkpoint."""
        if self.save_last:
            self._save_checkpoint(trainer, state, "final")

    def on_epoch_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at epoch start."""
        pass

    def on_epoch_end(self, trainer: Any, state: CallbackState) -> None:
        """Save checkpoint at epoch end if conditions are met."""
        if not is_rank_zero():
            return

        # Save every N epochs
        if self.save_every_n_epochs > 0 and (state.epoch + 1) % self.save_every_n_epochs == 0:
            self._save_checkpoint(trainer, state, f"epoch_{state.epoch + 1}")

        # Save best model
        if self.save_best_only and state.val_loss < state.best_val_loss:
            self._save_checkpoint(trainer, state, "best")

    def on_step_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at step start."""
        pass

    def on_step_end(self, trainer: Any, state: CallbackState) -> None:
        """Save checkpoint at step end if conditions are met."""
        if not is_rank_zero():
            return

        # Save every N steps
        if self.save_every_n_steps > 0 and state.global_step % self.save_every_n_steps == 0:
            self._save_checkpoint(trainer, state, f"step_{state.global_step}")

    def on_validation_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at validation start."""
        pass

    def on_validation_end(self, trainer: Any, state: CallbackState) -> None:
        """Save best model after validation."""
        if not is_rank_zero():
            return

        if state.val_loss < state.best_val_loss:
            self._save_checkpoint(trainer, state, "best")

    def _save_checkpoint(self, trainer: Any, state: CallbackState, suffix: str) -> None:
        """Save a checkpoint with the given suffix."""
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{suffix}.pt"
        
        checkpoint = {
            'epoch': state.epoch,
            'step': state.step,
            'global_step': state.global_step,
            'model_state_dict': trainer.model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'scheduler_state_dict': trainer.scheduler.state_dict() if trainer.scheduler else None,
            'best_val_loss': state.best_val_loss,
            'train_metrics': state.train_metrics,
            'val_metrics': state.val_metrics,
            'config': trainer.config.to_dict()
        }

        torch.save(checkpoint, checkpoint_path)
        self.saved_checkpoints.append(checkpoint_path)
        
        # Keep only the last N checkpoints
        if len(self.saved_checkpoints) > self.max_checkpoints:
            old_checkpoint = self.saved_checkpoints.pop(0)
            if old_checkpoint.exists() and "best" not in str(old_checkpoint):
                old_checkpoint.unlink()

        self.logger.info(f"Saved checkpoint: {checkpoint_path}")


class ConvergenceCallback(BaseCallback):
    """
    Callback for monitoring training convergence.
    Tracks loss trends and can trigger early stopping.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.patience = kwargs.get('patience', 5)
        self.min_delta = kwargs.get('min_delta', 1e-4)
        self.monitor = kwargs.get('monitor', 'val_loss')
        self.mode = kwargs.get('mode', 'min')  # 'min' or 'max'
        self.window_size = kwargs.get('window_size', 10)
        self.convergence_threshold = kwargs.get('convergence_threshold', 1e-6)
        
        self.best_score = float('inf') if self.mode == 'min' else float('-inf')
        self.wait_count = 0
        self.loss_history = []
        self.convergence_counter = 0

    def on_train_start(self, trainer: Any, state: CallbackState) -> None:
        """Initialize convergence tracking."""
        self.loss_history = []
        self.wait_count = 0
        self.convergence_counter = 0
        self.logger.info(f"Convergence monitoring: {self.monitor} (mode: {self.mode})")

    def on_train_end(self, trainer: Any, state: CallbackState) -> None:
        """Log final convergence status."""
        if state.should_stop:
            self.logger.info("Training stopped due to convergence criteria")

    def on_epoch_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at epoch start."""
        pass

    def on_epoch_end(self, trainer: Any, state: CallbackState) -> None:
        """Check convergence at epoch end."""
        self._check_convergence(state)

    def on_step_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at step start."""
        pass

    def on_step_end(self, trainer: Any, state: CallbackState) -> None:
        """Check convergence at step end."""
        self._check_convergence(state)

    def on_validation_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at validation start."""
        pass

    def on_validation_end(self, trainer: Any, state: CallbackState) -> None:
        """Check convergence after validation."""
        self._check_convergence(state)

    def _check_convergence(self, state: CallbackState) -> None:
        """Check if training has converged."""
        # Get the monitored value
        if self.monitor == 'val_loss':
            current_score = state.val_loss
        elif self.monitor == 'train_loss':
            current_score = state.train_loss
        else:
            current_score = state.train_metrics.get(self.monitor, float('inf'))

        # Add to history
        self.loss_history.append(current_score)
        if len(self.loss_history) > self.window_size:
            self.loss_history.pop(0)

        # Check for improvement
        if self.mode == 'min':
            improved = current_score < self.best_score - self.min_delta
        else:
            improved = current_score > self.best_score + self.min_delta

        if improved:
            self.best_score = current_score
            self.wait_count = 0
        else:
            self.wait_count += 1

        # Check for early stopping
        if self.wait_count >= self.patience:
            state.should_stop = True
            self.logger.info(f"Early stopping triggered after {self.patience} epochs without improvement")

        # Check for convergence (small changes)
        if len(self.loss_history) >= 2:
            recent_changes = [abs(self.loss_history[i] - self.loss_history[i-1]) 
                            for i in range(1, len(self.loss_history))]
            avg_change = sum(recent_changes) / len(recent_changes)
            
            if avg_change < self.convergence_threshold:
                self.convergence_counter += 1
                if self.convergence_counter >= 3:  # Require 3 consecutive checks
                    state.should_stop = True
                    self.logger.info(f"Training converged (avg change: {avg_change:.2e})")
            else:
                self.convergence_counter = 0


class MaxStepCallback(BaseCallback):
    """
    Callback for stopping training after a maximum number of steps.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_steps = kwargs.get('max_steps', 0)
        self.max_epochs = kwargs.get('max_epochs', 0)

    def on_train_start(self, trainer: Any, state: CallbackState) -> None:
        """Log max step configuration."""
        if self.max_steps > 0:
            self.logger.info(f"Training will stop after {self.max_steps} steps")
        if self.max_epochs > 0:
            self.logger.info(f"Training will stop after {self.max_epochs} epochs")

    def on_train_end(self, trainer: Any, state: CallbackState) -> None:
        """Log final step count."""
        self.logger.info(f"Training completed: {state.global_step} steps, {state.epoch + 1} epochs")

    def on_epoch_start(self, trainer: Any, state: CallbackState) -> None:
        """Check max epochs."""
        if self.max_epochs > 0 and state.epoch >= self.max_epochs:
            state.should_stop = True
            self.logger.info(f"Training stopped: reached max epochs ({self.max_epochs})")

    def on_epoch_end(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at epoch end."""
        pass

    def on_step_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at step start."""
        pass

    def on_step_end(self, trainer: Any, state: CallbackState) -> None:
        """Check max steps."""
        if self.max_steps > 0 and state.global_step >= self.max_steps:
            state.should_stop = True
            self.logger.info(f"Training stopped: reached max steps ({self.max_steps})")

    def on_validation_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at validation start."""
        pass

    def on_validation_end(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at validation end."""
        pass


class LoggingCallback(BaseCallback):
    """
    Callback for enhanced logging during training.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.log_every_n_steps = kwargs.get('log_every_n_steps', 10)
        self.log_every_n_epochs = kwargs.get('log_every_n_epochs', 1)
        self.log_metrics = kwargs.get('log_metrics', True)
        self.log_gradients = kwargs.get('log_gradients', False)

    def on_train_start(self, trainer: Any, state: CallbackState) -> None:
        """Log training start."""
        self.logger.info("Starting training...")
        self.logger.info(f"Model: {trainer.config.model.name}")
        self.logger.info(f"Device: {trainer.config.device}")
        self.logger.info(f"Batch size: {trainer.config.train_batch_size}")

    def on_train_end(self, trainer: Any, state: CallbackState) -> None:
        """Log training end."""
        self.logger.info("Training completed!")
        self.logger.info(f"Final train loss: {state.train_loss:.4f}")
        self.logger.info(f"Best val loss: {state.best_val_loss:.4f}")

    def on_epoch_start(self, trainer: Any, state: CallbackState) -> None:
        """Log epoch start."""
        self.logger.info(f"Starting epoch {state.epoch + 1}")

    def on_epoch_end(self, trainer: Any, state: CallbackState) -> None:
        """Log epoch end."""
        if (state.epoch + 1) % self.log_every_n_epochs == 0:
            self.logger.info(f"Epoch {state.epoch + 1} completed - "
                           f"Train loss: {state.train_loss:.4f}, "
                           f"Val loss: {state.val_loss:.4f}")

    def on_step_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at step start."""
        pass

    def on_step_end(self, trainer: Any, state: CallbackState) -> None:
        """Log step metrics."""
        if state.global_step % self.log_every_n_steps == 0:
            self.logger.info(f"Step {state.global_step} - Loss: {state.train_loss:.4f}")

    def on_validation_start(self, trainer: Any, state: CallbackState) -> None:
        """Log validation start."""
        self.logger.info("Starting validation...")

    def on_validation_end(self, trainer: Any, state: CallbackState) -> None:
        """Log validation results."""
        self.logger.info(f"Validation completed - Loss: {state.val_loss:.4f}")


class LearningRateCallback(BaseCallback):
    """
    Callback for learning rate monitoring and scheduling.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.log_lr = kwargs.get('log_lr', True)
        self.lr_scheduler_patience = kwargs.get('lr_scheduler_patience', 3)
        self.lr_scheduler_factor = kwargs.get('lr_scheduler_factor', 0.5)
        self.min_lr = kwargs.get('min_lr', 1e-7)

    def on_train_start(self, trainer: Any, state: CallbackState) -> None:
        """Log initial learning rate."""
        if self.log_lr and trainer.optimizer:
            initial_lr = trainer.optimizer.param_groups[0]['lr']
            self.logger.info(f"Initial learning rate: {initial_lr}")

    def on_train_end(self, trainer: Any, state: CallbackState) -> None:
        """Log final learning rate."""
        if self.log_lr and trainer.optimizer:
            final_lr = trainer.optimizer.param_groups[0]['lr']
            self.logger.info(f"Final learning rate: {final_lr}")

    def on_epoch_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at epoch start."""
        pass

    def on_epoch_end(self, trainer: Any, state: CallbackState) -> None:
        """Log learning rate at epoch end."""
        if self.log_lr and trainer.optimizer:
            current_lr = trainer.optimizer.param_groups[0]['lr']
            self.logger.info(f"Epoch {state.epoch + 1} - Learning rate: {current_lr}")

    def on_step_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at step start."""
        pass

    def on_step_end(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at step end."""
        pass

    def on_validation_start(self, trainer: Any, state: CallbackState) -> None:
        """No action needed at validation start."""
        pass

    def on_validation_end(self, trainer: Any, state: CallbackState) -> None:
        """Check if learning rate should be reduced."""
        if trainer.scheduler and hasattr(trainer.scheduler, 'step'):
            # This would typically be handled by the scheduler itself
            pass


class CallbackManager:
    """
    Manager for handling multiple callbacks during training.
    """

    def __init__(self, callbacks: List[BaseCallback]):
        """
        Initialize callback manager.
        
        Args:
            callbacks: List of callback instances
        """
        self.callbacks = [cb for cb in callbacks if cb.enabled]
        self.state = CallbackState()

    def call_all(self, method_name: str, trainer: Any) -> None:
        """
        Call a method on all enabled callbacks.
        
        Args:
            method_name: Name of the method to call
            trainer: Trainer instance
        """
        for callback in self.callbacks:
            if hasattr(callback, method_name):
                method = getattr(callback, method_name)
                try:
                    method(trainer, self.state)
                except Exception as e:
                    logger.error(f"Error in callback {callback.__class__.__name__}.{method_name}: {e}")

    def update_state(self, **kwargs) -> None:
        """Update the callback state."""
        for key, value in kwargs.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)

    def should_stop(self) -> bool:
        """Check if training should stop."""
        return self.state.should_stop

    def should_save(self) -> bool:
        """Check if model should be saved."""
        return self.state.should_save

    def should_log(self) -> bool:
        """Check if metrics should be logged."""
        return self.state.should_log 