"""
Base trainer architecture for the modular training system.
Provides BaseTrainer abstract class with common functionality.
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, Optional, Tuple, List
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config_manager import ConfigManager
from .component_registry import ComponentFactory, registry
from .models import BaseModel, ModelFactory
from .callbacks import CallbackManager, CallbackState
from .callback_factory import CallbackFactory
from .hooks import HookManager, HookState
from .hook_factory import HookFactory
from ..utils.logging_utils import logger
from ..utils.helper import get_rank, get_world_size, is_rank_zero


class BaseTrainer(ABC):
    """
    Abstract base class for all trainers in the training system.
    Provides common training functionality and interface.
    """

    def __init__(self, config: ConfigManager):
        """
        Initialize base trainer with configuration.
        
        Args:
            config: Configuration manager instance
        """
        self.config = config
        self.config.validate_config()

        # Training components
        self.model: Optional[BaseModel] = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.train_dataloader = None
        self.eval_dataloader = None
        self.loss_function = None
        self.hook_manager: Optional[HookManager] = None

        # Training state
        self.current_epoch = 0
        self.current_step = 0
        self.best_eval_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'eval_loss': [],
            'train_metrics': [],
            'eval_metrics': []
        }

        # Setup callbacks
        self.setup_callbacks()

        # Setup hooks
        self.setup_hooks()

        # Setup logging
        self.setup_logging()

        # Setup distributed training
        self.setup_distributed_training()

        # Setup random seeds
        self.setup_seeds()

    def setup_callbacks(self) -> None:
        """Setup callbacks for training."""
        # Get callbacks from configuration or create defaults
        callbacks_config = getattr(self.config, 'callbacks', None)
        
        if callbacks_config:
            # Create callbacks from configuration
            from .callback_factory import CallbackFactory
            callbacks = CallbackFactory.create_callbacks_from_config(callbacks_config)
        else:
            # Create default callbacks
            from .callback_factory import CallbackFactory
            callbacks = CallbackFactory.create_default_callbacks(self.config)
        
        self.callback_manager = CallbackManager(callbacks)
        logger.log_rank_zero(f"Setup {len(callbacks)} callbacks")

    def setup_hooks(self) -> None:
        """Setup hooks for training."""
        # Get hooks from configuration or create defaults
        hooks_config = getattr(self.config, 'hooks', None)
        
        if hooks_config:
            # Create hooks from configuration
            hooks = HookFactory.create_hooks_from_config(hooks_config)
        else:
            # Create default hooks
            hooks = HookFactory.create_default_hooks(self.config)
        
        self.hook_manager = HookManager(hooks)
        logger.log_rank_zero(f"Setup {len(hooks)} hooks")

    def setup_logging(self) -> None:
        """Setup logging and tensorboard."""
        if is_rank_zero():
            # Create output directory
            os.makedirs(self.config.output_dir, exist_ok=True)

            # Setup tensorboard
            tensorboard_dir = Path(self.config.output_dir) / "runs" / datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            self.tensorboard_writer = SummaryWriter(log_dir=str(tensorboard_dir))
        else:
            self.tensorboard_writer = None

        # Setup logging level
        logging.getLogger().setLevel(getattr(logging, self.config.log_level.upper()))

    def setup_distributed_training(self) -> None:
        """Setup distributed training if enabled."""
        if not self.config.enable_ddp:
            return

        # Validate device configuration
        torch_device = torch.device(self.config.device)
        num_available_devices = getattr(torch, torch_device.type).device_count()

        assert get_world_size() * self.config.num_pp_stages <= num_available_devices, (
            "Number of devices required should be less than or equal to total available devices."
        )

        if self.config.enable_pp:
            assert self.config.num_pp_stages > 1, (
                f"For pipeline parallelism, num_pp_stages should be greater than 1. Got {self.config.num_pp_stages}"
            )

        assert torch_device.type != "cpu", "Host doesn't support single-node DDP"
        assert torch_device.index is None, f"DDP requires only device type, got: {torch_device}"

        # Initialize process group
        dist_backend_map = {"cpu": "gloo", "qaic": "qccl", "cuda": "gloo"}
        dist.init_process_group(backend=dist_backend_map[torch_device.type])

        if not self.config.enable_pp:
            getattr(torch, torch_device.type).set_device(dist.get_rank())

    def setup_seeds(self) -> None:
        """Setup random seeds for reproducibility."""
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(self.config.seed)
        torch.cuda.manual_seed(self.config.seed)
        torch.cuda.manual_seed_all(self.config.seed)

    def load_model_and_tokenizer(self) -> None:
        """Load model and tokenizer using the model factory."""
        logger.log_rank_zero(f"Loading model: {self.config.model.name}")

        # Get model configuration
        model_config = self.config.get_model_config()
        
        # Create model using factory
        self.model = ModelFactory.create_model(model_config)
        
        # Get tokenizer
        self.tokenizer = self.model.get_tokenizer()

        # Resize embeddings if needed
        if len(self.tokenizer) > self.model.get_input_embeddings().weight.shape[0]:
            logger.log_rank_zero("Resizing the embedding matrix to match the tokenizer vocab size.", logging.WARNING)
            self.model.resize_token_embeddings(len(self.tokenizer))

        # Apply PEFT if enabled
        if self.config.use_peft:
            self.apply_peft()

        # Move to device if not using pipeline parallelism
        if not self.config.enable_pp:
            self.model.to(self.config.device)



    def apply_peft(self) -> None:
        """Apply PEFT to the model."""
        from peft import PeftModel, get_peft_model
        from ..utils.config_utils import generate_peft_config

        if self.config.from_peft_checkpoint:
            self.model = PeftModel.from_pretrained(self.model, self.config.from_peft_checkpoint, is_trainable=True)
        else:
            peft_config = generate_peft_config(self.config)
            self.model = get_peft_model(self.model, peft_config)

    def setup_optimizer_and_scheduler(self) -> None:
        """Setup optimizer and scheduler using the component registry."""
        # Create optimizer
        optimizer_config = self.config.get_optimizer_config()
        optimizer_name = optimizer_config.pop('name')

        # Use registry-based creation
        self.optimizer = ComponentFactory.create_optimizer(optimizer_name, self.model.parameters(), **optimizer_config)

        # Create scheduler
        scheduler_config = self.config.get_scheduler_config()
        scheduler_name = scheduler_config.pop('name')

        # Use registry-based creation
        self.scheduler = ComponentFactory.create_scheduler(scheduler_name, self.optimizer, **scheduler_config)

        # Register hooks if hook manager is available
        if self.hook_manager is not None:
            self.hook_manager.register_all(self.model.model, self.optimizer)

    def setup_loss_function(self) -> None:
        """Setup loss function using the component registry."""
        loss_config = getattr(self.config, 'loss', {})
        loss_name = loss_config.get('name', 'cross_entropy')
        
        # Use registry-based creation
        self.loss_function = ComponentFactory.create_loss_function(loss_name, **loss_config)

    def setup_dataloaders(self) -> None:
        """Setup training and validation dataloaders."""
        from ..utils.dataset_utils import get_dataloader

        # Create training dataloader
        self.train_dataloader = get_dataloader(
            self.tokenizer,
            self.config.dataset,
            self.config,
            split="train"
        )

        logger.log_rank_zero(f"Number of Training Set Batches loaded = {len(self.train_dataloader)}")

        # Create validation dataloader if validation is enabled
        self.eval_dataloader = None
        if self.config.run_validation:
            self.eval_dataloader = get_dataloader(
                self.tokenizer,
                self.config.dataset,
                self.config,
                split="val"
            )

            if len(self.eval_dataloader) == 0:
                raise ValueError("Validation set is too small for dataloader to load even one batch.")

            logger.log_rank_zero(f"Number of Validation Set Batches loaded = {len(self.eval_dataloader)}")

    def setup_distributed_model(self) -> None:
        """Setup distributed model if DDP is enabled."""
        if not self.config.enable_ddp:
            return

        # Find parameters that don't require gradients
        ignore_names = set()
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                ignore_names.add(name)

        # Set parameters to ignore for DDP
        torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
            self.model, ignore_names
        )

        # Wrap model with DDP
        self.model = nn.parallel.DistributedDataParallel(self.model)

    @abstractmethod
    def compute_loss(self, batch: Dict[str, torch.Tensor], outputs: Any) -> torch.Tensor:
        """
        Compute loss for the given batch and model outputs.
        This method must be implemented by subclasses.
        
        Args:
            batch: Input batch
            outputs: Model outputs
            
        Returns:
            Computed loss tensor
        """
        pass

    @abstractmethod
    def compute_metrics(self, batch: Dict[str, torch.Tensor], outputs: Any, loss: torch.Tensor) -> Dict[str, float]:
        """
        Compute metrics for the given batch, outputs, and loss.
        This method must be implemented by subclasses.
        
        Args:
            batch: Input batch
            outputs: Model outputs
            loss: Computed loss
            
        Returns:
            Dictionary of computed metrics
        """
        pass

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        epoch_metrics = {}
        num_batches = 0

        # Update callback state
        self.callback_manager.update_state(
            epoch=self.current_epoch,
            step=self.current_step,
            global_step=self.current_step
        )

        # Update hook state
        if self.hook_manager is not None:
            self.hook_manager.update_state(
                epoch=self.current_epoch,
                step=self.current_step,
                global_step=self.current_step
            )

        # Call epoch start callbacks
        self.callback_manager.call_all('on_epoch_start', self)

        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {self.current_epoch + 1}",
            disable=not is_rank_zero()
        )

        for batch_idx, batch in enumerate(progress_bar):
            # Call step start callbacks
            self.callback_manager.call_all('on_step_start', self)

            # Move batch to device
            batch = {k: v.to(self.config.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # Forward pass
            with torch.autocast(device_type=self.config.device, enabled=self.config.use_autocast):
                outputs = self.model(**batch)
                loss = self.compute_loss(batch, outputs)

            # Backward pass
            if self.config.grad_scaler:
                from ..utils.helper import get_grad_scaler
                scaler = get_grad_scaler(self.config.grad_scaler, self.config.device)
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                if self.config.grad_scaler:
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.current_step += 1

                # Update learning rate
                if self.scheduler is not None:
                    self.scheduler.step()

            # Compute metrics
            batch_metrics = self.compute_metrics(batch, outputs, loss)
            
            # Accumulate metrics
            for key, value in batch_metrics.items():
                if key not in epoch_metrics:
                    epoch_metrics[key] = 0.0
                epoch_metrics[key] += value

            epoch_loss += loss.item()
            num_batches += 1

            # Update callback state
            self.callback_manager.update_state(
                train_loss=loss.item(),
                train_metrics=batch_metrics,
                global_step=self.current_step
            )

            # Update hook state
            if self.hook_manager is not None:
                self.hook_manager.update_state(
                    train_loss=loss.item(),
                    train_metrics=batch_metrics,
                    global_step=self.current_step
                )

            # Call step end callbacks
            self.callback_manager.call_all('on_step_end', self)

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })

            # Check if training should stop
            if self.callback_manager.should_stop():
                logger.log_rank_zero("Training stopped by callback")
                break

            # Check for max steps
            if self.config.max_train_steps > 0 and self.current_step >= self.config.max_train_steps:
                break

        # Average metrics
        epoch_metrics = {k: v / num_batches for k, v in epoch_metrics.items()}
        epoch_metrics['loss'] = epoch_loss / num_batches

        # Update callback state with final epoch metrics
        self.callback_manager.update_state(
            train_loss=epoch_metrics['loss'],
            train_metrics=epoch_metrics
        )

        # Call epoch end callbacks
        self.callback_manager.call_all('on_epoch_end', self)

        return epoch_metrics

    def evaluate(self) -> Dict[str, float]:
        """Evaluate the model."""
        if self.eval_dataloader is None:
            return {}

        # Call validation start callbacks
        self.callback_manager.call_all('on_validation_start', self)

        self.model.eval()
        eval_loss = 0.0
        eval_metrics = {}
        num_batches = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.eval_dataloader):
                # Move batch to device
                batch = {k: v.to(self.config.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                # Forward pass
                with torch.autocast(device_type=self.config.device, enabled=self.config.use_autocast):
                    outputs = self.model(**batch)
                    loss = self.compute_loss(batch, outputs)

                # Compute metrics
                batch_metrics = self.compute_metrics(batch, outputs, loss)
                
                # Accumulate metrics
                for key, value in batch_metrics.items():
                    if key not in eval_metrics:
                        eval_metrics[key] = 0.0
                    eval_metrics[key] += value

                eval_loss += loss.item()
                num_batches += 1

                # Check for max eval steps
                if self.config.max_eval_steps > 0 and batch_idx >= self.config.max_eval_steps:
                    break

        # Average metrics
        eval_metrics = {k: v / num_batches for k, v in eval_metrics.items()}
        eval_metrics['loss'] = eval_loss / num_batches

        # Update callback state
        self.callback_manager.update_state(
            val_loss=eval_metrics['loss'],
            val_metrics=eval_metrics,
            best_val_loss=min(self.best_eval_loss, eval_metrics['loss'])
        )

        # Call validation end callbacks
        self.callback_manager.call_all('on_validation_end', self)

        return eval_metrics

    def save_checkpoint(self, is_best: bool = False) -> None:
        """Save model checkpoint."""
        if not is_rank_zero() or not self.config.save_model:
            return

        checkpoint_dir = Path(self.config.output_dir) / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)

        # Save current checkpoint
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{self.current_epoch}_step_{self.current_step}.pt"

        checkpoint = {
            'epoch': self.current_epoch,
            'step': self.current_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_eval_loss': self.best_eval_loss,
            'training_history': self.training_history,
            'config': self.config.to_dict()
        }

        torch.save(checkpoint, checkpoint_path)

        # Save best checkpoint
        if is_best:
            best_path = checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)

    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = "") -> None:
        """Log metrics to tensorboard and console."""
        if not is_rank_zero():
            return

        # Log to tensorboard
        if self.tensorboard_writer:
            for key, value in metrics.items():
                self.tensorboard_writer.add_scalar(f"{prefix}{key}", value, step)

        # Log to console
        metric_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        logger.log_rank_zero(f"{prefix} - {metric_str}")

    def check_convergence(self) -> bool:
        """Check if training has converged."""
        if len(self.training_history['train_loss']) < self.config.convergence_counter:
            return False

        recent_losses = self.training_history['train_loss'][-self.config.convergence_counter:]
        return all(loss <= self.config.convergence_loss for loss in recent_losses)

    def train(self) -> Dict[str, Any]:
        """Main training loop."""
        logger.log_rank_zero("Starting training...")

        # Setup components
        self.load_model_and_tokenizer()
        self.setup_optimizer_and_scheduler()
        self.setup_loss_function()
        self.setup_dataloaders()
        self.setup_distributed_model()

        # Call training start callbacks
        self.callback_manager.call_all('on_train_start', self)

        # Training loop
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch

            # Train epoch
            train_metrics = self.train_epoch()
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['train_metrics'].append(train_metrics)

            # Log training metrics
            self.log_metrics(train_metrics, self.current_step, "Train ")

            # Evaluate
            if self.config.run_validation and (epoch + 1) % self.config.validation_steps == 0:
                eval_metrics = self.evaluate()
                self.training_history['eval_loss'].append(eval_metrics['loss'])
                self.training_history['eval_metrics'].append(eval_metrics)

                # Log evaluation metrics
                self.log_metrics(eval_metrics, self.current_step, "Eval ")

                # Check if this is the best model
                is_best = eval_metrics['loss'] < self.best_eval_loss
                if is_best:
                    self.best_eval_loss = eval_metrics['loss']

                # Save checkpoint (now handled by callbacks)
                if self.callback_manager.should_save():
                    self.save_checkpoint(is_best=is_best)

            # Save intermediate checkpoint (now handled by callbacks)
            if self.config.intermediate_step_save > 0 and self.current_step % self.config.intermediate_step_save == 0:
                self.save_checkpoint()

            # Check if training should stop (now handled by callbacks)
            if self.callback_manager.should_stop():
                logger.log_rank_zero("Training stopped by callback.")
                break

            # Check for convergence (legacy check)
            if self.check_convergence():
                logger.log_rank_zero("Training converged. Stopping early.")
                break

        # Save final checkpoint
        self.save_checkpoint()

        # Call training end callbacks
        self.callback_manager.call_all('on_train_end', self)

        # Cleanup hooks
        if self.hook_manager is not None:
            self.hook_manager.unregister_all()

        # Cleanup
        if self.config.enable_ddp:
            dist.destroy_process_group()

        if self.tensorboard_writer:
            self.tensorboard_writer.close()

        return {
            'best_eval_loss': self.best_eval_loss,
            'training_history': self.training_history,
            'final_epoch': self.current_epoch,
            'final_step': self.current_step
        } 