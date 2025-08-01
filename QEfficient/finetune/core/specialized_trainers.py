"""
Specialized trainers for different training methods.
Provides SFTTrainer, DPOTrainer, and KDTrainer classes.
"""

import logging
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_trainer import BaseTrainer
from .config_manager import ConfigManager

logger = logging.getLogger(__name__)


class SFTTrainer(BaseTrainer):
    """
    Supervised Fine-Tuning (SFT) trainer for language models.
    Uses standard cross-entropy loss for next token prediction.
    """

    def compute_loss(self, batch: Dict[str, torch.Tensor], outputs: Any) -> torch.Tensor:
        """
        Compute SFT loss using cross-entropy.
        
        Args:
            batch: Input batch containing input_ids, attention_mask, labels
            outputs: Model outputs containing logits
            
        Returns:
            Computed loss tensor
        """
        # For SFT, we use the standard language modeling loss
        if hasattr(outputs, 'loss') and outputs.loss is not None:
            return outputs.loss
        
        # If model doesn't compute loss internally, compute it manually
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        labels = batch.get('labels')
        
        if labels is None:
            raise ValueError("Labels are required for SFT training")
        
        # Shift logits and labels for next token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        # Compute cross-entropy loss
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return loss

    def compute_metrics(self, batch: Dict[str, torch.Tensor], outputs: Any, loss: torch.Tensor) -> Dict[str, float]:
        """
        Compute SFT-specific metrics.
        
        Args:
            batch: Input batch
            outputs: Model outputs
            loss: Computed loss
            
        Returns:
            Dictionary of computed metrics
        """
        metrics = {'loss': loss.item()}
        
        # Compute perplexity
        metrics['perplexity'] = torch.exp(loss).item()
        
        # Compute accuracy if labels are available
        if 'labels' in batch:
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            labels = batch['labels']
            
            # Shift for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Compute accuracy
            predictions = torch.argmax(shift_logits, dim=-1)
            correct = (predictions == shift_labels).float()
            accuracy = correct.mean().item()
            metrics['accuracy'] = accuracy
        
        return metrics


class DPOTrainer(BaseTrainer):
    """
    Direct Preference Optimization (DPO) trainer.
    Trains models to align with human preferences using preference data.
    """

    def __init__(self, config: ConfigManager):
        """Initialize DPO trainer with additional DPO-specific configuration."""
        super().__init__(config)
        self.beta = getattr(config, 'dpo_beta', 0.1)  # DPO temperature parameter
        
    def compute_loss(self, batch: Dict[str, torch.Tensor], outputs: Any) -> torch.Tensor:
        """
        Compute DPO loss using preference data.
        
        Args:
            batch: Input batch containing chosen and rejected responses
            outputs: Model outputs for both chosen and rejected sequences
            
        Returns:
            Computed DPO loss tensor
        """
        # DPO requires pairs of chosen and rejected responses
        chosen_ids = batch.get('chosen_input_ids')
        rejected_ids = batch.get('rejected_input_ids')
        
        if chosen_ids is None or rejected_ids is None:
            raise ValueError("DPO training requires both chosen and rejected input IDs")
        
        # Get logits for chosen and rejected sequences
        chosen_logits = outputs.chosen_logits if hasattr(outputs, 'chosen_logits') else outputs.logits
        rejected_logits = outputs.rejected_logits if hasattr(outputs, 'rejected_logits') else outputs.logits
        
        # Compute log probabilities
        chosen_log_probs = self._get_log_probs(chosen_logits, chosen_ids)
        rejected_log_probs = self._get_log_probs(rejected_logits, rejected_ids)
        
        # Compute DPO loss
        losses = -F.logsigmoid(self.beta * (chosen_log_probs - rejected_log_probs))
        loss = losses.mean()
        
        return loss
    
    def _get_log_probs(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute log probabilities for given logits and labels."""
        log_probs = F.log_softmax(logits, dim=-1)
        log_probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        return log_probs.sum(dim=-1)

    def compute_metrics(self, batch: Dict[str, torch.Tensor], outputs: Any, loss: torch.Tensor) -> Dict[str, float]:
        """
        Compute DPO-specific metrics.
        
        Args:
            batch: Input batch
            outputs: Model outputs
            loss: Computed loss
            
        Returns:
            Dictionary of computed metrics
        """
        metrics = {'loss': loss.item()}
        
        # Compute preference accuracy
        if 'chosen_input_ids' in batch and 'rejected_input_ids' in batch:
            chosen_logits = outputs.chosen_logits if hasattr(outputs, 'chosen_logits') else outputs.logits
            rejected_logits = outputs.rejected_logits if hasattr(outputs, 'rejected_logits') else outputs.logits
            
            chosen_log_probs = self._get_log_probs(chosen_logits, batch['chosen_input_ids'])
            rejected_log_probs = self._get_log_probs(rejected_logits, batch['rejected_input_ids'])
            
            # Preference accuracy: percentage of times chosen is preferred over rejected
            preference_accuracy = (chosen_log_probs > rejected_log_probs).float().mean().item()
            metrics['preference_accuracy'] = preference_accuracy
            
            # Log probability difference
            log_prob_diff = (chosen_log_probs - rejected_log_probs).mean().item()
            metrics['log_prob_diff'] = log_prob_diff
        
        return metrics


class KDTrainer(BaseTrainer):
    """
    Knowledge Distillation (KD) trainer.
    Trains a student model to mimic a teacher model's behavior.
    """

    def __init__(self, config: ConfigManager):
        """Initialize KD trainer with teacher model."""
        super().__init__(config)
        self.teacher_model = None
        self.temperature = getattr(config, 'kd_temperature', 4.0)
        self.alpha = getattr(config, 'kd_alpha', 0.7)  # Weight for distillation loss
        
    def setup_teacher_model(self) -> None:
        """Setup the teacher model for knowledge distillation."""
        teacher_config = getattr(self.config, 'teacher_model', {})
        if not teacher_config:
            raise ValueError("Teacher model configuration is required for KD training")
        
        # Create teacher model using the same factory
        from .models import ModelFactory
        self.teacher_model = ModelFactory.create_model(teacher_config)
        
        # Load teacher model weights if specified
        teacher_checkpoint = teacher_config.get('checkpoint_path')
        if teacher_checkpoint:
            checkpoint = torch.load(teacher_checkpoint, map_location='cpu')
            self.teacher_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Set teacher to evaluation mode and move to device
        self.teacher_model.eval()
        self.teacher_model.to(self.config.device)
        
        # Freeze teacher parameters
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        logger.log_rank_zero(f"Teacher model loaded: {teacher_config.get('name', 'Unknown')}")

    def load_model_and_tokenizer(self) -> None:
        """Load student model, tokenizer, and teacher model."""
        # Load student model and tokenizer
        super().load_model_and_tokenizer()
        
        # Setup teacher model
        self.setup_teacher_model()

    def compute_loss(self, batch: Dict[str, torch.Tensor], outputs: Any) -> torch.Tensor:
        """
        Compute KD loss combining distillation and task-specific loss.
        
        Args:
            batch: Input batch
            outputs: Student model outputs
            
        Returns:
            Computed KD loss tensor
        """
        # Get student logits
        student_logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        # Get teacher logits
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**batch)
            teacher_logits = teacher_outputs.logits if hasattr(teacher_outputs, 'logits') else teacher_outputs
        
        # Compute distillation loss (KL divergence)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        distillation_loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean') * (self.temperature ** 2)
        
        # Compute task-specific loss (e.g., cross-entropy for language modeling)
        if 'labels' in batch:
            labels = batch['labels']
            shift_logits = student_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            task_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)), 
                shift_labels.view(-1)
            )
        else:
            task_loss = torch.tensor(0.0, device=student_logits.device)
        
        # Combine losses
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * task_loss
        
        return total_loss

    def compute_metrics(self, batch: Dict[str, torch.Tensor], outputs: Any, loss: torch.Tensor) -> Dict[str, float]:
        """
        Compute KD-specific metrics.
        
        Args:
            batch: Input batch
            outputs: Student model outputs
            loss: Computed loss
            
        Returns:
            Dictionary of computed metrics
        """
        metrics = {'loss': loss.item()}
        
        # Get student and teacher logits
        student_logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**batch)
            teacher_logits = teacher_outputs.logits if hasattr(teacher_outputs, 'logits') else teacher_outputs
        
        # Compute KL divergence between student and teacher
        student_probs = F.softmax(student_logits, dim=-1)
        teacher_probs = F.softmax(teacher_logits, dim=-1)
        kl_div = F.kl_div(
            F.log_softmax(student_logits, dim=-1), 
            teacher_probs, 
            reduction='batchmean'
        ).item()
        metrics['kl_divergence'] = kl_div
        
        # Compute perplexity for student
        if 'labels' in batch:
            labels = batch['labels']
            shift_logits = student_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            task_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)), 
                shift_labels.view(-1)
            )
            metrics['perplexity'] = torch.exp(task_loss).item()
        
        return metrics


class TrainerFactory:
    """
    Factory for creating trainer instances based on training method.
    """
    
    @staticmethod
    def create_trainer(config: ConfigManager) -> BaseTrainer:
        """
        Create a trainer instance based on configuration.
        
        Args:
            config: Configuration manager instance
            
        Returns:
            BaseTrainer instance
        """
        training_method = getattr(config, 'training_method', 'sft')
        
        if training_method == 'sft':
            return SFTTrainer(config)
        elif training_method == 'dpo':
            return DPOTrainer(config)
        elif training_method == 'kd':
            return KDTrainer(config)
        else:
            raise ValueError(f"Unknown training method: {training_method}. "
                           f"Supported methods: 'sft', 'dpo', 'kd'") 