"""
Loss function components for the modular training system.
Provides BaseLossFunction abstract class and concrete implementations.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.component_registry import registry

logger = logging.getLogger(__name__)


class BaseLossFunction(ABC, nn.Module):
    """
    Abstract base class for all loss functions in the training system.
    Provides common interface and functionality for different loss types.
    """

    def __init__(self, **kwargs):
        """
        Initialize the loss function.
        
        Args:
            **kwargs: Loss function specific parameters
        """
        super().__init__()
        self.config = kwargs

    @abstractmethod
    def forward(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """
        Compute the loss.
        
        Args:
            outputs: Model outputs
            targets: Target values
            **kwargs: Additional arguments
            
        Returns:
            Computed loss tensor
        """
        pass

    def __call__(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """Call the loss function."""
        return self.forward(outputs, targets, **kwargs)


class CrossEntropyLoss(BaseLossFunction):
    """
    Standard cross-entropy loss for classification tasks.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ignore_index = kwargs.get('ignore_index', -100)
        self.reduction = kwargs.get('reduction', 'mean')
        self.label_smoothing = kwargs.get('label_smoothing', 0.0)
        
        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing
        )

    def forward(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """
        Compute cross-entropy loss.
        
        Args:
            outputs: Model outputs containing logits
            targets: Target labels
            **kwargs: Additional arguments
            
        Returns:
            Computed loss tensor
        """
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        # Handle sequence classification
        if len(logits.shape) == 3:
            # Language modeling: shift logits and targets
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            return self.loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_targets.view(-1))
        else:
            # Standard classification
            return self.loss_fn(logits, targets)


class FocalLoss(BaseLossFunction):
    """
    Focal loss for handling class imbalance.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.alpha = kwargs.get('alpha', 1.0)
        self.gamma = kwargs.get('gamma', 2.0)
        self.ignore_index = kwargs.get('ignore_index', -100)
        self.reduction = kwargs.get('reduction', 'mean')

    def forward(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            outputs: Model outputs containing logits
            targets: Target labels
            **kwargs: Additional arguments
            
        Returns:
            Computed loss tensor
        """
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        # Handle sequence classification
        if len(logits.shape) == 3:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            logits = shift_logits.view(-1, shift_logits.size(-1))
            targets = shift_targets.view(-1)
        
        # Compute focal loss
        ce_loss = F.cross_entropy(logits, targets, reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(BaseLossFunction):
    """
    Label smoothing loss for better generalization.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.smoothing = kwargs.get('smoothing', 0.1)
        self.ignore_index = kwargs.get('ignore_index', -100)

    def forward(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """
        Compute label smoothing loss.
        
        Args:
            outputs: Model outputs containing logits
            targets: Target labels
            **kwargs: Additional arguments
            
        Returns:
            Computed loss tensor
        """
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        # Handle sequence classification
        if len(logits.shape) == 3:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_targets = targets[..., 1:].contiguous()
            logits = shift_logits.view(-1, shift_logits.size(-1))
            targets = shift_targets.view(-1)
        
        # Apply label smoothing
        log_probs = F.log_softmax(logits, dim=-1)
        vocab_size = logits.size(-1)
        
        # Create smoothed targets
        smooth_targets = torch.zeros_like(log_probs)
        smooth_targets.fill_(self.smoothing / (vocab_size - 1))
        smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        # Mask ignored indices
        mask = (targets != self.ignore_index).float()
        loss = -(smooth_targets * log_probs).sum(dim=-1) * mask
        
        return loss.sum() / mask.sum()


class KLDivergenceLoss(BaseLossFunction):
    """
    KL divergence loss for knowledge distillation.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.temperature = kwargs.get('temperature', 4.0)
        self.reduction = kwargs.get('reduction', 'batchmean')

    def forward(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """
        Compute KL divergence loss.
        
        Args:
            outputs: Student model outputs containing logits
            targets: Teacher model outputs containing logits
            **kwargs: Additional arguments
            
        Returns:
            Computed loss tensor
        """
        student_logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        teacher_logits = targets.logits if hasattr(targets, 'logits') else targets
        
        # Apply temperature scaling
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        # Compute KL divergence
        kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction=self.reduction)
        
        return kl_loss * (self.temperature ** 2)


class DPOLoss(BaseLossFunction):
    """
    Direct Preference Optimization loss.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.beta = kwargs.get('beta', 0.1)

    def forward(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """
        Compute DPO loss.
        
        Args:
            outputs: Model outputs containing chosen and rejected logits
            targets: Dictionary containing chosen and rejected input IDs
            **kwargs: Additional arguments
            
        Returns:
            Computed loss tensor
        """
        chosen_logits = outputs.chosen_logits if hasattr(outputs, 'chosen_logits') else outputs.logits
        rejected_logits = outputs.rejected_logits if hasattr(outputs, 'rejected_logits') else outputs.logits
        
        chosen_ids = targets.get('chosen_input_ids')
        rejected_ids = targets.get('rejected_input_ids')
        
        if chosen_ids is None or rejected_ids is None:
            raise ValueError("DPO loss requires both chosen and rejected input IDs")
        
        # Compute log probabilities
        chosen_log_probs = self._get_log_probs(chosen_logits, chosen_ids)
        rejected_log_probs = self._get_log_probs(rejected_logits, rejected_ids)
        
        # Compute DPO loss
        losses = -F.logsigmoid(self.beta * (chosen_log_probs - rejected_log_probs))
        
        return losses.mean()
    
    def _get_log_probs(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute log probabilities for given logits and labels."""
        log_probs = F.log_softmax(logits, dim=-1)
        log_probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        return log_probs.sum(dim=-1)


class CombinedLoss(BaseLossFunction):
    """
    Combined loss function that can combine multiple loss functions.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.losses = kwargs.get('losses', [])
        self.weights = kwargs.get('weights', None)
        
        if self.weights is None:
            self.weights = [1.0] * len(self.losses)
        
        if len(self.weights) != len(self.losses):
            raise ValueError("Number of weights must match number of losses")

    def forward(self, outputs: Any, targets: Any, **kwargs) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            outputs: Model outputs
            targets: Target values
            **kwargs: Additional arguments
            
        Returns:
            Computed combined loss tensor
        """
        total_loss = 0.0
        
        for loss_fn, weight in zip(self.losses, self.weights):
            loss_value = loss_fn(outputs, targets, **kwargs)
            total_loss += weight * loss_value
        
        return total_loss


# Register loss functions with the component registry
registry.register_loss_function("cross_entropy", CrossEntropyLoss)
registry.register_loss_function("focal", FocalLoss)
registry.register_loss_function("label_smoothing", LabelSmoothingLoss)
registry.register_loss_function("kl_divergence", KLDivergenceLoss)
registry.register_loss_function("dpo", DPOLoss)
registry.register_loss_function("combined", CombinedLoss) 