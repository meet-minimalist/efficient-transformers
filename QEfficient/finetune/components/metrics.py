"""
Metric components for the training system.
"""

import torch
import torch.nn.functional as F
import math
from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod


class BaseMetric(ABC):
    """Base class for all metrics."""
    
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.reset()
        
    @abstractmethod
    def reset(self):
        """Reset metric state."""
        pass
        
    @abstractmethod
    def update(self, outputs, targets):
        """Update metric with new batch."""
        pass
        
    @abstractmethod
    def compute(self):
        """Compute final metric value."""
        pass


class PerplexityMetric(BaseMetric):
    """Perplexity metric for language modeling."""
    
    def reset(self):
        self.total_loss = 0.0
        self.total_tokens = 0
        
    def update(self, outputs, targets):
        """Update perplexity metric."""
        if hasattr(outputs, 'loss'):
            # For models that return loss directly
            loss = outputs.loss
            # Estimate number of tokens (this is approximate)
            if hasattr(outputs, 'logits'):
                batch_size, seq_len, vocab_size = outputs.logits.shape
                num_tokens = batch_size * seq_len
            else:
                num_tokens = 1  # fallback
        else:
            # For models that return logits
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), reduction='sum')
            num_tokens = targets.numel()
            
        self.total_loss += loss.item()
        self.total_tokens += num_tokens
        
    def compute(self):
        """Compute perplexity."""
        if self.total_tokens == 0:
            return float('inf')
        avg_loss = self.total_loss / self.total_tokens
        return math.exp(avg_loss)


class AccuracyMetric(BaseMetric):
    """Accuracy metric for classification tasks."""
    
    def reset(self):
        self.correct = 0
        self.total = 0
        
    def update(self, outputs, targets):
        """Update accuracy metric."""
        if hasattr(outputs, 'logits'):
            logits = outputs.logits
        else:
            logits = outputs
            
        if logits.dim() > 1:
            # For multi-class classification
            predictions = torch.argmax(logits, dim=-1)
        else:
            # For binary classification
            predictions = (logits > 0).long()
            
        self.correct += (predictions == targets).sum().item()
        self.total += targets.numel()
        
    def compute(self):
        """Compute accuracy."""
        if self.total == 0:
            return 0.0
        return self.correct / self.total


class LossMetric(BaseMetric):
    """Loss metric."""
    
    def reset(self):
        self.total_loss = 0.0
        self.num_batches = 0
        
    def update(self, outputs, targets):
        """Update loss metric."""
        if hasattr(outputs, 'loss'):
            loss = outputs.loss
        else:
            # For models that return logits
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            
        self.total_loss += loss.item()
        self.num_batches += 1
        
    def compute(self):
        """Compute average loss."""
        if self.num_batches == 0:
            return float('inf')
        return self.total_loss / self.num_batches


class BLEUMetric(BaseMetric):
    """BLEU score metric for text generation."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            self.sentence_bleu = sentence_bleu
            self.smoothing = SmoothingFunction().method1
        except ImportError:
            raise ImportError("BLEU metric requires nltk. Install with: pip install nltk")
            
    def reset(self):
        self.total_bleu = 0.0
        self.num_samples = 0
        
    def update(self, outputs, targets):
        """Update BLEU metric."""
        # This is a simplified implementation
        # In practice, you'd need to decode the outputs and targets
        # For now, we'll just count the samples
        self.num_samples += 1
        
    def compute(self):
        """Compute BLEU score."""
        if self.num_samples == 0:
            return 0.0
        return self.total_bleu / self.num_samples


class ROUGEMetric(BaseMetric):
    """ROUGE score metric for text generation."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        try:
            from rouge_score import rouge_scorer
            self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        except ImportError:
            raise ImportError("ROUGE metric requires rouge-score. Install with: pip install rouge-score")
            
    def reset(self):
        self.total_rouge1 = 0.0
        self.total_rouge2 = 0.0
        self.total_rougeL = 0.0
        self.num_samples = 0
        
    def update(self, outputs, targets):
        """Update ROUGE metric."""
        # This is a simplified implementation
        # In practice, you'd need to decode the outputs and targets
        # For now, we'll just count the samples
        self.num_samples += 1
        
    def compute(self):
        """Compute ROUGE scores."""
        if self.num_samples == 0:
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        return {
            'rouge1': self.total_rouge1 / self.num_samples,
            'rouge2': self.total_rouge2 / self.num_samples,
            'rougeL': self.total_rougeL / self.num_samples
        }


class F1Metric(BaseMetric):
    """F1 score metric for classification tasks."""
    
    def reset(self):
        self.true_positives = 0
        self.false_positives = 0
        self.false_negatives = 0
        
    def update(self, outputs, targets):
        """Update F1 metric."""
        if hasattr(outputs, 'logits'):
            logits = outputs.logits
        else:
            logits = outputs
            
        if logits.dim() > 1:
            # For multi-class classification
            predictions = torch.argmax(logits, dim=-1)
        else:
            # For binary classification
            predictions = (logits > 0).long()
            
        # Calculate TP, FP, FN for binary classification
        tp = ((predictions == 1) & (targets == 1)).sum().item()
        fp = ((predictions == 1) & (targets == 0)).sum().item()
        fn = ((predictions == 0) & (targets == 1)).sum().item()
        
        self.true_positives += tp
        self.false_positives += fp
        self.false_negatives += fn
        
    def compute(self):
        """Compute F1 score."""
        precision = self.true_positives / (self.true_positives + self.false_positives) if (self.true_positives + self.false_positives) > 0 else 0
        recall = self.true_positives / (self.true_positives + self.false_negatives) if (self.true_positives + self.false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        return f1


# Register metrics with the registry
from ..core.component_registry import registry

registry.register_metric("perplexity", PerplexityMetric)
registry.register_metric("accuracy", AccuracyMetric)
registry.register_metric("loss", LossMetric)
registry.register_metric("bleu", BLEUMetric)
registry.register_metric("rouge", ROUGEMetric)
registry.register_metric("f1", F1Metric) 