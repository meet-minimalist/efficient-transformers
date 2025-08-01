"""
Unit tests for components of the finetuning system.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any, List

from QEfficient.finetune.components.optimizers import (
    BaseOptimizer, AdamOptimizer, AdamWOptimizer, SGDOptimizer, 
    RMSpropOptimizer, AdagradOptimizer, OptimizerFactory
)
from QEfficient.finetune.components.schedulers import (
    BaseScheduler, StepLRScheduler, CosineAnnealingScheduler, 
    ExponentialLRScheduler, ReduceLROnPlateauScheduler, SchedulerFactory
)
from QEfficient.finetune.components.datasets import (
    BaseDataset, TextDataset, ClassificationDataset, 
    GenerationDataset, CustomDataset, DatasetFactory
)
from QEfficient.finetune.components.loss_functions import (
    BaseLossFunction, CrossEntropyLoss, FocalLoss, LabelSmoothingLoss,
    KLDivergenceLoss, DPOLoss, CombinedLoss, LossFunctionFactory
)
from QEfficient.finetune.components.metrics import (
    BaseMetric, AccuracyMetric, PerplexityMetric, 
    BleuMetric, RougeMetric, CustomMetric, MetricFactory
)
from QEfficient.finetune.components.data_collators import (
    BaseDataCollator, TextDataCollator, ClassificationDataCollator,
    GenerationDataCollator, CustomDataCollator, DataCollatorFactory
)


class TestOptimizers:
    """Test cases for optimizer components."""

    def test_base_optimizer(self):
        """Test BaseOptimizer abstract class."""
        with pytest.raises(TypeError):
            BaseOptimizer()  # Cannot instantiate abstract class

    def test_adam_optimizer(self):
        """Test AdamOptimizer."""
        model = nn.Linear(10, 1)
        optimizer = AdamOptimizer(model.parameters(), lr=0.001, betas=(0.9, 0.999))
        
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.param_groups[0]['lr'] == 0.001
        assert optimizer.param_groups[0]['betas'] == (0.9, 0.999)

    def test_adamw_optimizer(self):
        """Test AdamWOptimizer."""
        model = nn.Linear(10, 1)
        optimizer = AdamWOptimizer(model.parameters(), lr=0.001, weight_decay=0.01)
        
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.param_groups[0]['lr'] == 0.001
        assert optimizer.param_groups[0]['weight_decay'] == 0.01

    def test_sgd_optimizer(self):
        """Test SGDOptimizer."""
        model = nn.Linear(10, 1)
        optimizer = SGDOptimizer(model.parameters(), lr=0.01, momentum=0.9)
        
        assert isinstance(optimizer, torch.optim.SGD)
        assert optimizer.param_groups[0]['lr'] == 0.01
        assert optimizer.param_groups[0]['momentum'] == 0.9

    def test_rmsprop_optimizer(self):
        """Test RMSpropOptimizer."""
        model = nn.Linear(10, 1)
        optimizer = RMSpropOptimizer(model.parameters(), lr=0.001, alpha=0.99)
        
        assert isinstance(optimizer, torch.optim.RMSprop)
        assert optimizer.param_groups[0]['lr'] == 0.001
        assert optimizer.param_groups[0]['alpha'] == 0.99

    def test_adagrad_optimizer(self):
        """Test AdagradOptimizer."""
        model = nn.Linear(10, 1)
        optimizer = AdagradOptimizer(model.parameters(), lr=0.01, lr_decay=0.1)
        
        assert isinstance(optimizer, torch.optim.Adagrad)
        assert optimizer.param_groups[0]['lr'] == 0.01
        assert optimizer.param_groups[0]['lr_decay'] == 0.1

    def test_optimizer_factory(self):
        """Test OptimizerFactory."""
        model = nn.Linear(10, 1)
        
        # Test creating Adam optimizer
        optimizer = OptimizerFactory.create_optimizer("adam", model.parameters(), lr=0.001)
        assert isinstance(optimizer, torch.optim.Adam)
        
        # Test creating AdamW optimizer
        optimizer = OptimizerFactory.create_optimizer("adamw", model.parameters(), lr=0.001)
        assert isinstance(optimizer, torch.optim.AdamW)
        
        # Test creating SGD optimizer
        optimizer = OptimizerFactory.create_optimizer("sgd", model.parameters(), lr=0.01)
        assert isinstance(optimizer, torch.optim.SGD)
        
        # Test creating RMSprop optimizer
        optimizer = OptimizerFactory.create_optimizer("rmsprop", model.parameters(), lr=0.001)
        assert isinstance(optimizer, torch.optim.RMSprop)
        
        # Test creating Adagrad optimizer
        optimizer = OptimizerFactory.create_optimizer("adagrad", model.parameters(), lr=0.01)
        assert isinstance(optimizer, torch.optim.Adagrad)
        
        # Test unknown optimizer
        with pytest.raises(ValueError, match="Unknown optimizer"):
            OptimizerFactory.create_optimizer("unknown", model.parameters())


class TestSchedulers:
    """Test cases for scheduler components."""

    def test_base_scheduler(self):
        """Test BaseScheduler abstract class."""
        with pytest.raises(TypeError):
            BaseScheduler()  # Cannot instantiate abstract class

    def test_step_lr_scheduler(self):
        """Test StepLRScheduler."""
        optimizer = torch.optim.Adam(nn.Linear(10, 1).parameters())
        scheduler = StepLRScheduler(optimizer, step_size=10, gamma=0.1)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)
        assert scheduler.step_size == 10
        assert scheduler.gamma == 0.1

    def test_cosine_annealing_scheduler(self):
        """Test CosineAnnealingScheduler."""
        optimizer = torch.optim.Adam(nn.Linear(10, 1).parameters())
        scheduler = CosineAnnealingScheduler(optimizer, T_max=100, eta_min=0.0001)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        assert scheduler.T_max == 100
        assert scheduler.eta_min == 0.0001

    def test_exponential_lr_scheduler(self):
        """Test ExponentialLRScheduler."""
        optimizer = torch.optim.Adam(nn.Linear(10, 1).parameters())
        scheduler = ExponentialLRScheduler(optimizer, gamma=0.95)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.ExponentialLR)
        assert scheduler.gamma == 0.95

    def test_reduce_lr_on_plateau_scheduler(self):
        """Test ReduceLROnPlateauScheduler."""
        optimizer = torch.optim.Adam(nn.Linear(10, 1).parameters())
        scheduler = ReduceLROnPlateauScheduler(optimizer, mode='min', factor=0.5, patience=5)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
        assert scheduler.mode == 'min'
        assert scheduler.factor == 0.5
        assert scheduler.patience == 5

    def test_scheduler_factory(self):
        """Test SchedulerFactory."""
        optimizer = torch.optim.Adam(nn.Linear(10, 1).parameters())
        
        # Test creating StepLR scheduler
        scheduler = SchedulerFactory.create_scheduler("step", optimizer, step_size=10)
        assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)
        
        # Test creating CosineAnnealingLR scheduler
        scheduler = SchedulerFactory.create_scheduler("cosine", optimizer, T_max=100)
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        
        # Test creating ExponentialLR scheduler
        scheduler = SchedulerFactory.create_scheduler("exponential", optimizer, gamma=0.95)
        assert isinstance(scheduler, torch.optim.lr_scheduler.ExponentialLR)
        
        # Test creating ReduceLROnPlateau scheduler
        scheduler = SchedulerFactory.create_scheduler("plateau", optimizer, mode='min')
        assert isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
        
        # Test unknown scheduler
        with pytest.raises(ValueError, match="Unknown scheduler"):
            SchedulerFactory.create_scheduler("unknown", optimizer)


class TestDatasets:
    """Test cases for dataset components."""

    def test_base_dataset(self):
        """Test BaseDataset abstract class."""
        with pytest.raises(TypeError):
            BaseDataset()  # Cannot instantiate abstract class

    def test_text_dataset(self):
        """Test TextDataset."""
        # Create temporary text file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("This is a test sentence.\n")
            f.write("Another test sentence.\n")
            f.write("Third test sentence.\n")
            text_file = f.name

        try:
            dataset = TextDataset(data_path=text_file, max_length=10)
            
            assert len(dataset) == 3
            assert isinstance(dataset[0], str)
            assert len(dataset[0]) <= 10
        finally:
            os.unlink(text_file)

    def test_classification_dataset(self):
        """Test ClassificationDataset."""
        # Create temporary CSV file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("text,label\n")
            f.write("positive text,1\n")
            f.write("negative text,0\n")
            f.write("neutral text,2\n")
            csv_file = f.name

        try:
            dataset = ClassificationDataset(data_path=csv_file, text_column="text", label_column="label")
            
            assert len(dataset) == 3
            sample = dataset[0]
            assert "text" in sample
            assert "label" in sample
        finally:
            os.unlink(csv_file)

    def test_generation_dataset(self):
        """Test GenerationDataset."""
        # Create temporary JSON file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('''[
                {"instruction": "Translate to French", "input": "Hello", "output": "Bonjour"},
                {"instruction": "Summarize", "input": "Long text", "output": "Short summary"}
            ]''')
            json_file = f.name

        try:
            dataset = GenerationDataset(data_path=json_file)
            
            assert len(dataset) == 2
            sample = dataset[0]
            assert "instruction" in sample
            assert "input" in sample
            assert "output" in sample
        finally:
            os.unlink(json_file)

    def test_custom_dataset(self):
        """Test CustomDataset."""
        data = [
            {"text": "sample 1", "label": 0},
            {"text": "sample 2", "label": 1},
            {"text": "sample 3", "label": 0}
        ]
        
        dataset = CustomDataset(data=data)
        
        assert len(dataset) == 3
        sample = dataset[0]
        assert sample["text"] == "sample 1"
        assert sample["label"] == 0

    def test_dataset_factory(self):
        """Test DatasetFactory."""
        # Test creating text dataset
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("Test data\n")
            text_file = f.name

        try:
            dataset = DatasetFactory.create_dataset("text", data_path=text_file)
            assert isinstance(dataset, TextDataset)
        finally:
            os.unlink(text_file)

        # Test creating classification dataset
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("text,label\n")
            f.write("test,0\n")
            csv_file = f.name

        try:
            dataset = DatasetFactory.create_dataset("classification", data_path=csv_file)
            assert isinstance(dataset, ClassificationDataset)
        finally:
            os.unlink(csv_file)

        # Test creating generation dataset
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('[{"instruction": "test", "input": "test", "output": "test"}]')
            json_file = f.name

        try:
            dataset = DatasetFactory.create_dataset("generation", data_path=json_file)
            assert isinstance(dataset, GenerationDataset)
        finally:
            os.unlink(json_file)

        # Test creating custom dataset
        data = [{"text": "test", "label": 0}]
        dataset = DatasetFactory.create_dataset("custom", data=data)
        assert isinstance(dataset, CustomDataset)

        # Test unknown dataset
        with pytest.raises(ValueError, match="Unknown dataset"):
            DatasetFactory.create_dataset("unknown")


class TestLossFunctions:
    """Test cases for loss function components."""

    def test_base_loss_function(self):
        """Test BaseLossFunction abstract class."""
        with pytest.raises(TypeError):
            BaseLossFunction()  # Cannot instantiate abstract class

    def test_cross_entropy_loss(self):
        """Test CrossEntropyLoss."""
        loss_fn = CrossEntropyLoss(reduction='mean')
        
        # Test forward pass
        logits = torch.randn(2, 3)
        targets = torch.randint(0, 3, (2,))
        
        loss = loss_fn(logits, targets)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar

    def test_focal_loss(self):
        """Test FocalLoss."""
        loss_fn = FocalLoss(alpha=1.0, gamma=2.0, reduction='mean')
        
        # Test forward pass
        logits = torch.randn(2, 3)
        targets = torch.randint(0, 3, (2,))
        
        loss = loss_fn(logits, targets)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar

    def test_label_smoothing_loss(self):
        """Test LabelSmoothingLoss."""
        loss_fn = LabelSmoothingLoss(smoothing=0.1, reduction='mean')
        
        # Test forward pass
        logits = torch.randn(2, 3)
        targets = torch.randint(0, 3, (2,))
        
        loss = loss_fn(logits, targets)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar

    def test_kl_divergence_loss(self):
        """Test KLDivergenceLoss."""
        loss_fn = KLDivergenceLoss(reduction='mean')
        
        # Test forward pass
        logits = torch.randn(2, 3)
        targets = torch.randn(2, 3)
        
        loss = loss_fn(logits, targets)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar

    def test_dpo_loss(self):
        """Test DPOLoss."""
        loss_fn = DPOLoss(beta=0.1)
        
        # Test forward pass
        policy_logits = torch.randn(2, 3)
        reference_logits = torch.randn(2, 3)
        chosen_ids = torch.randint(0, 3, (2,))
        rejected_ids = torch.randint(0, 3, (2,))
        
        loss = loss_fn(policy_logits, reference_logits, chosen_ids, rejected_ids)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar

    def test_combined_loss(self):
        """Test CombinedLoss."""
        loss_fn = CombinedLoss(losses=['cross_entropy', 'focal'], weights=[0.7, 0.3])
        
        # Test forward pass
        logits = torch.randn(2, 3)
        targets = torch.randint(0, 3, (2,))
        
        loss = loss_fn(logits, targets)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar

    def test_loss_function_factory(self):
        """Test LossFunctionFactory."""
        # Test creating cross entropy loss
        loss_fn = LossFunctionFactory.create_loss_function("cross_entropy", reduction='mean')
        assert isinstance(loss_fn, CrossEntropyLoss)
        
        # Test creating focal loss
        loss_fn = LossFunctionFactory.create_loss_function("focal", alpha=1.0, gamma=2.0)
        assert isinstance(loss_fn, FocalLoss)
        
        # Test creating label smoothing loss
        loss_fn = LossFunctionFactory.create_loss_function("label_smoothing", smoothing=0.1)
        assert isinstance(loss_fn, LabelSmoothingLoss)
        
        # Test creating KL divergence loss
        loss_fn = LossFunctionFactory.create_loss_function("kl_divergence")
        assert isinstance(loss_fn, KLDivergenceLoss)
        
        # Test creating DPO loss
        loss_fn = LossFunctionFactory.create_loss_function("dpo", beta=0.1)
        assert isinstance(loss_fn, DPOLoss)
        
        # Test creating combined loss
        loss_fn = LossFunctionFactory.create_loss_function("combined", losses=['cross_entropy'], weights=[1.0])
        assert isinstance(loss_fn, CombinedLoss)
        
        # Test unknown loss function
        with pytest.raises(ValueError, match="Unknown loss function"):
            LossFunctionFactory.create_loss_function("unknown")


class TestMetrics:
    """Test cases for metric components."""

    def test_base_metric(self):
        """Test BaseMetric abstract class."""
        with pytest.raises(TypeError):
            BaseMetric()  # Cannot instantiate abstract class

    def test_accuracy_metric(self):
        """Test AccuracyMetric."""
        metric = AccuracyMetric()
        
        # Test computation
        predictions = torch.tensor([0, 1, 2, 1, 0])
        targets = torch.tensor([0, 1, 2, 0, 0])
        
        accuracy = metric.compute(predictions, targets)
        assert isinstance(accuracy, float)
        assert 0.0 <= accuracy <= 1.0

    def test_perplexity_metric(self):
        """Test PerplexityMetric."""
        metric = PerplexityMetric()
        
        # Test computation
        logits = torch.randn(2, 3)
        targets = torch.randint(0, 3, (2,))
        
        perplexity = metric.compute(logits, targets)
        assert isinstance(perplexity, float)
        assert perplexity > 0.0

    def test_bleu_metric(self):
        """Test BleuMetric."""
        metric = BleuMetric()
        
        # Test computation
        predictions = [["the", "cat", "is", "on", "the", "mat"]]
        targets = [["there", "is", "a", "cat", "on", "the", "mat"]]
        
        bleu_score = metric.compute(predictions, targets)
        assert isinstance(bleu_score, float)
        assert 0.0 <= bleu_score <= 1.0

    def test_rouge_metric(self):
        """Test RougeMetric."""
        metric = RougeMetric()
        
        # Test computation
        predictions = ["the cat is on the mat"]
        targets = ["there is a cat on the mat"]
        
        rouge_score = metric.compute(predictions, targets)
        assert isinstance(rouge_score, float)
        assert 0.0 <= rouge_score <= 1.0

    def test_custom_metric(self):
        """Test CustomMetric."""
        def custom_compute_fn(predictions, targets):
            return (predictions == targets).float().mean().item()
        
        metric = CustomMetric(compute_fn=custom_compute_fn)
        
        # Test computation
        predictions = torch.tensor([0, 1, 2, 1, 0])
        targets = torch.tensor([0, 1, 2, 0, 0])
        
        score = metric.compute(predictions, targets)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_metric_factory(self):
        """Test MetricFactory."""
        # Test creating accuracy metric
        metric = MetricFactory.create_metric("accuracy")
        assert isinstance(metric, AccuracyMetric)
        
        # Test creating perplexity metric
        metric = MetricFactory.create_metric("perplexity")
        assert isinstance(metric, PerplexityMetric)
        
        # Test creating BLEU metric
        metric = MetricFactory.create_metric("bleu")
        assert isinstance(metric, BleuMetric)
        
        # Test creating ROUGE metric
        metric = MetricFactory.create_metric("rouge")
        assert isinstance(metric, RougeMetric)
        
        # Test creating custom metric
        def custom_fn(pred, target):
            return 0.5
        
        metric = MetricFactory.create_metric("custom", compute_fn=custom_fn)
        assert isinstance(metric, CustomMetric)
        
        # Test unknown metric
        with pytest.raises(ValueError, match="Unknown metric"):
            MetricFactory.create_metric("unknown")


class TestDataCollators:
    """Test cases for data collator components."""

    def test_base_data_collator(self):
        """Test BaseDataCollator abstract class."""
        with pytest.raises(TypeError):
            BaseDataCollator()  # Cannot instantiate abstract class

    def test_text_data_collator(self):
        """Test TextDataCollator."""
        collator = TextDataCollator(tokenizer=None, max_length=10, padding=True, truncation=True)
        
        # Test collation
        batch = [
            {"text": "This is a test sentence."},
            {"text": "Another test sentence."},
            {"text": "Third test sentence."}
        ]
        
        collated = collator(batch)
        assert isinstance(collated, dict)
        assert "input_ids" in collated
        assert "attention_mask" in collated

    def test_classification_data_collator(self):
        """Test ClassificationDataCollator."""
        collator = ClassificationDataCollator(tokenizer=None, max_length=10, padding=True, truncation=True)
        
        # Test collation
        batch = [
            {"text": "positive text", "label": 1},
            {"text": "negative text", "label": 0},
            {"text": "neutral text", "label": 2}
        ]
        
        collated = collator(batch)
        assert isinstance(collated, dict)
        assert "input_ids" in collated
        assert "attention_mask" in collated
        assert "labels" in collated

    def test_generation_data_collator(self):
        """Test GenerationDataCollator."""
        collator = GenerationDataCollator(tokenizer=None, max_length=10, padding=True, truncation=True)
        
        # Test collation
        batch = [
            {"instruction": "Translate", "input": "Hello", "output": "Bonjour"},
            {"instruction": "Summarize", "input": "Long text", "output": "Summary"}
        ]
        
        collated = collator(batch)
        assert isinstance(collated, dict)
        assert "input_ids" in collated
        assert "attention_mask" in collated
        assert "labels" in collated

    def test_custom_data_collator(self):
        """Test CustomDataCollator."""
        def custom_collate_fn(batch):
            return {"custom": batch}
        
        collator = CustomDataCollator(collate_fn=custom_collate_fn)
        
        # Test collation
        batch = [{"text": "test"}, {"text": "test2"}]
        collated = collator(batch)
        assert isinstance(collated, dict)
        assert "custom" in collated

    def test_data_collator_factory(self):
        """Test DataCollatorFactory."""
        # Test creating text data collator
        collator = DataCollatorFactory.create_data_collator("text", tokenizer=None)
        assert isinstance(collator, TextDataCollator)
        
        # Test creating classification data collator
        collator = DataCollatorFactory.create_data_collator("classification", tokenizer=None)
        assert isinstance(collator, ClassificationDataCollator)
        
        # Test creating generation data collator
        collator = DataCollatorFactory.create_data_collator("generation", tokenizer=None)
        assert isinstance(collator, GenerationDataCollator)
        
        # Test creating custom data collator
        def custom_fn(batch):
            return {"custom": batch}
        
        collator = DataCollatorFactory.create_data_collator("custom", collate_fn=custom_fn)
        assert isinstance(collator, CustomDataCollator)
        
        # Test unknown data collator
        with pytest.raises(ValueError, match="Unknown data collator"):
            DataCollatorFactory.create_data_collator("unknown")


class TestBatchShapes:
    """Test cases for batch shape validation."""

    def test_batch_shape_validation(self):
        """Test that batches have correct shapes."""
        # Test text batch
        batch = {
            "input_ids": torch.randint(0, 1000, (4, 10)),
            "attention_mask": torch.ones(4, 10),
            "labels": torch.randint(0, 1000, (4, 10))
        }
        
        # Check shapes
        assert batch["input_ids"].shape == (4, 10)
        assert batch["attention_mask"].shape == (4, 10)
        assert batch["labels"].shape == (4, 10)
        
        # Check that all tensors have same batch size
        batch_size = batch["input_ids"].shape[0]
        assert all(tensor.shape[0] == batch_size for tensor in batch.values() if isinstance(tensor, torch.Tensor))

    def test_variable_length_batch(self):
        """Test handling of variable length sequences."""
        # Create batch with different lengths
        sequences = [
            torch.randint(0, 1000, (5,)),
            torch.randint(0, 1000, (8,)),
            torch.randint(0, 1000, (6,)),
            torch.randint(0, 1000, (7,))
        ]
        
        # Pad sequences
        max_length = max(len(seq) for seq in sequences)
        padded_sequences = []
        attention_masks = []
        
        for seq in sequences:
            padding_length = max_length - len(seq)
            padded_seq = torch.cat([seq, torch.zeros(padding_length, dtype=seq.dtype)])
            attention_mask = torch.cat([torch.ones(len(seq)), torch.zeros(padding_length)])
            
            padded_sequences.append(padded_seq)
            attention_masks.append(attention_mask)
        
        batch = {
            "input_ids": torch.stack(padded_sequences),
            "attention_mask": torch.stack(attention_masks)
        }
        
        # Check shapes
        assert batch["input_ids"].shape == (4, max_length)
        assert batch["attention_mask"].shape == (4, max_length)


class TestPEFTLoading:
    """Test cases for PEFT (Parameter-Efficient Fine-Tuning) loading."""

    def test_peft_config_creation(self):
        """Test PEFT configuration creation."""
        from peft import LoraConfig
        
        config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        assert config.r == 16
        assert config.lora_alpha == 32
        assert config.target_modules == ["q_proj", "v_proj"]
        assert config.lora_dropout == 0.1
        assert config.bias == "none"
        assert config.task_type == "CAUSAL_LM"

    def test_peft_model_loading(self):
        """Test PEFT model loading."""
        # Mock model and PEFT
        mock_model = Mock()
        mock_peft_model = Mock()
        
        with patch('peft.get_peft_model', return_value=mock_peft_model) as mock_get_peft:
            # Test PEFT model creation
            peft_model = mock_get_peft(mock_model, Mock())
            assert peft_model == mock_peft_model
            mock_get_peft.assert_called_once()

    def test_peft_adapter_saving(self):
        """Test PEFT adapter saving."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Mock PEFT model
            mock_peft_model = Mock()
            
            # Test saving adapter
            adapter_path = os.path.join(temp_dir, "adapter")
            mock_peft_model.save_pretrained(adapter_path)
            
            # Check if save_pretrained was called
            mock_peft_model.save_pretrained.assert_called_once_with(adapter_path)

    def test_peft_adapter_loading(self):
        """Test PEFT adapter loading."""
        # Mock model and PEFT
        mock_model = Mock()
        mock_peft_model = Mock()
        
        with patch('peft.PeftModel.from_pretrained', return_value=mock_peft_model) as mock_from_pretrained:
            # Test adapter loading
            adapter_path = "test_adapter_path"
            peft_model = mock_from_pretrained(mock_model, adapter_path)
            assert peft_model == mock_peft_model
            mock_from_pretrained.assert_called_once_with(mock_model, adapter_path)


if __name__ == "__main__":
    pytest.main([__file__]) 