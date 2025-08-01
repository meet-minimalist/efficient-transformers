"""
Basic tests to verify the test infrastructure is working.
"""

import pytest
import torch
import numpy as np


def test_basic_imports():
    """Test that basic imports work."""
    import QEfficient.finetune.core.component_registry
    import QEfficient.finetune.core.config_manager
    import QEfficient.finetune.core.models
    import QEfficient.finetune.core.base_trainer
    import QEfficient.finetune.core.callbacks
    import QEfficient.finetune.core.hooks
    
    assert True, "All imports successful"


def test_pytorch_basic():
    """Test basic PyTorch functionality."""
    # Create a simple tensor
    x = torch.randn(2, 3)
    y = torch.randn(2, 3)
    
    # Basic operations
    z = x + y
    assert z.shape == (2, 3)
    
    # Matrix multiplication
    w = torch.mm(x, y.t())
    assert w.shape == (2, 2)
    
    # Gradient computation
    x.requires_grad_(True)
    loss = x.sum()
    loss.backward()
    assert x.grad is not None


def test_numpy_basic():
    """Test basic NumPy functionality."""
    # Create arrays
    a = np.array([1, 2, 3, 4, 5])
    b = np.array([2, 3, 4, 5, 6])
    
    # Basic operations
    c = a + b
    assert np.array_equal(c, np.array([3, 5, 7, 9, 11]))
    
    # Statistics
    mean_val = np.mean(a)
    assert mean_val == 3.0


def test_pytest_fixtures(component_registry, mock_model, test_dataset):
    """Test that pytest fixtures work."""
    # Test component registry
    assert component_registry is not None
    optimizers = component_registry.list_optimizers()
    assert "adam" in optimizers
    
    # Test mock model
    assert mock_model is not None
    x = torch.randn(2, 10)
    with torch.no_grad():
        output = mock_model(input_ids=x)
    assert "logits" in output
    
    # Test test dataset
    assert test_dataset is not None
    assert len(test_dataset) > 0
    sample = test_dataset[0]
    assert "text" in sample
    assert "label" in sample


def test_mock_components(mock_optimizer, mock_scheduler, mock_loss_function, mock_metric):
    """Test that mock components work."""
    # Test optimizer
    assert mock_optimizer is not None
    assert isinstance(mock_optimizer, torch.optim.Adam)
    
    # Test scheduler
    assert mock_scheduler is not None
    assert isinstance(mock_scheduler, torch.optim.lr_scheduler.StepLR)
    
    # Test loss function
    assert mock_loss_function is not None
    assert isinstance(mock_loss_function, torch.nn.CrossEntropyLoss)
    
    # Test metric
    assert mock_metric is not None


def test_batch_creation(mock_training_batch, mock_eval_batch):
    """Test batch creation."""
    # Test training batch
    assert mock_training_batch is not None
    assert "input_ids" in mock_training_batch
    assert "attention_mask" in mock_training_batch
    assert "labels" in mock_training_batch
    
    # Check shapes
    assert mock_training_batch["input_ids"].shape == (4, 10)
    assert mock_training_batch["attention_mask"].shape == (4, 10)
    assert mock_training_batch["labels"].shape == (4, 10)
    
    # Test eval batch
    assert mock_eval_batch is not None
    assert "input_ids" in mock_eval_batch
    assert "attention_mask" in mock_eval_batch
    assert "labels" in mock_eval_batch


def test_config_validation(test_config):
    """Test configuration validation."""
    assert test_config is not None
    assert "model" in test_config
    assert "training" in test_config
    assert "data" in test_config
    assert "optimizer" in test_config
    assert "scheduler" in test_config
    assert "loss" in test_config


def test_temp_directory(temp_dir):
    """Test temporary directory creation."""
    import os
    assert os.path.exists(temp_dir)
    assert os.path.isdir(temp_dir)


def test_reference_metrics(reference_metrics):
    """Test reference metrics."""
    assert reference_metrics is not None
    assert "train_loss_range" in reference_metrics
    assert "eval_loss_range" in reference_metrics
    assert "accuracy_range" in reference_metrics
    
    # Test ranges
    train_min, train_max = reference_metrics["train_loss_range"]
    assert train_min < train_max
    assert train_min >= 0


def test_test_utilities():
    """Test test utility functions."""
    from conftest import (
        assert_tensor_equal, assert_metric_in_range, 
        assert_loss_decreases, create_mock_batch
    )
    
    # Test tensor equality
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([1.0, 2.0, 3.0])
    assert_tensor_equal(a, b)
    
    # Test metric range
    assert_metric_in_range(0.5, 0.0, 1.0, "accuracy")
    
    # Test loss decrease
    losses = [5.0, 4.5, 4.0, 3.5, 3.0]
    assert_loss_decreases(losses)
    
    # Test batch creation
    batch = create_mock_batch(batch_size=2, seq_length=5)
    assert batch["input_ids"].shape == (2, 5)
    assert batch["attention_mask"].shape == (2, 5)
    assert batch["labels"].shape == (2, 5)


def test_markers():
    """Test that pytest markers work."""
    # This test should be marked as unit and cpu
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test slow marker."""
    import time
    time.sleep(0.1)  # Simulate slow test
    assert True


@pytest.mark.integration
def test_integration_marker():
    """Test integration marker."""
    assert True


def test_environment_setup():
    """Test that environment setup works."""
    # Check that torch seed is set
    torch.manual_seed(42)
    a = torch.randn(2, 2)
    torch.manual_seed(42)
    b = torch.randn(2, 2)
    assert torch.allclose(a, b)


def test_error_handling():
    """Test error handling in tests."""
    with pytest.raises(ValueError):
        raise ValueError("Test error")
    
    with pytest.raises(IndexError):
        lst = [1, 2, 3]
        _ = lst[10]


def test_assertions():
    """Test various assertion types."""
    # Basic assertions
    assert True
    assert 1 + 1 == 2
    assert "hello" in "hello world"
    
    # NumPy assertions
    a = np.array([1, 2, 3])
    b = np.array([1, 2, 3])
    np.testing.assert_array_equal(a, b)
    
    # PyTorch assertions
    x = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([1.0, 2.0, 3.0])
    torch.testing.assert_close(x, y)


if __name__ == "__main__":
    pytest.main([__file__]) 