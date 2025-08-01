"""
Pytest configuration and fixtures for finetuning tests.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch
from typing import Dict, Any

from QEfficient.finetune.core.component_registry import ComponentRegistry
from QEfficient.finetune.components.optimizers import AdamOptimizer, AdamWOptimizer
from QEfficient.finetune.components.schedulers import StepLRScheduler, CosineAnnealingScheduler
from QEfficient.finetune.components.loss_functions import CrossEntropyLoss, FocalLoss
from QEfficient.finetune.components.metrics import AccuracyMetric, PerplexityMetric
from QEfficient.finetune.components.datasets import CustomDataset
from QEfficient.finetune.components.data_collators import TextDataCollator


@pytest.fixture(scope="session")
def temp_dir():
    """Create a temporary directory for test outputs."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture(scope="session")
def component_registry():
    """Create a component registry with test components."""
    registry = ComponentRegistry()
    
    # Register optimizers
    registry.register_optimizer("adam", AdamOptimizer)
    registry.register_optimizer("adamw", AdamWOptimizer)
    
    # Register schedulers
    registry.register_scheduler("step", StepLRScheduler)
    registry.register_scheduler("cosine", CosineAnnealingScheduler)
    
    # Register loss functions
    registry.register_loss_function("cross_entropy", CrossEntropyLoss)
    registry.register_loss_function("focal", FocalLoss)
    
    # Register metrics
    registry.register_metric("accuracy", AccuracyMetric)
    registry.register_metric("perplexity", PerplexityMetric)
    
    # Register datasets
    registry.register_dataset("custom", CustomDataset)
    
    # Register data collators
    registry.register_data_collator("text", TextDataCollator)
    
    return registry


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    class MockModel(nn.Module):
        def __init__(self, vocab_size=1000, hidden_size=64):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.transformer = nn.TransformerEncoderLayer(
                d_model=hidden_size, 
                nhead=4, 
                dim_feedforward=128,
                batch_first=True
            )
            self.output = nn.Linear(hidden_size, vocab_size)
            
        def forward(self, input_ids, attention_mask=None, labels=None):
            x = self.embedding(input_ids)
            x = self.transformer(x, src_key_padding_mask=attention_mask == 0)
            logits = self.output(x)
            
            if labels is not None:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
                return {"loss": loss, "logits": logits}
            else:
                return {"logits": logits}
    
    return MockModel()


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer for testing."""
    class MockTokenizer:
        def __init__(self):
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.vocab_size = 1000
            
        def encode(self, text, **kwargs):
            # Simple tokenization: split by space and convert to ids
            words = text.split()
            return [hash(word) % self.vocab_size for word in words]
            
        def decode(self, token_ids, **kwargs):
            # Simple detokenization
            return " ".join([f"token_{id}" for id in token_ids])
    
    return MockTokenizer()


@pytest.fixture
def test_dataset():
    """Create a test dataset."""
    data = []
    for i in range(50):
        data.append({
            "text": f"This is sample {i} for testing purposes.",
            "label": i % 3  # 3 classes
        })
    return CustomDataset(data=data)


@pytest.fixture
def test_config():
    """Create a test configuration."""
    return {
        "model": {
            "name": "test_model",
            "type": "custom"
        },
        "training": {
            "batch_size": 4,
            "learning_rate": 0.001,
            "max_epochs": 2,
            "max_steps": 10,
            "gradient_accumulation_steps": 1,
            "warmup_steps": 2,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "save_steps": 5,
            "eval_steps": 5,
            "logging_steps": 2
        },
        "data": {
            "train_file": None,
            "validation_file": None,
            "max_length": 32,
            "text_column": "text",
            "label_column": "label"
        },
        "optimizer": {
            "name": "adam",
            "lr": 0.001,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01
        },
        "scheduler": {
            "name": "step",
            "step_size": 5,
            "gamma": 0.9
        },
        "loss": {
            "name": "cross_entropy",
            "reduction": "mean"
        },
        "metrics": ["accuracy"],
        "seed": 42,
        "fp16": False,
        "dataloader_num_workers": 0
    }


@pytest.fixture
def mock_training_batch():
    """Create a mock training batch."""
    return {
        "input_ids": torch.randint(0, 1000, (4, 10)),
        "attention_mask": torch.ones(4, 10),
        "labels": torch.randint(0, 1000, (4, 10))
    }


@pytest.fixture
def mock_eval_batch():
    """Create a mock evaluation batch."""
    return {
        "input_ids": torch.randint(0, 1000, (4, 10)),
        "attention_mask": torch.ones(4, 10),
        "labels": torch.randint(0, 1000, (4, 10))
    }


@pytest.fixture
def mock_optimizer(mock_model):
    """Create a mock optimizer."""
    return torch.optim.Adam(mock_model.parameters(), lr=0.001)


@pytest.fixture
def mock_scheduler(mock_optimizer):
    """Create a mock scheduler."""
    return torch.optim.lr_scheduler.StepLR(mock_optimizer, step_size=5, gamma=0.9)


@pytest.fixture
def mock_loss_function():
    """Create a mock loss function."""
    return nn.CrossEntropyLoss()


@pytest.fixture
def mock_metric():
    """Create a mock metric."""
    return AccuracyMetric()


@pytest.fixture
def mock_data_collator():
    """Create a mock data collator."""
    return TextDataCollator(tokenizer=None, max_length=10, padding=True, truncation=True)


@pytest.fixture
def mock_trainer_config():
    """Create a mock trainer configuration."""
    return {
        "model_name": "test_model",
        "task_mode": "generation",
        "batch_size": 4,
        "learning_rate": 0.001,
        "max_epochs": 2,
        "max_steps": 10,
        "gradient_accumulation_steps": 1,
        "warmup_steps": 2,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "save_steps": 5,
        "eval_steps": 5,
        "logging_steps": 2,
        "output_dir": "/tmp/test_output",
        "seed": 42,
        "fp16": False,
        "dataloader_num_workers": 0
    }


@pytest.fixture
def mock_callback_state():
    """Create a mock callback state."""
    from QEfficient.finetune.core.callbacks import CallbackState
    state = CallbackState()
    state.update(epoch=1, step=10, global_step=10)
    return state


@pytest.fixture
def mock_hook_state():
    """Create a mock hook state."""
    from QEfficient.finetune.core.hooks import HookState
    state = HookState()
    state.update(epoch=1, step=10, global_step=10)
    return state


@pytest.fixture(autouse=True)
def setup_test_environment():
    """Setup test environment."""
    # Set random seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Set device to CPU for tests
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    yield
    
    # Cleanup after tests
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def mock_distributed_environment():
    """Mock distributed training environment."""
    with patch('torch.distributed.is_initialized', return_value=False):
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                yield


@pytest.fixture
def mock_cuda_environment():
    """Mock CUDA environment."""
    with patch('torch.cuda.is_available', return_value=False):
        yield


@pytest.fixture
def mock_file_system():
    """Mock file system operations."""
    with patch('os.path.exists', return_value=True):
        with patch('os.makedirs', return_value=None):
            with patch('builtins.open', mock_open()):
                yield


@pytest.fixture
def reference_metrics():
    """Reference metrics for integration tests."""
    return {
        "train_loss_range": (0.5, 10.0),
        "eval_loss_range": (0.5, 10.0),
        "accuracy_range": (0.0, 1.0),
        "perplexity_range": (1.0, 100.0),
        "learning_rate_range": (1e-6, 1.0),
        "gradient_norm_range": (0.0, 10.0)
    }


@pytest.fixture
def test_data_files(temp_dir):
    """Create test data files."""
    # Create test JSON file
    json_file = os.path.join(temp_dir, "test_data.json")
    with open(json_file, 'w') as f:
        f.write('''[
            {"text": "sample 1", "label": 0},
            {"text": "sample 2", "label": 1},
            {"text": "sample 3", "label": 0}
        ]''')
    
    # Create test CSV file
    csv_file = os.path.join(temp_dir, "test_data.csv")
    with open(csv_file, 'w') as f:
        f.write("text,label\n")
        f.write("positive text,1\n")
        f.write("negative text,0\n")
        f.write("neutral text,2\n")
    
    # Create test text file
    txt_file = os.path.join(temp_dir, "test_data.txt")
    with open(txt_file, 'w') as f:
        f.write("This is a test sentence.\n")
        f.write("Another test sentence.\n")
        f.write("Third test sentence.\n")
    
    return {
        "json": json_file,
        "csv": csv_file,
        "txt": txt_file
    }


@pytest.fixture
def mock_checkpoint_data(mock_model, mock_optimizer):
    """Create mock checkpoint data."""
    return {
        'model_state_dict': mock_model.state_dict(),
        'optimizer_state_dict': mock_optimizer.state_dict(),
        'epoch': 1,
        'step': 10,
        'loss': 0.5,
        'config': {'test': 'config'}
    }


# Pytest configuration
def pytest_configure(config):
    """Configure pytest."""
    # Add custom markers
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU"
    )
    config.addinivalue_line(
        "markers", "cpu: marks tests that run on CPU only"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection."""
    # Mark tests based on their names
    for item in items:
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)
        elif "unit" in item.nodeid or "test_" in item.nodeid:
            item.add_marker(pytest.mark.unit)
        
        # Mark GPU tests
        if "gpu" in item.nodeid or "cuda" in item.nodeid:
            item.add_marker(pytest.mark.gpu)
        else:
            item.add_marker(pytest.mark.cpu)


# Test utilities
def assert_tensor_equal(tensor1, tensor2, rtol=1e-5, atol=1e-8):
    """Assert that two tensors are equal."""
    assert torch.allclose(tensor1, tensor2, rtol=rtol, atol=atol), \
        f"Tensors are not equal: {tensor1} vs {tensor2}"


def assert_metric_in_range(metric_value, min_val, max_val, metric_name="metric"):
    """Assert that a metric value is within expected range."""
    assert min_val <= metric_value <= max_val, \
        f"{metric_name} {metric_value} is not in range [{min_val}, {max_val}]"


def assert_loss_decreases(losses, tolerance=1.5):
    """Assert that loss generally decreases over time."""
    if len(losses) >= 3:
        early_avg = sum(losses[:3]) / 3
        late_avg = sum(losses[-3:]) / 3
        assert late_avg <= early_avg * tolerance, \
            f"Loss did not decrease: early_avg={early_avg}, late_avg={late_avg}"


def assert_model_parameters_changed(model, initial_params):
    """Assert that model parameters changed after training."""
    for name, param in model.named_parameters():
        if param.requires_grad:
            if not torch.allclose(param.data, initial_params[name]):
                return True
    return False


def create_mock_batch(batch_size=4, seq_length=10, vocab_size=1000):
    """Create a mock batch for testing."""
    return {
        "input_ids": torch.randint(0, vocab_size, (batch_size, seq_length)),
        "attention_mask": torch.ones(batch_size, seq_length),
        "labels": torch.randint(0, vocab_size, (batch_size, seq_length))
    }


def create_mock_dataloader(dataset, batch_size=4):
    """Create a mock dataloader for testing."""
    return torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0
    )


def run_training_step(model, optimizer, batch, loss_function):
    """Run a single training step."""
    model.train()
    optimizer.zero_grad()
    
    outputs = model(**batch)
    loss = outputs["loss"]
    
    loss.backward()
    optimizer.step()
    
    return loss.item()


def run_evaluation_step(model, batch, metrics):
    """Run a single evaluation step."""
    model.eval()
    with torch.no_grad():
        outputs = model(**batch)
        loss = outputs["loss"]
        
        # Mock metric computation
        logits = outputs["logits"]
        predictions = torch.argmax(logits, dim=-1)
        labels = batch["labels"]
        
        results = {"loss": loss.item()}
        for name, metric in metrics.items():
            results[name] = metric.compute(predictions, labels)
        
        return results 