"""
Unit tests for utility functions of the finetuning system.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch, MagicMock, mock_open
from typing import Dict, Any, List

from QEfficient.finetune.utils.train_utils import (
    setup_device, setup_distributed_training, setup_mixed_precision,
    get_optimizer, get_scheduler, get_loss_function, get_metric,
    save_checkpoint, load_checkpoint, log_metrics, setup_logging
)
from QEfficient.finetune.utils.dataset_utils import (
    get_dataloader_kwargs, get_custom_data_collator, get_preprocessed_dataset,
    create_dataloader, split_dataset, tokenize_dataset
)
from QEfficient.finetune.utils.device_map import (
    get_device_map, setup_device_map, get_optimal_device_map
)
from QEfficient.finetune.utils.helper import (
    Device, Task_Mode, is_rank_zero, get_world_size, get_rank,
    setup_seed, get_model_size, format_time
)
from QEfficient.finetune.utils.logging_utils import (
    setup_logger, log_rank_zero, get_logger
)
from QEfficient.finetune.utils.parser import (
    parse_args, setup_argument_parser, validate_args
)
from QEfficient.finetune.utils.config_utils import (
    load_config_file, merge_configs, validate_config,
    get_default_config, save_config
)


class TestTrainUtils:
    """Test cases for training utilities."""

    def test_setup_device(self):
        """Test device setup."""
        # Test CPU setup
        device = setup_device("cpu")
        assert device == torch.device("cpu")
        
        # Test CUDA setup (if available)
        if torch.cuda.is_available():
            device = setup_device("cuda")
            assert device == torch.device("cuda")
        
        # Test invalid device
        with pytest.raises(ValueError, match="Unsupported device"):
            setup_device("invalid_device")

    @patch('torch.distributed.init_process_group')
    def test_setup_distributed_training(self, mock_init_process_group):
        """Test distributed training setup."""
        # Test DDP setup
        setup_distributed_training(backend="nccl", world_size=2, rank=0)
        mock_init_process_group.assert_called_once_with(
            backend="nccl", world_size=2, rank=0
        )

    def test_setup_mixed_precision(self):
        """Test mixed precision setup."""
        # Test with mixed precision enabled
        scaler = setup_mixed_precision(enabled=True)
        assert scaler is not None
        
        # Test with mixed precision disabled
        scaler = setup_mixed_precision(enabled=False)
        assert scaler is None

    def test_get_optimizer(self):
        """Test optimizer creation."""
        model = nn.Linear(10, 1)
        
        # Test Adam optimizer
        optimizer = get_optimizer("adam", model.parameters(), lr=0.001)
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.param_groups[0]['lr'] == 0.001
        
        # Test AdamW optimizer
        optimizer = get_optimizer("adamw", model.parameters(), lr=0.001)
        assert isinstance(optimizer, torch.optim.AdamW)
        
        # Test unknown optimizer
        with pytest.raises(ValueError, match="Unknown optimizer"):
            get_optimizer("unknown", model.parameters())

    def test_get_scheduler(self):
        """Test scheduler creation."""
        optimizer = torch.optim.Adam(nn.Linear(10, 1).parameters())
        
        # Test StepLR scheduler
        scheduler = get_scheduler("step", optimizer, step_size=10)
        assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)
        
        # Test CosineAnnealingLR scheduler
        scheduler = get_scheduler("cosine", optimizer, T_max=100)
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        
        # Test unknown scheduler
        with pytest.raises(ValueError, match="Unknown scheduler"):
            get_scheduler("unknown", optimizer)

    def test_get_loss_function(self):
        """Test loss function creation."""
        # Test CrossEntropyLoss
        loss_fn = get_loss_function("cross_entropy")
        assert isinstance(loss_fn, nn.CrossEntropyLoss)
        
        # Test MSELoss
        loss_fn = get_loss_function("mse")
        assert isinstance(loss_fn, nn.MSELoss)
        
        # Test unknown loss function
        with pytest.raises(ValueError, match="Unknown loss function"):
            get_loss_function("unknown")

    def test_get_metric(self):
        """Test metric creation."""
        # Test accuracy metric
        metric = get_metric("accuracy")
        assert metric is not None
        
        # Test unknown metric
        with pytest.raises(ValueError, match="Unknown metric"):
            get_metric("unknown")

    def test_save_checkpoint(self):
        """Test checkpoint saving."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model = nn.Linear(10, 1)
            optimizer = torch.optim.Adam(model.parameters())
            
            checkpoint_path = os.path.join(temp_dir, "checkpoint.pt")
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=1,
                step=100,
                loss=0.5,
                path=checkpoint_path
            )
            
            assert os.path.exists(checkpoint_path)

    def test_load_checkpoint(self):
        """Test checkpoint loading."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model = nn.Linear(10, 1)
            optimizer = torch.optim.Adam(model.parameters())
            
            checkpoint_path = os.path.join(temp_dir, "checkpoint.pt")
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=1,
                step=100,
                loss=0.5,
                path=checkpoint_path
            )
            
            # Load checkpoint
            loaded_data = load_checkpoint(checkpoint_path)
            assert "model_state_dict" in loaded_data
            assert "optimizer_state_dict" in loaded_data
            assert loaded_data["epoch"] == 1
            assert loaded_data["step"] == 100
            assert loaded_data["loss"] == 0.5

    def test_log_metrics(self):
        """Test metrics logging."""
        metrics = {"loss": 0.5, "accuracy": 0.8}
        
        # Test logging without writer
        log_metrics(metrics, step=100, writer=None)
        # Should not raise any exception

    def test_setup_logging(self):
        """Test logging setup."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = os.path.join(temp_dir, "logs")
            writer = setup_logging(log_dir)
            
            assert writer is not None
            assert os.path.exists(log_dir)


class TestDatasetUtils:
    """Test cases for dataset utilities."""

    def test_get_dataloader_kwargs(self):
        """Test dataloader kwargs creation."""
        kwargs = get_dataloader_kwargs(
            batch_size=16,
            num_workers=4,
            shuffle=True,
            drop_last=True
        )
        
        assert kwargs["batch_size"] == 16
        assert kwargs["num_workers"] == 4
        assert kwargs["shuffle"] is True
        assert kwargs["drop_last"] is True

    def test_get_custom_data_collator(self):
        """Test custom data collator creation."""
        # Mock tokenizer
        mock_tokenizer = Mock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 1
        
        collator = get_custom_data_collator(
            tokenizer=mock_tokenizer,
            max_length=10,
            padding=True,
            truncation=True
        )
        
        assert collator is not None

    def test_get_preprocessed_dataset(self):
        """Test dataset preprocessing."""
        # Create temporary dataset file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('''[
                {"text": "sample 1", "label": 0},
                {"text": "sample 2", "label": 1}
            ]''')
            dataset_file = f.name

        try:
            # Mock tokenizer
            mock_tokenizer = Mock()
            mock_tokenizer.encode.return_value = [1, 2, 3, 4]
            
            dataset = get_preprocessed_dataset(
                data_path=dataset_file,
                tokenizer=mock_tokenizer,
                max_length=10
            )
            
            assert len(dataset) == 2
        finally:
            os.unlink(dataset_file)

    def test_create_dataloader(self):
        """Test dataloader creation."""
        # Create mock dataset
        mock_dataset = Mock()
        mock_dataset.__len__ = Mock(return_value=10)
        
        dataloader = create_dataloader(
            dataset=mock_dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0
        )
        
        assert dataloader is not None
        assert dataloader.batch_size == 2

    def test_split_dataset(self):
        """Test dataset splitting."""
        # Create mock dataset
        mock_dataset = Mock()
        mock_dataset.__len__ = Mock(return_value=100)
        
        train_dataset, val_dataset = split_dataset(
            dataset=mock_dataset,
            train_ratio=0.8,
            random_seed=42
        )
        
        assert train_dataset is not None
        assert val_dataset is not None

    def test_tokenize_dataset(self):
        """Test dataset tokenization."""
        # Create sample data
        data = [
            {"text": "sample 1", "label": 0},
            {"text": "sample 2", "label": 1}
        ]
        
        # Mock tokenizer
        mock_tokenizer = Mock()
        mock_tokenizer.encode.return_value = [1, 2, 3, 4]
        
        tokenized_data = tokenize_dataset(
            data=data,
            tokenizer=mock_tokenizer,
            text_column="text",
            max_length=10
        )
        
        assert len(tokenized_data) == 2
        assert "input_ids" in tokenized_data[0]


class TestDeviceMap:
    """Test cases for device mapping utilities."""

    def test_get_device_map(self):
        """Test device map creation."""
        # Test simple device map
        device_map = get_device_map("cpu")
        assert device_map == "cpu"
        
        # Test CUDA device map
        if torch.cuda.is_available():
            device_map = get_device_map("cuda")
            assert device_map == "cuda"

    def test_setup_device_map(self):
        """Test device map setup."""
        # Test CPU setup
        device_map = setup_device_map("cpu", num_layers=12)
        assert device_map == "cpu"
        
        # Test CUDA setup
        if torch.cuda.is_available():
            device_map = setup_device_map("cuda", num_layers=12)
            assert device_map is not None

    def test_get_optimal_device_map(self):
        """Test optimal device map creation."""
        # Test with single device
        device_map = get_optimal_device_map("cpu", num_layers=12)
        assert device_map == "cpu"
        
        # Test with multiple devices
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            device_map = get_optimal_device_map("cuda", num_layers=12)
            assert device_map is not None


class TestHelper:
    """Test cases for helper utilities."""

    def test_device_enum(self):
        """Test Device enum."""
        assert Device.CPU == "cpu"
        assert Device.CUDA == "cuda"
        assert Device.QAIC == "qaic"

    def test_task_mode_enum(self):
        """Test Task_Mode enum."""
        assert Task_Mode.GENERATION == "generation"
        assert Task_Mode.SEQ_CLASSIFICATION == "sequence_classification"

    @patch('torch.distributed.is_initialized', return_value=False)
    def test_is_rank_zero(self, mock_is_initialized):
        """Test rank zero check."""
        assert is_rank_zero() is True

    @patch('torch.distributed.is_initialized', return_value=False)
    def test_get_world_size(self, mock_is_initialized):
        """Test world size retrieval."""
        assert get_world_size() == 1

    @patch('torch.distributed.is_initialized', return_value=False)
    def test_get_rank(self, mock_is_initialized):
        """Test rank retrieval."""
        assert get_rank() == 0

    def test_setup_seed(self):
        """Test seed setup."""
        setup_seed(42)
        # Should not raise any exception

    def test_get_model_size(self):
        """Test model size calculation."""
        model = nn.Linear(10, 1)
        size_mb = get_model_size(model)
        
        assert isinstance(size_mb, float)
        assert size_mb > 0

    def test_format_time(self):
        """Test time formatting."""
        # Test seconds
        formatted = format_time(30)
        assert "30s" in formatted
        
        # Test minutes
        formatted = format_time(90)
        assert "1m" in formatted
        
        # Test hours
        formatted = format_time(3661)
        assert "1h" in formatted


class TestLoggingUtils:
    """Test cases for logging utilities."""

    def test_setup_logger(self):
        """Test logger setup."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "test.log")
            logger = setup_logger("test_logger", log_file)
            
            assert logger is not None
            assert os.path.exists(log_file)

    def test_log_rank_zero(self):
        """Test rank zero logging."""
        # Should not raise any exception
        log_rank_zero("Test message", level="INFO")

    def test_get_logger(self):
        """Test logger retrieval."""
        logger = get_logger("test_logger")
        assert logger is not None


class TestParser:
    """Test cases for argument parsing utilities."""

    def test_setup_argument_parser(self):
        """Test argument parser setup."""
        parser = setup_argument_parser()
        
        assert parser is not None
        # Check for common arguments
        assert hasattr(parser, 'add_argument')

    def test_parse_args(self):
        """Test argument parsing."""
        # Test with minimal arguments
        args = parse_args([
            "--model_name", "test_model",
            "--task_mode", "generation",
            "--batch_size", "16"
        ])
        
        assert args.model_name == "test_model"
        assert args.task_mode == "generation"
        assert args.batch_size == 16

    def test_validate_args(self):
        """Test argument validation."""
        # Test valid arguments
        args = Mock()
        args.model_name = "test_model"
        args.task_mode = "generation"
        args.batch_size = 16
        
        # Should not raise any exception
        validate_args(args)
        
        # Test invalid arguments
        args.model_name = ""
        with pytest.raises(ValueError, match="Model name cannot be empty"):
            validate_args(args)


class TestConfigUtils:
    """Test cases for configuration utilities."""

    def test_load_config_file(self):
        """Test config file loading."""
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: "test_model"
  type: "huggingface"
training:
  batch_size: 16
  learning_rate: 0.001
""")
            config_file = f.name

        try:
            config = load_config_file(config_file)
            assert config["model"]["name"] == "test_model"
            assert config["training"]["batch_size"] == 16
        finally:
            os.unlink(config_file)

    def test_merge_configs(self):
        """Test config merging."""
        base_config = {
            "model": {"name": "base_model"},
            "training": {"batch_size": 16}
        }
        
        override_config = {
            "model": {"name": "override_model"},
            "training": {"learning_rate": 0.001}
        }
        
        merged = merge_configs(base_config, override_config)
        
        assert merged["model"]["name"] == "override_model"
        assert merged["training"]["batch_size"] == 16
        assert merged["training"]["learning_rate"] == 0.001

    def test_validate_config(self):
        """Test config validation."""
        # Test valid config
        config = {
            "model": {"name": "test_model"},
            "training": {"batch_size": 16, "learning_rate": 0.001}
        }
        
        # Should not raise any exception
        validate_config(config)
        
        # Test invalid config
        config = {"model": {"name": "test_model"}}  # Missing training section
        with pytest.raises(ValueError, match="Missing required section"):
            validate_config(config)

    def test_get_default_config(self):
        """Test default config retrieval."""
        config = get_default_config()
        
        assert "model" in config
        assert "training" in config
        assert "data" in config

    def test_save_config(self):
        """Test config saving."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = {
                "model": {"name": "test_model"},
                "training": {"batch_size": 16}
            }
            
            config_file = os.path.join(temp_dir, "config.yaml")
            save_config(config, config_file)
            
            assert os.path.exists(config_file)


class TestIntegration:
    """Integration tests for utility functions."""

    def test_end_to_end_training_setup(self):
        """Test end-to-end training setup."""
        # Create mock model
        model = nn.Linear(10, 1)
        
        # Setup device
        device = setup_device("cpu")
        
        # Setup optimizer
        optimizer = get_optimizer("adam", model.parameters(), lr=0.001)
        
        # Setup scheduler
        scheduler = get_scheduler("step", optimizer, step_size=10)
        
        # Setup loss function
        loss_fn = get_loss_function("mse")
        
        # Verify all components are properly initialized
        assert device == torch.device("cpu")
        assert isinstance(optimizer, torch.optim.Adam)
        assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)
        assert isinstance(loss_fn, nn.MSELoss)

    def test_end_to_end_data_processing(self):
        """Test end-to-end data processing."""
        # Create temporary data file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('''[
                {"text": "sample 1", "label": 0},
                {"text": "sample 2", "label": 1}
            ]''')
            data_file = f.name

        try:
            # Mock tokenizer
            mock_tokenizer = Mock()
            mock_tokenizer.encode.return_value = [1, 2, 3, 4]
            mock_tokenizer.pad_token_id = 0
            
            # Process dataset
            dataset = get_preprocessed_dataset(
                data_path=data_file,
                tokenizer=mock_tokenizer,
                max_length=10
            )
            
            # Create dataloader
            dataloader = create_dataloader(
                dataset=dataset,
                batch_size=2,
                shuffle=False,
                num_workers=0
            )
            
            # Verify processing
            assert len(dataset) == 2
            assert dataloader.batch_size == 2
            
            # Test batch iteration
            batch = next(iter(dataloader))
            assert isinstance(batch, dict)
            
        finally:
            os.unlink(data_file)

    def test_end_to_end_logging_setup(self):
        """Test end-to-end logging setup."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Setup logging
            log_dir = os.path.join(temp_dir, "logs")
            writer = setup_logging(log_dir)
            
            # Setup logger
            logger = setup_logger("test_logger", os.path.join(log_dir, "test.log"))
            
            # Log some metrics
            metrics = {"loss": 0.5, "accuracy": 0.8}
            log_metrics(metrics, step=100, writer=writer)
            
            # Verify setup
            assert writer is not None
            assert logger is not None
            assert os.path.exists(log_dir)


if __name__ == "__main__":
    pytest.main([__file__]) 