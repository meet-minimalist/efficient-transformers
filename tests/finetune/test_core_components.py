"""
Unit tests for core components of the finetuning system.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any

from QEfficient.finetune.core.component_registry import ComponentRegistry, ComponentFactory
from QEfficient.finetune.core.config_manager import ConfigManager
from QEfficient.finetune.core.models import BaseModel, HFModel, CustomModel, ModelFactory
from QEfficient.finetune.core.base_trainer import BaseTrainer
from QEfficient.finetune.core.specialized_trainers import SFTTrainer, DPOTrainer, KDTrainer, TrainerFactory
from QEfficient.finetune.core.callbacks import (
    BaseCallback, CheckpointCallback, ConvergenceCallback, 
    MaxStepCallback, LoggingCallback, LearningRateCallback,
    CallbackManager, CallbackState
)
from QEfficient.finetune.core.hooks import (
    BaseHook, GradClipHook, InputTracingHook, MemoryManagementHook,
    LayerMonitoringHook, CustomHook, HookManager, HookState
)
from QEfficient.finetune.core.hook_factory import HookFactory


class TestComponentRegistry:
    """Test cases for ComponentRegistry."""

    def test_register_and_get_optimizer(self):
        """Test registering and retrieving optimizers."""
        registry = ComponentRegistry()
        
        # Test registration
        registry.register_optimizer("test_adam", torch.optim.Adam)
        assert registry.get_optimizer("test_adam") == torch.optim.Adam
        
        # Test non-existent optimizer
        assert registry.get_optimizer("non_existent") is None
        
        # Test listing optimizers
        optimizers = registry.list_optimizers()
        assert "test_adam" in optimizers

    def test_register_and_get_scheduler(self):
        """Test registering and retrieving schedulers."""
        registry = ComponentRegistry()
        
        registry.register_scheduler("test_scheduler", torch.optim.lr_scheduler.StepLR)
        assert registry.get_scheduler("test_scheduler") == torch.optim.lr_scheduler.StepLR
        
        schedulers = registry.list_schedulers()
        assert "test_scheduler" in schedulers

    def test_register_and_get_dataset(self):
        """Test registering and retrieving datasets."""
        registry = ComponentRegistry()
        
        class TestDataset:
            pass
        
        registry.register_dataset("test_dataset", TestDataset)
        assert registry.get_dataset("test_dataset") == TestDataset
        
        datasets = registry.list_datasets()
        assert "test_dataset" in datasets

    def test_register_and_get_model(self):
        """Test registering and retrieving models."""
        registry = ComponentRegistry()
        
        class TestModel:
            pass
        
        registry.register_model("test_model", TestModel)
        assert registry.get_model("test_model") == TestModel
        
        models = registry.list_models()
        assert "test_model" in models

    def test_register_and_get_loss_function(self):
        """Test registering and retrieving loss functions."""
        registry = ComponentRegistry()
        
        class TestLoss:
            pass
        
        registry.register_loss_function("test_loss", TestLoss)
        assert registry.get_loss_function("test_loss") == TestLoss
        
        loss_functions = registry.list_loss_functions()
        assert "test_loss" in loss_functions

    def test_register_and_get_callback(self):
        """Test registering and retrieving callbacks."""
        registry = ComponentRegistry()
        
        registry.register_callback("test_callback", CheckpointCallback)
        assert registry.get_callback("test_callback") == CheckpointCallback
        
        callbacks = registry.list_callbacks()
        assert "test_callback" in callbacks

    def test_register_and_get_hook(self):
        """Test registering and retrieving hooks."""
        registry = ComponentRegistry()
        
        registry.register_hook("test_hook", GradClipHook)
        assert registry.get_hook("test_hook") == GradClipHook
        
        hooks = registry.list_hooks()
        assert "test_hook" in hooks


class TestComponentFactory:
    """Test cases for ComponentFactory."""

    def test_create_optimizer(self):
        """Test creating optimizer instances."""
        # Register test optimizer
        registry = ComponentRegistry()
        registry.register_optimizer("test_adam", torch.optim.Adam)
        
        # Create optimizer
        model = nn.Linear(10, 1)
        optimizer = ComponentFactory.create_optimizer("test_adam", model.parameters(), lr=0.001)
        
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.param_groups[0]['lr'] == 0.001

    def test_create_scheduler(self):
        """Test creating scheduler instances."""
        # Register test scheduler
        registry = ComponentRegistry()
        registry.register_scheduler("test_scheduler", torch.optim.lr_scheduler.StepLR)
        
        # Create scheduler
        optimizer = torch.optim.Adam(nn.Linear(10, 1).parameters())
        scheduler = ComponentFactory.create_scheduler("test_scheduler", optimizer, step_size=1)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.StepLR)

    def test_create_dataset(self):
        """Test creating dataset instances."""
        # Register test dataset
        registry = ComponentRegistry()
        
        class TestDataset:
            def __init__(self, data_path=None):
                self.data_path = data_path
        
        registry.register_dataset("test_dataset", TestDataset)
        
        # Create dataset
        dataset = ComponentFactory.create_dataset("test_dataset", data_path="test_path")
        
        assert isinstance(dataset, TestDataset)
        assert dataset.data_path == "test_path"

    def test_create_model(self):
        """Test creating model instances."""
        # Register test model
        registry = ComponentRegistry()
        
        class TestModel(BaseModel):
            def __init__(self, model_name):
                super().__init__(model_name)
                self.model = nn.Linear(10, 1)
        
        registry.register_model("test_model", TestModel)
        
        # Create model
        model = ComponentFactory.create_model("test_model", model_name="test")
        
        assert isinstance(model, TestModel)
        assert model.model_name == "test"

    def test_create_loss_function(self):
        """Test creating loss function instances."""
        # Register test loss function
        registry = ComponentRegistry()
        
        class TestLoss:
            def __init__(self, reduction='mean'):
                self.reduction = reduction
        
        registry.register_loss_function("test_loss", TestLoss)
        
        # Create loss function
        loss_fn = ComponentFactory.create_loss_function("test_loss", reduction='sum')
        
        assert isinstance(loss_fn, TestLoss)
        assert loss_fn.reduction == 'sum'

    def test_create_callback(self):
        """Test creating callback instances."""
        # Register test callback
        registry = ComponentRegistry()
        registry.register_callback("test_callback", CheckpointCallback)
        
        # Create callback
        callback = ComponentFactory.create_callback("test_callback", save_dir="test_dir")
        
        assert isinstance(callback, CheckpointCallback)

    def test_create_hook(self):
        """Test creating hook instances."""
        # Register test hook
        registry = ComponentRegistry()
        registry.register_hook("test_hook", GradClipHook)
        
        # Create hook
        hook = ComponentFactory.create_hook("test_hook", max_norm=1.0)
        
        assert isinstance(hook, GradClipHook)
        assert hook.max_norm == 1.0

    def test_create_unknown_component(self):
        """Test creating unknown components raises error."""
        with pytest.raises(ValueError, match="Unknown optimizer"):
            ComponentFactory.create_optimizer("unknown_optimizer")


class TestConfigManager:
    """Test cases for ConfigManager."""

    def test_load_yaml_config(self):
        """Test loading YAML configuration."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: "test_model"
  type: "huggingface"
training:
  batch_size: 16
  learning_rate: 0.001
  max_epochs: 10
""")
            config_path = f.name

        try:
            config = ConfigManager.load_config(config_path)
            assert config['model']['name'] == "test_model"
            assert config['training']['batch_size'] == 16
            assert config['training']['learning_rate'] == 0.001
        finally:
            os.unlink(config_path)

    def test_load_json_config(self):
        """Test loading JSON configuration."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('{"model": {"name": "test_model"}, "training": {"batch_size": 16}}')
            config_path = f.name

        try:
            config = ConfigManager.load_config(config_path)
            assert config['model']['name'] == "test_model"
            assert config['training']['batch_size'] == 16
        finally:
            os.unlink(config_path)

    def test_validate_config(self):
        """Test configuration validation."""
        config = {
            'model': {'name': 'test_model'},
            'training': {'batch_size': 16, 'learning_rate': 0.001}
        }
        
        # Should not raise any exception
        ConfigManager.validate_config(config)

    def test_validate_invalid_config(self):
        """Test validation of invalid configuration."""
        config = {
            'model': {'name': 'test_model'}
            # Missing training section
        }
        
        with pytest.raises(ValueError, match="Missing required section"):
            ConfigManager.validate_config(config)

    def test_merge_configs(self):
        """Test merging configurations."""
        base_config = {
            'model': {'name': 'base_model'},
            'training': {'batch_size': 16}
        }
        
        override_config = {
            'model': {'name': 'override_model'},
            'training': {'learning_rate': 0.001}
        }
        
        merged = ConfigManager.merge_configs(base_config, override_config)
        
        assert merged['model']['name'] == 'override_model'
        assert merged['training']['batch_size'] == 16
        assert merged['training']['learning_rate'] == 0.001


class TestModels:
    """Test cases for model classes."""

    def test_base_model(self):
        """Test BaseModel abstract class."""
        with pytest.raises(TypeError):
            BaseModel("test_model")  # Cannot instantiate abstract class

    @patch('QEfficient.finetune.core.models.AutoModelForCausalLM.from_pretrained')
    def test_hf_model(self, mock_from_pretrained):
        """Test HFModel class."""
        mock_model = Mock()
        mock_from_pretrained.return_value = mock_model
        
        model = HFModel("test_model")
        
        assert model.model_name == "test_model"
        mock_from_pretrained.assert_called_once_with("test_model")

    def test_custom_model(self):
        """Test CustomModel class."""
        class TestCustomModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 1)
            
            def forward(self, x):
                return self.linear(x)
        
        custom_model = TestCustomModel()
        model = CustomModel("test_model", custom_model)
        
        assert model.model_name == "test_model"
        assert model.model == custom_model

    def test_model_factory(self):
        """Test ModelFactory class."""
        # Test creating HF model
        with patch('QEfficient.finetune.core.models.AutoModelForCausalLM.from_pretrained'):
            model = ModelFactory.create_model("huggingface", model_name="test_model")
            assert isinstance(model, HFModel)
        
        # Test creating custom model
        class TestCustomModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 1)
        
        custom_model = TestCustomModel()
        model = ModelFactory.create_model("custom", model_name="test_model", model=custom_model)
        assert isinstance(model, CustomModel)


class TestCallbacks:
    """Test cases for callback system."""

    def test_base_callback(self):
        """Test BaseCallback abstract class."""
        with pytest.raises(TypeError):
            BaseCallback()  # Cannot instantiate abstract class

    def test_checkpoint_callback(self):
        """Test CheckpointCallback."""
        with tempfile.TemporaryDirectory() as temp_dir:
            callback = CheckpointCallback(save_dir=temp_dir)
            
            # Mock trainer
            trainer = Mock()
            trainer.model = Mock()
            trainer.current_epoch = 1
            
            # Test on_epoch_end
            callback.on_epoch_end(trainer)
            
            # Check if save was called
            trainer.model.save_pretrained.assert_called_once()

    def test_convergence_callback(self):
        """Test ConvergenceCallback."""
        callback = ConvergenceCallback(patience=3, min_delta=0.001)
        
        # Mock trainer
        trainer = Mock()
        trainer.train_losses = [1.0, 0.9, 0.8, 0.7, 0.6]
        
        # Test convergence check
        result = callback.on_step_end(trainer)
        assert result is None  # Should not stop training yet

    def test_max_step_callback(self):
        """Test MaxStepCallback."""
        callback = MaxStepCallback(max_steps=5)
        
        # Mock trainer
        trainer = Mock()
        trainer.current_step = 5
        
        # Test max step reached
        result = callback.on_step_end(trainer)
        assert result == "stop"  # Should stop training

    def test_logging_callback(self):
        """Test LoggingCallback."""
        callback = LoggingCallback(log_every_n_steps=2)
        
        # Mock trainer
        trainer = Mock()
        trainer.current_step = 2
        trainer.current_epoch = 1
        trainer.train_losses = [1.0, 0.9]
        
        # Test logging
        callback.on_step_end(trainer)
        # Should not raise any exception

    def test_learning_rate_callback(self):
        """Test LearningRateCallback."""
        callback = LearningRateCallback(log_every_n_steps=1)
        
        # Mock trainer
        trainer = Mock()
        trainer.optimizer = Mock()
        trainer.optimizer.param_groups = [{'lr': 0.001}]
        trainer.current_step = 1
        
        # Test LR logging
        callback.on_step_end(trainer)
        # Should not raise any exception

    def test_callback_manager(self):
        """Test CallbackManager."""
        manager = CallbackManager()
        
        # Add callbacks
        callback1 = Mock()
        callback2 = Mock()
        manager.add_callback(callback1)
        manager.add_callback(callback2)
        
        # Test calling all callbacks
        manager.call_all('on_train_start', Mock())
        
        callback1.on_train_start.assert_called_once()
        callback2.on_train_start.assert_called_once()

    def test_callback_state(self):
        """Test CallbackState."""
        state = CallbackState()
        
        # Test state updates
        state.update(epoch=1, step=10)
        assert state.epoch == 1
        assert state.step == 10


class TestHooks:
    """Test cases for hook system."""

    def test_base_hook(self):
        """Test BaseHook abstract class."""
        with pytest.raises(TypeError):
            BaseHook()  # Cannot instantiate abstract class

    def test_grad_clip_hook(self):
        """Test GradClipHook."""
        hook = GradClipHook(max_norm=1.0, norm_type=2.0)
        
        # Mock model
        model = nn.Linear(10, 1)
        
        # Register hook
        hook.register(model)
        assert len(hook.handles) > 0
        
        # Unregister hook
        hook.unregister()
        assert len(hook.handles) == 0

    def test_input_tracing_hook(self):
        """Test InputTracingHook."""
        hook = InputTracingHook(trace_every_n_steps=1)
        
        # Mock model
        model = nn.Linear(10, 1)
        
        # Register hook
        hook.register(model)
        assert len(hook.handles) > 0
        
        # Unregister hook
        hook.unregister()
        assert len(hook.handles) == 0

    def test_memory_management_hook(self):
        """Test MemoryManagementHook."""
        hook = MemoryManagementHook(accumulate_gradients=False)
        
        # Mock model
        model = nn.Linear(10, 1)
        
        # Register hook
        hook.register(model)
        assert len(hook.handles) > 0
        
        # Unregister hook
        hook.unregister()
        assert len(hook.handles) == 0

    def test_layer_monitoring_hook(self):
        """Test LayerMonitoringHook."""
        hook = LayerMonitoringHook(monitor_layers=[])
        
        # Mock model
        model = nn.Linear(10, 1)
        
        # Register hook
        hook.register(model)
        assert len(hook.handles) > 0
        
        # Unregister hook
        hook.unregister()
        assert len(hook.handles) == 0

    def test_custom_hook(self):
        """Test CustomHook."""
        def forward_callback(module, input, output, state):
            pass
        
        hook = CustomHook(forward_callback=forward_callback, hook_type='forward')
        
        # Mock model
        model = nn.Linear(10, 1)
        
        # Register hook
        hook.register(model)
        assert len(hook.handles) > 0
        
        # Unregister hook
        hook.unregister()
        assert len(hook.handles) == 0

    def test_hook_manager(self):
        """Test HookManager."""
        hooks = [GradClipHook(max_norm=1.0), InputTracingHook()]
        manager = HookManager(hooks)
        
        # Mock model
        model = nn.Linear(10, 1)
        
        # Register all hooks
        manager.register_all(model)
        
        # Update state
        manager.update_state(epoch=1, step=10)
        
        # Unregister all hooks
        manager.unregister_all()

    def test_hook_state(self):
        """Test HookState."""
        state = HookState()
        
        # Test state updates
        state.hook_data['test'] = 'value'
        assert state.hook_data['test'] == 'value'

    def test_hook_factory(self):
        """Test HookFactory."""
        # Test creating hook
        hook = HookFactory.create_hook('grad_clip', max_norm=1.0)
        assert isinstance(hook, GradClipHook)
        
        # Test creating hooks from config
        hooks_config = [
            {'name': 'grad_clip', 'max_norm': 1.0},
            {'name': 'input_tracing', 'trace_every_n_steps': 10}
        ]
        hooks = HookFactory.create_hooks_from_config(hooks_config)
        assert len(hooks) == 2
        assert isinstance(hooks[0], GradClipHook)
        assert isinstance(hooks[1], InputTracingHook)
        
        # Test creating hook manager
        manager = HookFactory.create_hook_manager(hooks)
        assert isinstance(manager, HookManager)


class TestTrainers:
    """Test cases for trainer classes."""

    def test_trainer_factory(self):
        """Test TrainerFactory."""
        # Test creating SFT trainer
        trainer = TrainerFactory.create_trainer("sft", config=Mock())
        assert isinstance(trainer, SFTTrainer)
        
        # Test creating DPO trainer
        trainer = TrainerFactory.create_trainer("dpo", config=Mock())
        assert isinstance(trainer, DPOTrainer)
        
        # Test creating KD trainer
        trainer = TrainerFactory.create_trainer("kd", config=Mock())
        assert isinstance(trainer, KDTrainer)

    def test_sft_trainer(self):
        """Test SFTTrainer."""
        # Mock config
        config = Mock()
        config.model_name = "test_model"
        config.batch_size = 16
        config.learning_rate = 0.001
        
        trainer = SFTTrainer(config)
        assert isinstance(trainer, SFTTrainer)

    def test_dpo_trainer(self):
        """Test DPOTrainer."""
        # Mock config
        config = Mock()
        config.model_name = "test_model"
        config.batch_size = 16
        config.learning_rate = 0.001
        
        trainer = DPOTrainer(config)
        assert isinstance(trainer, DPOTrainer)

    def test_kd_trainer(self):
        """Test KDTrainer."""
        # Mock config
        config = Mock()
        config.model_name = "test_model"
        config.batch_size = 16
        config.learning_rate = 0.001
        
        trainer = KDTrainer(config)
        assert isinstance(trainer, KDTrainer)


if __name__ == "__main__":
    pytest.main([__file__]) 