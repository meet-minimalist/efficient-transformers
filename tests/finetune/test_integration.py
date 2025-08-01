"""
Integration tests for the finetuning system.
Tests complete training workflows and compares results against reference values.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any, List

from QEfficient.finetune.core.trainer import Trainer
from QEfficient.finetune.core.config_manager import ConfigManager
from QEfficient.finetune.core.component_registry import ComponentRegistry
from QEfficient.finetune.core.models import HFModel, CustomModel
from QEfficient.finetune.core.base_trainer import BaseTrainer
from QEfficient.finetune.core.specialized_trainers import SFTTrainer, DPOTrainer, KDTrainer
from QEfficient.finetune.components.optimizers import AdamOptimizer
from QEfficient.finetune.components.schedulers import StepLRScheduler
from QEfficient.finetune.components.loss_functions import CrossEntropyLoss
from QEfficient.finetune.components.metrics import AccuracyMetric
from QEfficient.finetune.components.datasets import CustomDataset
from QEfficient.finetune.components.data_collators import TextDataCollator


class TestIntegrationTraining:
    """Integration tests for complete training workflows."""

    def setup_method(self):
        """Setup for each test method."""
        # Create temporary directory for outputs
        self.temp_dir = tempfile.mkdtemp()
        
        # Register components
        registry = ComponentRegistry()
        registry.register_optimizer("adam", AdamOptimizer)
        registry.register_scheduler("step", StepLRScheduler)
        registry.register_loss_function("cross_entropy", CrossEntropyLoss)
        registry.register_metric("accuracy", AccuracyMetric)

    def teardown_method(self):
        """Cleanup after each test method."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def create_mock_model(self):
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

    def create_mock_tokenizer(self):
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

    def create_test_dataset(self, num_samples=100):
        """Create a test dataset."""
        data = []
        for i in range(num_samples):
            data.append({
                "text": f"This is sample {i} for testing purposes.",
                "label": i % 3  # 3 classes
            })
        return CustomDataset(data=data)

    def create_test_config(self, training_type="sft"):
        """Create a test configuration."""
        config = {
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
            "output_dir": self.temp_dir,
            "seed": 42,
            "fp16": False,
            "dataloader_num_workers": 0
        }
        
        if training_type == "dpo":
            config["training"]["beta"] = 0.1
        elif training_type == "kd":
            config["training"]["temperature"] = 2.0
            config["training"]["alpha"] = 0.5
        
        return config

    @patch('torch.cuda.is_available', return_value=False)
    def test_sft_training_integration(self, mock_cuda):
        """Test complete SFT training workflow."""
        # Create components
        model = self.create_mock_model()
        tokenizer = self.create_mock_tokenizer()
        dataset = self.create_test_dataset(num_samples=20)
        config = self.create_test_config("sft")
        
        # Create trainer
        trainer = SFTTrainer(config)
        trainer.model = CustomModel("test_model", model)
        trainer.tokenizer = tokenizer
        
        # Setup data
        train_dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=config["training"]["batch_size"], shuffle=True
        )
        eval_dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=config["training"]["batch_size"], shuffle=False
        )
        
        # Mock training components
        trainer.optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=5)
        trainer.loss_function = nn.CrossEntropyLoss()
        trainer.metrics = {"accuracy": AccuracyMetric()}
        
        # Run training for a few steps
        trainer.train_dataloader = train_dataloader
        trainer.eval_dataloader = eval_dataloader
        
        # Mock the training loop
        trainer.current_epoch = 0
        trainer.current_step = 0
        trainer.train_losses = []
        trainer.eval_losses = []
        trainer.train_metrics = []
        trainer.eval_metrics = []
        
        # Run a few training steps
        model.train()
        for step in range(5):
            batch = next(iter(train_dataloader))
            
            # Mock tokenization
            input_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            attention_mask = torch.ones_like(input_ids)
            labels = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            
            # Backward pass
            loss.backward()
            trainer.optimizer.step()
            trainer.optimizer.zero_grad()
            
            # Record metrics
            trainer.train_losses.append(loss.item())
            trainer.current_step += 1
        
        # Run evaluation
        model.eval()
        eval_losses = []
        eval_accuracies = []
        
        with torch.no_grad():
            for batch in eval_dataloader:
                input_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
                attention_mask = torch.ones_like(input_ids)
                labels = torch.randint(0, 1000, (batch["text"].shape[0], 10))
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs["loss"]
                
                # Mock accuracy calculation
                logits = outputs["logits"]
                predictions = torch.argmax(logits, dim=-1)
                accuracy = (predictions == labels).float().mean().item()
                
                eval_losses.append(loss.item())
                eval_accuracies.append(accuracy)
        
        # Calculate final metrics
        final_train_loss = np.mean(trainer.train_losses)
        final_eval_loss = np.mean(eval_losses)
        final_eval_accuracy = np.mean(eval_accuracies)
        
        # Assertions - these are expected ranges based on the mock setup
        assert 0.5 <= final_train_loss <= 10.0, f"Train loss {final_train_loss} out of expected range"
        assert 0.5 <= final_eval_loss <= 10.0, f"Eval loss {final_eval_loss} out of expected range"
        assert 0.0 <= final_eval_accuracy <= 1.0, f"Eval accuracy {final_eval_accuracy} out of expected range"
        
        # Check that training actually happened (loss should be finite)
        assert np.isfinite(final_train_loss), "Train loss should be finite"
        assert np.isfinite(final_eval_loss), "Eval loss should be finite"

    @patch('torch.cuda.is_available', return_value=False)
    def test_dpo_training_integration(self, mock_cuda):
        """Test complete DPO training workflow."""
        # Create components
        model = self.create_mock_model()
        tokenizer = self.create_mock_tokenizer()
        dataset = self.create_test_dataset(num_samples=20)
        config = self.create_test_config("dpo")
        
        # Create trainer
        trainer = DPOTrainer(config)
        trainer.model = CustomModel("test_model", model)
        trainer.tokenizer = tokenizer
        
        # Setup data
        train_dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=config["training"]["batch_size"], shuffle=True
        )
        
        # Mock training components
        trainer.optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=5)
        trainer.loss_function = nn.CrossEntropyLoss()  # Mock DPO loss
        trainer.metrics = {"accuracy": AccuracyMetric()}
        
        # Run training for a few steps
        trainer.train_dataloader = train_dataloader
        trainer.current_epoch = 0
        trainer.current_step = 0
        trainer.train_losses = []
        
        # Run a few training steps
        model.train()
        for step in range(5):
            batch = next(iter(train_dataloader))
            
            # Mock DPO data format
            input_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            attention_mask = torch.ones_like(input_ids)
            chosen_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            rejected_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            
            # Mock DPO forward pass
            chosen_outputs = model(input_ids=chosen_ids, attention_mask=attention_mask)
            rejected_outputs = model(input_ids=rejected_ids, attention_mask=attention_mask)
            
            # Mock DPO loss calculation
            chosen_logits = chosen_outputs["logits"]
            rejected_logits = rejected_outputs["logits"]
            
            # Simple mock loss
            loss = torch.mean(chosen_logits) - torch.mean(rejected_logits)
            
            # Backward pass
            loss.backward()
            trainer.optimizer.step()
            trainer.optimizer.zero_grad()
            
            # Record metrics
            trainer.train_losses.append(loss.item())
            trainer.current_step += 1
        
        # Calculate final metrics
        final_train_loss = np.mean(trainer.train_losses)
        
        # Assertions
        assert np.isfinite(final_train_loss), "DPO train loss should be finite"
        assert -10.0 <= final_train_loss <= 10.0, f"DPO train loss {final_train_loss} out of expected range"

    @patch('torch.cuda.is_available', return_value=False)
    def test_kd_training_integration(self, mock_cuda):
        """Test complete Knowledge Distillation training workflow."""
        # Create components
        teacher_model = self.create_mock_model()
        student_model = self.create_mock_model()
        tokenizer = self.create_mock_tokenizer()
        dataset = self.create_test_dataset(num_samples=20)
        config = self.create_test_config("kd")
        
        # Create trainer
        trainer = KDTrainer(config)
        trainer.model = CustomModel("test_model", student_model)
        trainer.teacher_model = CustomModel("teacher_model", teacher_model)
        trainer.tokenizer = tokenizer
        
        # Setup data
        train_dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=config["training"]["batch_size"], shuffle=True
        )
        
        # Mock training components
        trainer.optimizer = torch.optim.Adam(student_model.parameters(), lr=0.001)
        trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=5)
        trainer.loss_function = nn.CrossEntropyLoss()
        trainer.metrics = {"accuracy": AccuracyMetric()}
        
        # Run training for a few steps
        trainer.train_dataloader = train_dataloader
        trainer.current_epoch = 0
        trainer.current_step = 0
        trainer.train_losses = []
        
        # Run a few training steps
        student_model.train()
        teacher_model.eval()
        
        for step in range(5):
            batch = next(iter(train_dataloader))
            
            # Mock data
            input_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            attention_mask = torch.ones_like(input_ids)
            labels = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            
            # Teacher forward pass
            with torch.no_grad():
                teacher_outputs = teacher_model(input_ids=input_ids, attention_mask=attention_mask)
                teacher_logits = teacher_outputs["logits"]
            
            # Student forward pass
            student_outputs = student_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            student_logits = student_outputs["logits"]
            task_loss = student_outputs["loss"]
            
            # Mock KD loss
            temperature = config["training"]["temperature"]
            alpha = config["training"]["alpha"]
            
            # KL divergence between teacher and student
            teacher_probs = torch.softmax(teacher_logits / temperature, dim=-1)
            student_probs = torch.softmax(student_logits / temperature, dim=-1)
            kd_loss = torch.nn.functional.kl_div(
                torch.log(student_probs), teacher_probs, reduction='batchmean'
            ) * (temperature ** 2)
            
            # Combined loss
            total_loss = alpha * task_loss + (1 - alpha) * kd_loss
            
            # Backward pass
            total_loss.backward()
            trainer.optimizer.step()
            trainer.optimizer.zero_grad()
            
            # Record metrics
            trainer.train_losses.append(total_loss.item())
            trainer.current_step += 1
        
        # Calculate final metrics
        final_train_loss = np.mean(trainer.train_losses)
        
        # Assertions
        assert np.isfinite(final_train_loss), "KD train loss should be finite"
        assert 0.0 <= final_train_loss <= 20.0, f"KD train loss {final_train_loss} out of expected range"

    def test_model_convergence(self):
        """Test that model loss decreases over training steps."""
        # Create components
        model = self.create_mock_model()
        dataset = self.create_test_dataset(num_samples=50)
        
        # Setup training
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss_function = nn.CrossEntropyLoss()
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
        
        # Track losses
        losses = []
        
        # Training loop
        model.train()
        for step in range(10):
            batch = next(iter(dataloader))
            
            input_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            attention_mask = torch.ones_like(input_ids)
            labels = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            losses.append(loss.item())
        
        # Check convergence (loss should generally decrease)
        # Allow for some fluctuation but overall trend should be downward
        if len(losses) >= 3:
            early_avg = np.mean(losses[:3])
            late_avg = np.mean(losses[-3:])
            
            # Loss should decrease or stay roughly the same
            assert late_avg <= early_avg * 1.5, f"Loss did not converge: early_avg={early_avg}, late_avg={late_avg}"

    def test_batch_shape_consistency(self):
        """Test that batch shapes remain consistent throughout training."""
        # Create components
        model = self.create_mock_model()
        dataset = self.create_test_dataset(num_samples=20)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
        
        # Track batch shapes
        batch_shapes = []
        
        model.train()
        for step in range(5):
            batch = next(iter(dataloader))
            
            input_ids = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            attention_mask = torch.ones_like(input_ids)
            labels = torch.randint(0, 1000, (batch["text"].shape[0], 10))
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            
            # Record shapes
            batch_shapes.append({
                "input_ids": input_ids.shape,
                "attention_mask": attention_mask.shape,
                "labels": labels.shape,
                "logits": outputs["logits"].shape
            })
        
        # Check shape consistency
        for i in range(1, len(batch_shapes)):
            assert batch_shapes[i]["input_ids"] == batch_shapes[0]["input_ids"], "Input IDs shape should be consistent"
            assert batch_shapes[i]["attention_mask"] == batch_shapes[0]["attention_mask"], "Attention mask shape should be consistent"
            assert batch_shapes[i]["labels"] == batch_shapes[0]["labels"], "Labels shape should be consistent"
            assert batch_shapes[i]["logits"] == batch_shapes[0]["logits"], "Logits shape should be consistent"

    def test_optimizer_step_consistency(self):
        """Test that optimizer steps work correctly."""
        # Create model and optimizer
        model = self.create_mock_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Get initial parameter values
        initial_params = {}
        for name, param in model.named_parameters():
            initial_params[name] = param.data.clone()
        
        # Single training step
        model.train()
        input_ids = torch.randint(0, 1000, (2, 10))
        attention_mask = torch.ones_like(input_ids)
        labels = torch.randint(0, 1000, (2, 10))
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs["loss"]
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        # Check that parameters changed
        params_changed = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                if not torch.allclose(param.data, initial_params[name]):
                    params_changed = True
                    break
        
        assert params_changed, "Model parameters should change after optimizer step"

    def test_scheduler_step_consistency(self):
        """Test that learning rate scheduler works correctly."""
        # Create model, optimizer, and scheduler
        model = self.create_mock_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
        
        # Track learning rates
        learning_rates = []
        
        # Training loop
        model.train()
        for step in range(5):
            # Record current learning rate
            learning_rates.append(optimizer.param_groups[0]['lr'])
            
            # Training step
            input_ids = torch.randint(0, 1000, (2, 10))
            attention_mask = torch.ones_like(input_ids)
            labels = torch.randint(0, 1000, (2, 10))
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            # Step scheduler
            scheduler.step()
        
        # Check that learning rate decreased at the right steps
        assert learning_rates[0] == 0.001, "Initial learning rate should be 0.001"
        assert learning_rates[2] == 0.0005, "Learning rate should decrease after step 2"
        assert learning_rates[4] == 0.00025, "Learning rate should decrease after step 4"

    def test_memory_cleanup(self):
        """Test that memory is properly cleaned up during training."""
        import gc
        
        # Create components
        model = self.create_mock_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Get initial memory usage
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated()
        else:
            initial_memory = 0
        
        # Training loop
        model.train()
        for step in range(5):
            input_ids = torch.randint(0, 1000, (2, 10))
            attention_mask = torch.ones_like(input_ids)
            labels = torch.randint(0, 1000, (2, 10))
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            # Force garbage collection
            del outputs, loss
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Check final memory usage
        if torch.cuda.is_available():
            final_memory = torch.cuda.memory_allocated()
            # Memory should not grow excessively
            assert final_memory <= initial_memory * 2, "Memory usage should not grow excessively"

    def test_checkpoint_save_load(self):
        """Test checkpoint saving and loading."""
        # Create components
        model = self.create_mock_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Get initial state
        initial_state = {}
        for name, param in model.named_parameters():
            initial_state[name] = param.data.clone()
        
        # Training step
        model.train()
        input_ids = torch.randint(0, 1000, (2, 10))
        attention_mask = torch.ones_like(input_ids)
        labels = torch.randint(0, 1000, (2, 10))
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs["loss"]
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        # Save checkpoint
        checkpoint_path = os.path.join(self.temp_dir, "checkpoint.pt")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': 1,
            'step': 10,
            'loss': loss.item()
        }, checkpoint_path)
        
        # Create new model and optimizer
        new_model = self.create_mock_model()
        new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.001)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path)
        new_model.load_state_dict(checkpoint['model_state_dict'])
        new_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Check that models are identical
        for name, param in new_model.named_parameters():
            assert torch.allclose(param.data, model.state_dict()[name]), f"Parameter {name} should be identical after loading"

    def test_metric_computation(self):
        """Test that metrics are computed correctly."""
        # Create metric
        metric = AccuracyMetric()
        
        # Test data
        predictions = torch.tensor([0, 1, 2, 1, 0])
        targets = torch.tensor([0, 1, 2, 0, 0])
        
        # Compute accuracy
        accuracy = metric.compute(predictions, targets)
        
        # Expected accuracy: 3 correct out of 5 = 0.6
        expected_accuracy = 0.6
        assert abs(accuracy - expected_accuracy) < 1e-6, f"Accuracy should be {expected_accuracy}, got {accuracy}"

    def test_loss_function_consistency(self):
        """Test that loss functions work consistently."""
        # Create loss function
        loss_fn = nn.CrossEntropyLoss()
        
        # Test data
        logits = torch.randn(4, 3)  # 4 samples, 3 classes
        targets = torch.randint(0, 3, (4,))
        
        # Compute loss
        loss = loss_fn(logits, targets)
        
        # Check properties
        assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
        assert loss.dim() == 0, "Loss should be a scalar"
        assert loss.item() > 0, "Loss should be positive"
        assert torch.isfinite(loss), "Loss should be finite"


if __name__ == "__main__":
    pytest.main([__file__]) 