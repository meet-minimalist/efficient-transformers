"""
Enhanced example usage demonstrating the new modular architecture.
This example shows how to use the new model architecture, specialized trainers, and loss functions.
"""

import logging
from pathlib import Path
from typing import Dict, Any

from .core import (
    ConfigManager, ComponentRegistry, registry,
    BaseModel, HFModel, CustomModel, ModelFactory,
    BaseTrainer, SFTTrainer, DPOTrainer, KDTrainer, TrainerFactory
)
from .components import (
    CrossEntropyLoss, FocalLoss, LabelSmoothingLoss, KLDivergenceLoss, DPOLoss, CombinedLoss
)
from .utils.logging_utils import logger


def demonstrate_model_architecture():
    """Demonstrate the new model architecture."""
    print("=== Model Architecture Demonstration ===")
    
    # 1. Hugging Face Model
    print("\n1. Creating HFModel:")
    hf_config = {
        'name': 'meta-llama/Llama-3.2-1B',
        'type': 'hf',
        'task_type': 'causal_lm',
        'torch_dtype': 'float16'
    }
    
    hf_model = ModelFactory.create_model(hf_config)
    print(f"HFModel created: {type(hf_model).__name__}")
    print(f"Model name: {hf_model.model_name}")
    
    # 2. Custom Model (example)
    print("\n2. Creating CustomModel:")
    
    # First, register a custom model class
    class MyCustomTransformer(BaseModel):
        def load_model(self):
            # This would load your custom model
            import torch.nn as nn
            return nn.Linear(100, 10)  # Placeholder
            
        def load_tokenizer(self):
            # This would load your custom tokenizer
            return None  # Placeholder
    
    registry.register_model("my_custom_transformer", MyCustomTransformer)
    
    custom_config = {
        'name': 'my_custom_transformer',
        'type': 'custom',
        'hidden_size': 512,
        'num_layers': 6
    }
    
    custom_model = ModelFactory.create_model(custom_config)
    print(f"CustomModel created: {type(custom_model).__name__}")
    print(f"Model name: {custom_model.model_name}")


def demonstrate_trainer_architecture():
    """Demonstrate the new trainer architecture."""
    print("\n=== Trainer Architecture Demonstration ===")
    
    # Create a basic configuration
    config = ConfigManager()
    config.update_config({
        'model': {'name': 'meta-llama/Llama-3.2-1B', 'type': 'hf'},
        'dataset': {'name': 'alpaca_dataset'},
        'optimizer': {'name': 'adamw', 'lr': 3e-4},
        'scheduler': {'name': 'step'},
        'train_batch_size': 1,
        'num_epochs': 1,
        'device': 'cpu'  # Use CPU for demonstration
    })
    
    # 1. SFT Trainer
    print("\n1. Creating SFTTrainer:")
    config.training_method = 'sft'
    sft_trainer = TrainerFactory.create_trainer(config)
    print(f"SFTTrainer created: {type(sft_trainer).__name__}")
    
    # 2. DPO Trainer
    print("\n2. Creating DPOTrainer:")
    config.training_method = 'dpo'
    config.dpo_beta = 0.1
    dpo_trainer = TrainerFactory.create_trainer(config)
    print(f"DPOTrainer created: {type(dpo_trainer).__name__}")
    print(f"DPO beta: {dpo_trainer.beta}")
    
    # 3. KD Trainer
    print("\n3. Creating KDTrainer:")
    config.training_method = 'kd'
    config.kd_temperature = 4.0
    config.kd_alpha = 0.7
    config.teacher_model = {
        'name': 'meta-llama/Llama-3.2-7B',
        'type': 'hf'
    }
    kd_trainer = TrainerFactory.create_trainer(config)
    print(f"KDTrainer created: {type(kd_trainer).__name__}")
    print(f"KD temperature: {kd_trainer.temperature}")
    print(f"KD alpha: {kd_trainer.alpha}")


def demonstrate_loss_functions():
    """Demonstrate the new loss functions."""
    print("\n=== Loss Functions Demonstration ===")
    
    # 1. Cross Entropy Loss
    print("\n1. Cross Entropy Loss:")
    ce_loss = CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)
    print(f"CrossEntropyLoss created: {type(ce_loss).__name__}")
    print(f"Label smoothing: {ce_loss.label_smoothing}")
    
    # 2. Focal Loss
    print("\n2. Focal Loss:")
    focal_loss = FocalLoss(alpha=1.0, gamma=2.0)
    print(f"FocalLoss created: {type(focal_loss).__name__}")
    print(f"Alpha: {focal_loss.alpha}, Gamma: {focal_loss.gamma}")
    
    # 3. Label Smoothing Loss
    print("\n3. Label Smoothing Loss:")
    label_smooth_loss = LabelSmoothingLoss(smoothing=0.1)
    print(f"LabelSmoothingLoss created: {type(label_smooth_loss).__name__}")
    print(f"Smoothing: {label_smooth_loss.smoothing}")
    
    # 4. KL Divergence Loss
    print("\n4. KL Divergence Loss:")
    kl_loss = KLDivergenceLoss(temperature=4.0)
    print(f"KLDivergenceLoss created: {type(kl_loss).__name__}")
    print(f"Temperature: {kl_loss.temperature}")
    
    # 5. DPO Loss
    print("\n5. DPO Loss:")
    dpo_loss = DPOLoss(beta=0.1)
    print(f"DPOLoss created: {type(dpo_loss).__name__}")
    print(f"Beta: {dpo_loss.beta}")
    
    # 6. Combined Loss
    print("\n6. Combined Loss:")
    combined_loss = CombinedLoss(
        losses=[ce_loss, focal_loss],
        weights=[0.7, 0.3]
    )
    print(f"CombinedLoss created: {type(combined_loss).__name__}")
    print(f"Number of losses: {len(combined_loss.losses)}")


def demonstrate_configuration_examples():
    """Demonstrate different configuration examples."""
    print("\n=== Configuration Examples ===")
    
    # 1. SFT Configuration
    print("\n1. SFT Configuration:")
    sft_config = {
        'training_method': 'sft',
        'model': {
            'name': 'meta-llama/Llama-3.2-1B',
            'type': 'hf',
            'task_type': 'causal_lm'
        },
        'loss': {
            'name': 'cross_entropy',
            'label_smoothing': 0.1
        }
    }
    print("SFT config created successfully")
    
    # 2. DPO Configuration
    print("\n2. DPO Configuration:")
    dpo_config = {
        'training_method': 'dpo',
        'dpo_beta': 0.1,
        'model': {
            'name': 'meta-llama/Llama-3.2-1B',
            'type': 'hf'
        },
        'loss': {
            'name': 'dpo',
            'beta': 0.1
        }
    }
    print("DPO config created successfully")
    
    # 3. KD Configuration
    print("\n3. KD Configuration:")
    kd_config = {
        'training_method': 'kd',
        'kd_temperature': 4.0,
        'kd_alpha': 0.7,
        'model': {
            'name': 'meta-llama/Llama-3.2-1B',
            'type': 'hf'
        },
        'teacher_model': {
            'name': 'meta-llama/Llama-3.2-7B',
            'type': 'hf'
        },
        'loss': {
            'name': 'kl_divergence',
            'temperature': 4.0
        }
    }
    print("KD config created successfully")


def demonstrate_custom_components():
    """Demonstrate how to create and register custom components."""
    print("\n=== Custom Components Demonstration ===")
    
    # 1. Custom Loss Function
    print("\n1. Custom Loss Function:")
    
    class CustomFocalLoss(BaseLossFunction):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.alpha = kwargs.get('alpha', 1.0)
            self.gamma = kwargs.get('gamma', 2.0)
            
        def forward(self, outputs, targets, **kwargs):
            # Simplified implementation
            return torch.tensor(0.5)  # Placeholder
    
    registry.register_loss_function("custom_focal", CustomFocalLoss)
    print("Custom focal loss registered successfully")
    
    # 2. Custom Model
    print("\n2. Custom Model:")
    
    class CustomTransformer(BaseModel):
        def __init__(self, model_name: str, **kwargs):
            super().__init__(model_name, **kwargs)
            self.hidden_size = kwargs.get('hidden_size', 512)
            
        def load_model(self):
            import torch.nn as nn
            return nn.Linear(self.hidden_size, 10)  # Placeholder
            
        def load_tokenizer(self):
            return None  # Placeholder
    
    registry.register_model("custom_transformer", CustomTransformer)
    print("Custom transformer model registered successfully")
    
    # 3. Custom Trainer
    print("\n3. Custom Trainer:")
    
    class CustomTrainer(BaseTrainer):
        def compute_loss(self, batch, outputs):
            # Custom loss computation
            return torch.tensor(0.5)  # Placeholder
            
        def compute_metrics(self, batch, outputs, loss):
            # Custom metrics computation
            return {'custom_metric': 0.8}
    
    # Note: TrainerFactory would need to be extended to support custom trainers
    print("Custom trainer created successfully")


def demonstrate_registry_functionality():
    """Demonstrate the component registry functionality."""
    print("\n=== Component Registry Demonstration ===")
    
    # List all registered components
    print("\nRegistered Optimizers:")
    print(registry.list_optimizers())
    
    print("\nRegistered Schedulers:")
    print(registry.list_schedulers())
    
    print("\nRegistered Datasets:")
    print(registry.list_datasets())
    
    print("\nRegistered Models:")
    print(registry.list_models())
    
    print("\nRegistered Loss Functions:")
    print(registry.list_loss_functions())
    
    print("\nRegistered Metrics:")
    print(registry.list_metrics())


def main():
    """Main demonstration function."""
    print("Enhanced Modular Fine-tuning System Demonstration")
    print("=" * 60)
    
    try:
        # Demonstrate all features
        demonstrate_model_architecture()
        demonstrate_trainer_architecture()
        demonstrate_loss_functions()
        demonstrate_configuration_examples()
        demonstrate_custom_components()
        demonstrate_registry_functionality()
        
        print("\n" + "=" * 60)
        print("All demonstrations completed successfully!")
        print("\nKey Features Demonstrated:")
        print("✓ Model Architecture (BaseModel, HFModel, CustomModel)")
        print("✓ Trainer Architecture (SFTTrainer, DPOTrainer, KDTrainer)")
        print("✓ Modular Loss Functions")
        print("✓ Component Registry")
        print("✓ Configuration Management")
        print("✓ Custom Component Registration")
        
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        logging.exception("Demonstration failed")


if __name__ == "__main__":
    main() 