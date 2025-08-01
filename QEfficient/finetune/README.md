# Modular Fine-tuning System

This directory contains a refactored, modular fine-tuning system that provides a clean, extensible, and maintainable architecture for training language models.

## Architecture Overview

The new system is built around several key principles:

1. **Modularity**: Each component (optimizer, scheduler, dataset, etc.) is self-contained and can be easily swapped
2. **Extensibility**: New components can be added without modifying existing code
3. **Configuration-driven**: All training parameters are managed through a centralized configuration system
4. **Separation of concerns**: Training logic is separated from component creation and management

## Key Components

### 1. Component Registry
The `ComponentRegistry` manages all available training components. It allows you to register and retrieve optimizers, schedulers, datasets, loss functions, etc.

### 2. Configuration Manager
The `ConfigManager` handles all configuration loading, validation, and management with support for YAML/JSON files and command-line overrides.

### 3. Model Architecture
- **BaseModel**: Abstract base class for all models
- **HFModel**: Hugging Face model wrapper using AutoModel classes
- **CustomModel**: Custom PyTorch model wrapper for user-defined models
- **ModelFactory**: Factory for creating model instances based on configuration

### 4. Trainer Architecture
- **BaseTrainer**: Abstract base class with common training functionality
- **SFTTrainer**: Supervised Fine-Tuning trainer for standard language modeling
- **DPOTrainer**: Direct Preference Optimization trainer for preference-based training
- **KDTrainer**: Knowledge Distillation trainer for model compression
- **TrainerFactory**: Factory for creating trainer instances based on training method

### 5. Loss Functions
Modular loss functions that can be injected into any trainer:
- **CrossEntropyLoss**: Standard cross-entropy loss
- **FocalLoss**: Focal loss for class imbalance
- **LabelSmoothingLoss**: Label smoothing for better generalization
- **KLDivergenceLoss**: KL divergence for knowledge distillation
- **DPOLoss**: Direct Preference Optimization loss
- **CombinedLoss**: Combined multiple loss functions

## Usage Examples

### Basic Usage
```bash
# Using configuration file
python -m QEfficient.cloud.finetune_v2 --config configs/sft_example.yaml

# Using command-line arguments
python -m QEfficient.cloud.finetune_v2 \
    --model.name "meta-llama/Llama-3.2-1B" \
    --dataset.name "alpaca_dataset" \
    --optimizer.name "adamw" \
    --optimizer.lr 3e-4 \
    --training_method "sft"
```

### Training Methods

#### SFT (Supervised Fine-Tuning)
```bash
python -m QEfficient.cloud.finetune_v2 \
    --config configs/sft_example.yaml \
    --training_method "sft"
```

#### DPO (Direct Preference Optimization)
```bash
python -m QEfficient.cloud.finetune_v2 \
    --config configs/dpo_example.yaml \
    --training_method "dpo" \
    --dpo_beta 0.1
```

#### KD (Knowledge Distillation)
```bash
python -m QEfficient.cloud.finetune_v2 \
    --config configs/kd_example.yaml \
    --training_method "kd" \
    --kd_temperature 4.0 \
    --kd_alpha 0.7
```

### Advanced Usage
```bash
# Using advanced configuration with custom components
python -m QEfficient.cloud.finetune_v2 \
    --config configs/finetune_advanced.yaml \
    --optimizer.name "lion" \
    --scheduler.name "custom_cosine" \
    --enable_ddp
```

## Available Components

### Optimizers
- `adamw`: AdamW optimizer (default)
- `adam`: Adam optimizer
- `sgd`: SGD optimizer
- `lion`: Lion optimizer
- `adafactor`: AdaFactor optimizer

### Schedulers
- `step`: Step learning rate scheduler
- `cosine`: Cosine annealing scheduler
- `linear`: Linear scheduler
- `exponential`: Exponential scheduler
- `custom_cosine`: Custom cosine with warmup
- `polynomial`: Polynomial scheduler

### Datasets
- `alpaca_dataset`: Alpaca instruction dataset
- `custom_dataset`: Custom dataset for user-defined data
- `gsm8k_dataset`: GSM8K math reasoning dataset
- `imdb_dataset`: IMDB sentiment analysis dataset
- `grammar_dataset`: Grammar correction dataset

### Loss Functions
- `cross_entropy`: Standard cross-entropy loss (default)
- `focal`: Focal loss for class imbalance
- `label_smoothing`: Label smoothing for better generalization
- `kl_divergence`: KL divergence for knowledge distillation
- `dpo`: Direct Preference Optimization loss
- `combined`: Combined multiple loss functions

## Adding New Components

### Adding a New Optimizer
```python
from QEfficient.finetune.components.optimizers import BaseOptimizer
from QEfficient.finetune.core.component_registry import registry

class MyCustomOptimizer(BaseOptimizer):
    def _create_optimizer(self):
        return MyOptimizer(self.model_params, **self.kwargs)

registry.register_optimizer("my_optimizer", MyCustomOptimizer)
```

### Adding a New Dataset
```python
from QEfficient.finetune.components.datasets import BaseDataset
from QEfficient.finetune.core.component_registry import registry

class MyCustomDataset(BaseDataset):
    def _load_data(self):
        return self._load_my_data()
        
    def __getitem__(self, index):
        return self._process_item(self.data[index])

registry.register_dataset("my_dataset", MyCustomDataset)
```

### Adding a New Loss Function
```python
from QEfficient.finetune.components.loss_functions import BaseLossFunction
from QEfficient.finetune.core.component_registry import registry

class MyCustomLoss(BaseLossFunction):
    def forward(self, outputs, targets, **kwargs):
        # Implement your custom loss computation
        return computed_loss

registry.register_loss_function("my_loss", MyCustomLoss)
```

### Adding a Custom Model
```python
from QEfficient.finetune.core.models import BaseModel
from QEfficient.finetune.core.component_registry import registry

class MyCustomModel(BaseModel):
    def load_model(self):
        # Implement your custom model loading
        return my_model
        
    def load_tokenizer(self):
        # Implement your custom tokenizer loading
        return my_tokenizer

registry.register_model("my_model", MyCustomModel)
```

### Adding a New Trainer
```python
from QEfficient.finetune.core.base_trainer import BaseTrainer
from QEfficient.finetune.core.component_registry import registry

class MyCustomTrainer(BaseTrainer):
    def compute_loss(self, batch, outputs):
        # Implement your custom loss computation
        return loss
        
    def compute_metrics(self, batch, outputs, loss):
        # Implement your custom metrics computation
        return metrics

# Register with TrainerFactory
from QEfficient.finetune.core.specialized_trainers import TrainerFactory
TrainerFactory.register_trainer("my_method", MyCustomTrainer)
```

## Configuration File Format

```yaml
# Model configuration
model:
  name: "meta-llama/Llama-3.2-1B"
  torch_dtype: "float16"
  use_cache: false

# Dataset configuration
dataset:
  name: "alpaca_dataset"
  data_path: "alpaca_data.json"
  train_split: 0.95

# Optimizer configuration
optimizer:
  name: "adamw"
  lr: 3e-4
  weight_decay: 0.0

# Training parameters
train_batch_size: 1
num_epochs: 1
device: "qaic"
```

## Benefits

1. **Easier Testing**: Each component can be tested independently
2. **Better Maintainability**: Clear separation of concerns
3. **Enhanced Extensibility**: Easy to add new components
4. **Improved Configuration**: Centralized and validated configuration
5. **Better Error Handling**: Component-specific error messages

## Migration from Legacy System

The new system is designed to be backward compatible. To migrate:

1. Update imports to use new core components
2. Convert configuration to new format
3. Register any custom components

## Troubleshooting

### Common Issues
1. **Component not found**: Ensure the component is registered with the registry
2. **Configuration validation failed**: Check the configuration file format
3. **Import errors**: Make sure all dependencies are installed

### Debug Mode
```bash
python -m QEfficient.cloud.finetune_v2 --log_level DEBUG --config config.yaml
```