"""
Model architecture for the modular training system.
Provides BaseModel abstract class and specialized implementations.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from .component_registry import registry

logger = logging.getLogger(__name__)


class BaseModel(ABC, nn.Module):
    """
    Abstract base class for all models in the training system.
    Provides common interface and functionality for different model types.
    """

    def __init__(self, model_name: str, **kwargs):
        """
        Initialize the base model.
        
        Args:
            model_name: Name or identifier for the model
            **kwargs: Additional model-specific parameters
        """
        super().__init__()
        self.model_name = model_name
        self.model_config = kwargs
        self._model = None
        self._tokenizer = None
        
    @abstractmethod
    def load_model(self) -> nn.Module:
        """
        Load and return the underlying model.
        
        Returns:
            The loaded model (nn.Module)
        """
        pass
    
    @abstractmethod
    def load_tokenizer(self) -> Any:
        """
        Load and return the tokenizer.
        
        Returns:
            The loaded tokenizer
        """
        pass
    
    def forward(self, *args, **kwargs):
        """Forward pass through the model."""
        if self._model is None:
            self._model = self.load_model()
        return self._model(*args, **kwargs)
    
    def get_tokenizer(self):
        """Get the tokenizer for this model."""
        if self._tokenizer is None:
            self._tokenizer = self.load_tokenizer()
        return self._tokenizer
    
    def resize_token_embeddings(self, new_num_tokens: int) -> None:
        """Resize token embeddings if the model supports it."""
        if self._model is None:
            self._model = self.load_model()
        
        if hasattr(self._model, 'resize_token_embeddings'):
            self._model.resize_token_embeddings(new_num_tokens)
        else:
            logger.warning(f"Model {self.model_name} does not support token embedding resizing")
    
    def get_input_embeddings(self):
        """Get input embeddings if the model supports it."""
        if self._model is None:
            self._model = self.load_model()
        
        if hasattr(self._model, 'get_input_embeddings'):
            return self._model.get_input_embeddings()
        else:
            logger.warning(f"Model {self.model_name} does not support getting input embeddings")
            return None
    
    def parameters(self, recurse: bool = True):
        """Get model parameters."""
        if self._model is None:
            self._model = self.load_model()
        return self._model.parameters(recurse=recurse)
    
    def named_parameters(self, prefix: str = '', recurse: bool = True):
        """Get named model parameters."""
        if self._model is None:
            self._model = self.load_model()
        return self._model.named_parameters(prefix=prefix, recurse=recurse)
    
    def state_dict(self, *args, **kwargs):
        """Get model state dict."""
        if self._model is None:
            self._model = self.load_model()
        return self._model.state_dict(*args, **kwargs)
    
    def load_state_dict(self, state_dict, *args, **kwargs):
        """Load model state dict."""
        if self._model is None:
            self._model = self.load_model()
        return self._model.load_state_dict(state_dict, *args, **kwargs)
    
    def to(self, device):
        """Move model to device."""
        if self._model is None:
            self._model = self.load_model()
        return self._model.to(device)
    
    def train(self, mode: bool = True):
        """Set training mode."""
        if self._model is None:
            self._model = self.load_model()
        return self._model.train(mode)
    
    def eval(self):
        """Set evaluation mode."""
        if self._model is None:
            self._model = self.load_model()
        return self._model.eval()


class HFModel(BaseModel):
    """
    Hugging Face model wrapper that uses AutoModel classes.
    Supports both causal language models and sequence classification models.
    """
    
    def __init__(self, model_name: str, task_type: str = "causal_lm", **kwargs):
        """
        Initialize HF model.
        
        Args:
            model_name: Hugging Face model name or path
            task_type: Type of task ("causal_lm" or "sequence_classification")
            **kwargs: Additional model parameters
        """
        super().__init__(model_name, **kwargs)
        self.task_type = task_type
        self.tokenizer_name = kwargs.get('tokenizer_name', model_name)
        
    def load_model(self) -> nn.Module:
        """Load Hugging Face model based on task type."""
        logger.info(f"Loading Hugging Face model: {self.model_name} for task: {self.task_type}")
        
        # Download model if needed
        from QEfficient.utils._utils import hf_download
        pretrained_model_path = hf_download(
            self.model_name,
            ignore_patterns=["*.txt", "*.onnx", "*.ot", "*.md", "*.tflite", "*.pdf", "*.msgpack", "*.h5", "*.pth"],
        )
        
        # Load model based on task type
        if self.task_type == "sequence_classification":
            model = AutoModelForSequenceClassification.from_pretrained(
                pretrained_model_path,
                **self.model_config
            )
        else:  # causal_lm
            from ..utils.device_map import get_device_map
            device_map = get_device_map(self.model_config)
            model = AutoModelForCausalLM.from_pretrained(
                pretrained_model_path,
                device_map=device_map,
                **self.model_config
            )
        
        return model
    
    def load_tokenizer(self) -> AutoTokenizer:
        """Load Hugging Face tokenizer."""
        logger.info(f"Loading tokenizer: {self.tokenizer_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        
        # Set pad token if not present
        if not tokenizer.pad_token_id:
            tokenizer.pad_token_id = tokenizer.eos_token_id
            
        return tokenizer


class CustomModel(BaseModel):
    """
    Custom PyTorch model wrapper for user-defined nn.Module models.
    """
    
    def __init__(self, model_name: str, model_class: type, tokenizer_class: type = None, **kwargs):
        """
        Initialize custom model.
        
        Args:
            model_name: Name identifier for the model
            model_class: The nn.Module class to instantiate
            tokenizer_class: Optional tokenizer class
            **kwargs: Additional model parameters
        """
        super().__init__(model_name, **kwargs)
        self.model_class = model_class
        self.tokenizer_class = tokenizer_class
        
    def load_model(self) -> nn.Module:
        """Instantiate the custom model."""
        logger.info(f"Loading custom model: {self.model_name}")
        
        try:
            model = self.model_class(**self.model_config)
            return model
        except Exception as e:
            raise ValueError(f"Failed to instantiate custom model {self.model_name}: {e}")
    
    def load_tokenizer(self) -> Any:
        """Load custom tokenizer if provided."""
        if self.tokenizer_class is None:
            raise ValueError(f"No tokenizer class provided for custom model {self.model_name}")
        
        logger.info(f"Loading custom tokenizer for: {self.model_name}")
        
        try:
            tokenizer = self.tokenizer_class(**self.model_config)
            return tokenizer
        except Exception as e:
            raise ValueError(f"Failed to instantiate custom tokenizer for {self.model_name}: {e}")


class ModelFactory:
    """
    Factory for creating model instances based on configuration.
    """
    
    @staticmethod
    def create_model(model_config: Dict[str, Any]) -> BaseModel:
        """
        Create a model instance based on configuration.
        
        Args:
            model_config: Model configuration dictionary
            
        Returns:
            BaseModel instance
        """
        model_name = model_config.get('name')
        model_type = model_config.get('type', 'hf')  # 'hf' or 'custom'
        
        if model_type == 'hf':
            task_type = model_config.get('task_type', 'causal_lm')
            return HFModel(model_name, task_type=task_type, **model_config)
        
        elif model_type == 'custom':
            # For custom models, we need the model class to be registered
            model_class = registry.get_model(model_name)
            if model_class is None:
                raise ValueError(f"Custom model '{model_name}' not found in registry. "
                               f"Available models: {registry.list_models()}")
            
            tokenizer_class = None
            if 'tokenizer_name' in model_config:
                tokenizer_class = registry.get_tokenizer(model_config['tokenizer_name'])
            
            return CustomModel(model_name, model_class, tokenizer_class, **model_config)
        
        else:
            raise ValueError(f"Unknown model type: {model_type}. Supported types: 'hf', 'custom'")


# Register the model factory with the component registry
registry.register_model("ModelFactory", ModelFactory) 