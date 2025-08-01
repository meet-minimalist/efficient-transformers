"""
Core finetuning module providing modular and extensible training components.
"""

from .trainer import Trainer
from .config_manager import ConfigManager
from .component_registry import ComponentRegistry
from .models import BaseModel, HFModel, CustomModel, ModelFactory
from .base_trainer import BaseTrainer
from .specialized_trainers import SFTTrainer, DPOTrainer, KDTrainer, TrainerFactory
from .callbacks import (
    BaseCallback, CheckpointCallback, ConvergenceCallback, 
    MaxStepCallback, LoggingCallback, LearningRateCallback, 
    CallbackManager, CallbackState
)
from .callback_factory import CallbackFactory
from .hooks import (
    BaseHook, GradClipHook, InputTracingHook, MemoryManagementHook,
    LayerMonitoringHook, CustomHook, HookManager, HookState
)
from .hook_factory import HookFactory

__all__ = [
    "Trainer", "ConfigManager", "ComponentRegistry",
    "BaseModel", "HFModel", "CustomModel", "ModelFactory",
    "BaseTrainer", "SFTTrainer", "DPOTrainer", "KDTrainer", "TrainerFactory",
    "BaseCallback", "CheckpointCallback", "ConvergenceCallback", 
    "MaxStepCallback", "LoggingCallback", "LearningRateCallback",
    "CallbackManager", "CallbackState", "CallbackFactory",
    "BaseHook", "GradClipHook", "InputTracingHook", "MemoryManagementHook",
    "LayerMonitoringHook", "CustomHook", "HookManager", "HookState", "HookFactory"
] 