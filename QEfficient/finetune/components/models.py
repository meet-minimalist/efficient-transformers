"""
Model components for the training system.
"""

from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

# Register models with the registry
from ..core.component_registry import registry

registry.register_model("AutoModelForCausalLM", AutoModelForCausalLM)
registry.register_model("AutoModelForSequenceClassification", AutoModelForSequenceClassification) 