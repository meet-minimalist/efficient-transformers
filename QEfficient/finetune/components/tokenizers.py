"""
Tokenizer components for the training system.
"""

from transformers import AutoTokenizer

# Register tokenizers with the registry
from ..core.component_registry import registry

registry.register_tokenizer("AutoTokenizer", AutoTokenizer) 