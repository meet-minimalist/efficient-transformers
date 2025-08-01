"""
Data collator components for the training system.
"""

import torch
from typing import Any, Dict, List
from abc import ABC, abstractmethod


class BaseDataCollator(ABC):
    """Base class for all data collators."""
    
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        
    @abstractmethod
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate a batch of data."""
        pass


class DefaultDataCollator(BaseDataCollator):
    """Default data collator that stacks tensors."""
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate batch by stacking tensors."""
        collated = {}
        
        # Get all keys from the first item
        keys = batch[0].keys()
        
        for key in keys:
            if key == "labels" and isinstance(batch[0][key], int):
                # Handle classification labels
                collated[key] = torch.tensor([item[key] for item in batch])
            else:
                # Handle sequence data
                collated[key] = torch.tensor([item[key] for item in batch])
                
        return collated


class PackedDataCollator(BaseDataCollator):
    """Data collator for packed sequences."""
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate batch for packed sequences."""
        # For packed sequences, we need to handle variable lengths
        max_length = max(len(item["input_ids"]) for item in batch)
        
        collated = {}
        keys = batch[0].keys()
        
        for key in keys:
            if key == "labels" and isinstance(batch[0][key], int):
                # Handle classification labels
                collated[key] = torch.tensor([item[key] for item in batch])
            else:
                # Pad sequences to max length
                padded_sequences = []
                for item in batch:
                    seq = item[key]
                    if len(seq) < max_length:
                        # Pad with appropriate values
                        if key == "input_ids":
                            pad_value = 0  # pad token id
                        elif key == "labels":
                            pad_value = -100  # ignore index
                        else:
                            pad_value = 0
                        seq = seq + [pad_value] * (max_length - len(seq))
                    padded_sequences.append(seq)
                collated[key] = torch.tensor(padded_sequences)
                
        return collated


class DynamicPaddingDataCollator(BaseDataCollator):
    """Data collator with dynamic padding."""
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate batch with dynamic padding to the longest sequence in the batch."""
        # Find the longest sequence in this batch
        max_length = max(len(item["input_ids"]) for item in batch)
        
        collated = {}
        keys = batch[0].keys()
        
        for key in keys:
            if key == "labels" and isinstance(batch[0][key], int):
                # Handle classification labels
                collated[key] = torch.tensor([item[key] for item in batch])
            else:
                # Pad sequences to the longest in this batch
                padded_sequences = []
                for item in batch:
                    seq = item[key]
                    if len(seq) < max_length:
                        # Pad with appropriate values
                        if key == "input_ids":
                            pad_value = 0  # pad token id
                        elif key == "labels":
                            pad_value = -100  # ignore index
                        else:
                            pad_value = 0
                        seq = seq + [pad_value] * (max_length - len(seq))
                    padded_sequences.append(seq)
                collated[key] = torch.tensor(padded_sequences)
                
        return collated


class SequenceClassificationDataCollator(BaseDataCollator):
    """Data collator specifically for sequence classification tasks."""
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate batch for sequence classification."""
        # For sequence classification, we need to handle labels properly
        collated = {}
        
        # Handle input_ids and attention_mask
        max_length = max(len(item["input_ids"]) for item in batch)
        
        input_ids = []
        attention_mask = []
        labels = []
        
        for item in batch:
            seq = item["input_ids"]
            if len(seq) < max_length:
                seq = seq + [0] * (max_length - len(seq))  # pad with 0
            input_ids.append(seq)
            
            # Create attention mask
            mask = [1] * len(item["input_ids"]) + [0] * (max_length - len(item["input_ids"]))
            attention_mask.append(mask)
            
            # Handle labels
            labels.append(item["labels"])
            
        collated["input_ids"] = torch.tensor(input_ids)
        collated["attention_mask"] = torch.tensor(attention_mask)
        collated["labels"] = torch.tensor(labels)
        
        return collated


# Register data collators with the registry
from ..core.component_registry import registry

registry.register_data_collator("default", DefaultDataCollator)
registry.register_data_collator("packed", PackedDataCollator)
registry.register_data_collator("dynamic_padding", DynamicPaddingDataCollator)
registry.register_data_collator("sequence_classification", SequenceClassificationDataCollator) 