"""
Dataset components for the training system.
"""

import json
import copy
import torch
from torch.utils.data import Dataset
from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod

from ...utils.logging_utils import logger


class BaseDataset(Dataset, ABC):
    """Base class for all datasets."""
    
    def __init__(self, tokenizer, **kwargs):
        self.tokenizer = tokenizer
        self.kwargs = kwargs
        self.data = self._load_data()
        
    @abstractmethod
    def _load_data(self):
        """Load and return the dataset."""
        pass
        
    @abstractmethod
    def __len__(self):
        """Return the length of the dataset."""
        pass
        
    @abstractmethod
    def __getitem__(self, index):
        """Return a single item from the dataset."""
        pass


class AlpacaDataset(BaseDataset):
    """Alpaca instruction dataset."""
    
    PROMPT_DICT = {
        "prompt_input": (
            "Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
        ),
        "prompt_no_input": (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Response:"
        ),
    }
    
    def _load_data(self):
        """Load Alpaca dataset."""
        data_path = self.kwargs.get('data_path', 'alpaca_data.json')
        try:
            with open(data_path, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            logger.raise_error(
                "Loading of alpaca dataset failed! Please use (wget -c https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/refs/heads/main/alpaca_data.json -P dataset/) to download the alpaca dataset.",
                FileNotFoundError,
            )
            
        # Split data for train/val
        partition = self.kwargs.get('partition', 'train')
        eval_length = int(len(data) / 20)  # 5% for evaluation
        
        if partition == "train":
            data = data[eval_length:]
        else:
            data = data[:eval_length]
            
        return data
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, index):
        IGNORE_INDEX = -100
        
        ann = self.data[index]
        if ann.get("input", "") == "":
            prompt = self.PROMPT_DICT["prompt_no_input"].format_map(ann)
        else:
            prompt = self.PROMPT_DICT["prompt_input"].format_map(ann)
            
        example = prompt + ann["output"]
        context_length = self.kwargs.get('context_length', None)
        
        prompt = torch.tensor(
            self.tokenizer.encode(prompt, max_length=context_length, pad_to_max_length=True), 
            dtype=torch.int64
        )
        example = self.tokenizer.encode(example, max_length=context_length, pad_to_max_length=True)
        example.append(self.tokenizer.eos_token_id)
        example = torch.tensor(example, dtype=torch.int64)
        
        labels = copy.deepcopy(example)
        labels[: len(prompt)] = -1
        example_mask = example.ge(0)
        label_mask = labels.ge(0)
        example[~example_mask] = 0
        labels[~label_mask] = IGNORE_INDEX

        return {
            "input_ids": example.tolist(),
            "labels": labels.tolist(),
            "attention_mask": example_mask.tolist(),
        }


class CustomDataset(BaseDataset):
    """Custom dataset for user-defined data."""
    
    def _load_data(self):
        """Load custom dataset."""
        data_path = self.kwargs.get('data_path', '')
        if not data_path:
            raise ValueError("data_path is required for CustomDataset")
            
        # Support different file formats
        if data_path.endswith('.json'):
            with open(data_path, 'r') as f:
                data = json.load(f)
        elif data_path.endswith('.jsonl'):
            data = []
            with open(data_path, 'r') as f:
                for line in f:
                    data.append(json.loads(line.strip()))
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
            
        # Split data for train/val
        partition = self.kwargs.get('partition', 'train')
        train_split = self.kwargs.get('train_split', 0.95)
        
        split_idx = int(len(data) * train_split)
        if partition == "train":
            data = data[:split_idx]
        else:
            data = data[split_idx:]
            
        return data
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, index):
        item = self.data[index]
        
        # Expect item to have 'text' field or custom format
        text = item.get('text', str(item))
        context_length = self.kwargs.get('context_length', None)
        
        # Tokenize
        tokens = self.tokenizer.encode(
            text, 
            max_length=context_length, 
            pad_to_max_length=True,
            truncation=True
        )
        
        return {
            "input_ids": tokens,
            "labels": tokens.copy(),
            "attention_mask": [1] * len(tokens)
        }


class GSM8KDataset(BaseDataset):
    """GSM8K math reasoning dataset."""
    
    def _load_data(self):
        """Load GSM8K dataset."""
        data_path = self.kwargs.get('data_path', 'gsm8k_data.json')
        try:
            with open(data_path, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            logger.raise_error(
                "Loading of GSM8K dataset failed! Please download the GSM8K dataset.",
                FileNotFoundError,
            )
            
        # Split data for train/val
        partition = self.kwargs.get('partition', 'train')
        eval_length = int(len(data) / 10)  # 10% for evaluation
        
        if partition == "train":
            data = data[eval_length:]
        else:
            data = data[:eval_length]
            
        return data
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, index):
        IGNORE_INDEX = -100
        
        item = self.data[index]
        question = item.get("question", "")
        answer = item.get("answer", "")
        
        # Format as instruction-following
        prompt = f"Question: {question}\nAnswer:"
        example = prompt + answer
        
        context_length = self.kwargs.get('context_length', None)
        
        prompt = torch.tensor(
            self.tokenizer.encode(prompt, max_length=context_length, pad_to_max_length=True), 
            dtype=torch.int64
        )
        example = self.tokenizer.encode(example, max_length=context_length, pad_to_max_length=True)
        example.append(self.tokenizer.eos_token_id)
        example = torch.tensor(example, dtype=torch.int64)
        
        labels = copy.deepcopy(example)
        labels[: len(prompt)] = -1
        example_mask = example.ge(0)
        label_mask = labels.ge(0)
        example[~example_mask] = 0
        labels[~label_mask] = IGNORE_INDEX

        return {
            "input_ids": example.tolist(),
            "labels": labels.tolist(),
            "attention_mask": example_mask.tolist(),
        }


class IMDBDataset(BaseDataset):
    """IMDB sentiment analysis dataset."""
    
    def _load_data(self):
        """Load IMDB dataset."""
        data_path = self.kwargs.get('data_path', 'imdb_data.json')
        try:
            with open(data_path, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            logger.raise_error(
                "Loading of IMDB dataset failed! Please download the IMDB dataset.",
                FileNotFoundError,
            )
            
        # Split data for train/val
        partition = self.kwargs.get('partition', 'train')
        train_split = self.kwargs.get('train_split', 0.8)
        
        split_idx = int(len(data) * train_split)
        if partition == "train":
            data = data[:split_idx]
        else:
            data = data[split_idx:]
            
        return data
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, index):
        item = self.data[index]
        text = item.get("text", "")
        label = item.get("label", 0)  # 0 for negative, 1 for positive
        
        context_length = self.kwargs.get('context_length', None)
        
        # Tokenize
        tokens = self.tokenizer.encode(
            text, 
            max_length=context_length, 
            pad_to_max_length=True,
            truncation=True
        )
        
        return {
            "input_ids": tokens,
            "labels": label,
            "attention_mask": [1] * len(tokens)
        }


class GrammarDataset(BaseDataset):
    """Grammar correction dataset."""
    
    def _load_data(self):
        """Load grammar dataset."""
        data_path = self.kwargs.get('data_path', 'grammar_data.json')
        try:
            with open(data_path, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            logger.raise_error(
                "Loading of grammar dataset failed! Please download the grammar dataset.",
                FileNotFoundError,
            )
            
        # Split data for train/val
        partition = self.kwargs.get('partition', 'train')
        train_split = self.kwargs.get('train_split', 0.9)
        
        split_idx = int(len(data) * train_split)
        if partition == "train":
            data = data[:split_idx]
        else:
            data = data[split_idx:]
            
        return data
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, index):
        IGNORE_INDEX = -100
        
        item = self.data[index]
        incorrect = item.get("incorrect", "")
        correct = item.get("correct", "")
        
        # Format as instruction-following
        prompt = f"Correct the grammar in the following sentence:\n{incorrect}\nCorrected:"
        example = prompt + correct
        
        context_length = self.kwargs.get('context_length', None)
        
        prompt = torch.tensor(
            self.tokenizer.encode(prompt, max_length=context_length, pad_to_max_length=True), 
            dtype=torch.int64
        )
        example = self.tokenizer.encode(example, max_length=context_length, pad_to_max_length=True)
        example.append(self.tokenizer.eos_token_id)
        example = torch.tensor(example, dtype=torch.int64)
        
        labels = copy.deepcopy(example)
        labels[: len(prompt)] = -1
        example_mask = example.ge(0)
        label_mask = labels.ge(0)
        example[~example_mask] = 0
        labels[~label_mask] = IGNORE_INDEX

        return {
            "input_ids": example.tolist(),
            "labels": labels.tolist(),
            "attention_mask": example_mask.tolist(),
        }


# Register datasets with the registry
from ..core.component_registry import registry

registry.register_dataset("alpaca_dataset", AlpacaDataset)
registry.register_dataset("custom_dataset", CustomDataset)
registry.register_dataset("gsm8k_dataset", GSM8KDataset)
registry.register_dataset("imdb_dataset", IMDBDataset)
registry.register_dataset("grammar_dataset", GrammarDataset) 