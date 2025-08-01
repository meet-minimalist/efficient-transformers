"""
Refactored finetuning entry point using the new modular architecture.
This provides a clean, extensible interface for fine-tuning models.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any

from ..finetune.core import ConfigManager, TrainerFactory
from ..finetune.utils.logging_utils import logger


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for the new finetuning interface."""
    parser = argparse.ArgumentParser(
        description="Modular fine-tuning system for language models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration file
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file (YAML or JSON)"
    )
    
    # Model configuration
    parser.add_argument(
        "--model.name",
        type=str,
        default="meta-llama/Llama-3.2-1B",
        help="Model name or path"
    )
    parser.add_argument(
        "--model.tokenizer_name",
        type=str,
        help="Tokenizer name (defaults to model name)"
    )
    parser.add_argument(
        "--model.torch_dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="Model data type"
    )
    
    # Dataset configuration
    parser.add_argument(
        "--dataset.name",
        type=str,
        default="alpaca_dataset",
        help="Dataset name"
    )
    parser.add_argument(
        "--dataset.data_path",
        type=str,
        help="Path to dataset file"
    )
    parser.add_argument(
        "--dataset.train_split",
        type=float,
        default=0.95,
        help="Training split ratio"
    )
    
    # Optimizer configuration
    parser.add_argument(
        "--optimizer.name",
        type=str,
        default="adamw",
        choices=["adamw", "adam", "sgd", "lion", "adafactor"],
        help="Optimizer name"
    )
    parser.add_argument(
        "--optimizer.lr",
        type=float,
        default=3e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--optimizer.weight_decay",
        type=float,
        default=0.0,
        help="Weight decay"
    )
    
    # Scheduler configuration
    parser.add_argument(
        "--scheduler.name",
        type=str,
        default="step",
        choices=["step", "cosine", "linear", "exponential", "multistep", 
                "cosine_warm_restarts", "onecycle", "custom_cosine", "polynomial"],
        help="Scheduler name"
    )
    parser.add_argument(
        "--scheduler.gamma",
        type=float,
        default=0.85,
        help="Scheduler gamma (for step scheduler)"
    )
    
    # Training method
    parser.add_argument(
        "--training_method",
        type=str,
        default="sft",
        choices=["sft", "dpo", "kd"],
        help="Training method to use"
    )
    
    # Loss function configuration
    parser.add_argument(
        "--loss.name",
        type=str,
        default="cross_entropy",
        choices=["cross_entropy", "focal", "label_smoothing", "kl_divergence", "dpo", "combined"],
        help="Loss function to use"
    )
    parser.add_argument(
        "--loss.temperature",
        type=float,
        help="Temperature for loss functions that support it"
    )
    parser.add_argument(
        "--loss.alpha",
        type=float,
        help="Alpha parameter for loss functions that support it"
    )
    
    # Training configuration
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=1,
        help="Training batch size"
    )
    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=1,
        help="Validation batch size"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=1,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--context_length",
        type=int,
        help="Maximum context length"
    )
    
    # Device and distributed training
    parser.add_argument(
        "--device",
        type=str,
        default="qaic",
        choices=["cpu", "cuda", "qaic"],
        help="Device to train on"
    )
    parser.add_argument(
        "--enable_ddp",
        action="store_true",
        help="Enable distributed data parallel"
    )
    parser.add_argument(
        "--enable_pp",
        action="store_true",
        help="Enable pipeline parallelism"
    )
    parser.add_argument(
        "--num_pp_stages",
        type=int,
        default=1,
        help="Number of pipeline stages"
    )
    
    # Validation
    parser.add_argument(
        "--run_validation",
        action="store_true",
        default=True,
        help="Run validation during training"
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=100,
        help="Validation frequency (steps)"
    )
    
    # Output and logging
    parser.add_argument(
        "--output_dir",
        type=str,
        default="training_results",
        help="Output directory"
    )
    parser.add_argument(
        "--save_model",
        action="store_true",
        default=True,
        help="Save model checkpoints"
    )
    parser.add_argument(
        "--save_metrics",
        action="store_true",
        default=True,
        help="Save training metrics"
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    # PEFT configuration
    parser.add_argument(
        "--use_peft",
        action="store_true",
        default=True,
        help="Use parameter-efficient fine-tuning"
    )
    parser.add_argument(
        "--peft_method",
        type=str,
        default="lora",
        help="PEFT method"
    )
    parser.add_argument(
        "--peft_config_file",
        type=str,
        help="Path to PEFT configuration file"
    )
    
    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    return parser


def parse_args_to_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Convert parsed arguments to configuration dictionary."""
    config = {}
    
    # Convert dot notation arguments to nested structure
    for key, value in vars(args).items():
        if key == "config" or value is None:
            continue
            
        if "." in key:
            # Handle nested configuration
            parts = key.split(".")
            current = config
            for part in parts[:-1]:
                if part not in current:
                    current[part] = {}
                current = current[part]
            current[parts[-1]] = value
        else:
            config[key] = value
            
    return config


def main():
    """Main entry point for the refactored finetuning system."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Create configuration manager
    config_manager = ConfigManager()
    
    # Load configuration from file if provided
    if args.config:
        config_manager.load_config(args.config)
    
    # Update configuration with command line arguments
    config_dict = parse_args_to_config(args)
    config_manager.update_config(config_dict)
    
    # Validate configuration
    try:
        config_manager.validate_config()
    except ValueError as e:
        logger.log_rank_zero(f"Configuration validation failed: {e}", logging.ERROR)
        sys.exit(1)
    
    # Setup logging
    logger.prepare_for_logs(
        config_manager.output_dir, 
        config_manager.save_metrics, 
        config_manager.log_level
    )
    
    # Log configuration
    logger.log_rank_zero("Starting fine-tuning with configuration:")
    logger.log_rank_zero(f"Model: {config_manager.model.name}")
    logger.log_rank_zero(f"Dataset: {config_manager.dataset.name}")
    logger.log_rank_zero(f"Optimizer: {config_manager.optimizer.name}")
    logger.log_rank_zero(f"Scheduler: {config_manager.scheduler.name}")
    logger.log_rank_zero(f"Device: {config_manager.device}")
    logger.log_rank_zero(f"Batch size: {config_manager.train_batch_size}")
    logger.log_rank_zero(f"Epochs: {config_manager.num_epochs}")
    
    # Create trainer and start training
    try:
        trainer = TrainerFactory.create_trainer(config_manager)
        results = trainer.train()
        
        # Log final results
        logger.log_rank_zero("Training completed successfully!")
        logger.log_rank_zero(f"Best validation loss: {results['best_eval_loss']:.4f}")
        logger.log_rank_zero(f"Final epoch: {results['final_epoch']}")
        logger.log_rank_zero(f"Final step: {results['final_step']}")
        
        return results
        
    except Exception as e:
        logger.log_rank_zero(f"Training failed with error: {e}", logging.ERROR)
        raise


if __name__ == "__main__":
    main() 