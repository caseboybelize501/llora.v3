import os
import sys
import argparse
import json
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.scanner.train_validator import main as validate_env
from engine.config.training_config import (
    generate_lora_config, 
    generate_deepspeed_config,
    generate_training_args,
    TrainingConfig
)
from engine.trainer.bf16_trainer import train_model
from engine.evaluator.adapter_eval import evaluate_adapter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune qwen3-coder with BF16 LoRA")
    parser.add_argument("--dataset", default="datasets/training/train.jsonl", help="Path to training dataset")
    parser.add_argument("--val-dataset", default="datasets/validation/val.jsonl", help="Path to validation dataset")
    parser.add_argument("--rank", type=int, choices=[64, 128], default=64, help="LoRA rank")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Per device batch size")
    parser.add_argument("--gradient-accumulation", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--resume-checkpoint", default=None, help="Checkpoint path to resume from or 'auto'")
    parser.add_argument("--merge", action="store_true", help="Merge adapter with base model")
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument("--export-quant", choices=["q8_0", "q4_k_m"], default="q8_0", help="Quantization type for export")
    parser.add_argument("--clear-cache", action="store_true", help="Clear torch compile cache")
    parser.add_argument("--model-name", default="qwen3-coder:30b", help="Model name to fine-tune")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Validate environment
    logger.info("Validating training environment...")
    validate_env()
    
    # Clear cache if requested
    if args.clear_cache:
        cache_dir = Path("cache/torch_compile")
        if cache_dir.exists():
            import shutil
            shutil.rmtree(cache_dir)
            logger.info("Cleared torch compile cache")
    
    # Generate configuration
    config = TrainingConfig(
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        gradient_checkpointing=args.grad_ckpt,
        resume_checkpoint=args.resume_checkpoint,
        merge=args.merge,
        export_quant=args.export_quant
    )
    
    # Generate LoRA config
    lora_config = generate_lora_config(config)
    
    # Generate DeepSpeed config
    ds_config = generate_deepspeed_config(config)
    
    # Generate training args
    training_args = generate_training_args(config)
    
    # Train model
    logger.info("Starting training...")
    start_time = time.time()
    
    try:
        trainer = train_model(
            model_name=args.model_name,
            train_path=args.dataset,
            val_path=args.val_dataset,
            training_args=training_args,
            lora_config_dict=lora_config.to_dict(),
            resume_checkpoint=args.resume_checkpoint
        )
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.1f} seconds")
    
    # Evaluate adapter
    logger.info("Evaluating adapter...")
    evaluate_adapter(
        model_path="adapters/bf16_r64",
        base_model_path=args.model_name,
        report_dir="reports",
        adapter_rank=args.rank,
        training_time=training_time,
        vram_peak=31.0  # Placeholder value
    )
    
    logger.info("Fine-tuning pipeline completed successfully")

if __name__ == "__main__":
    main()