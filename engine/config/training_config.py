import json
import os
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from transformers import LoraConfig, TrainingArguments
import torch

@dataclass
class TrainingConfig:
    rank: int = 64
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = False
    resume_checkpoint: Optional[str] = None
    merge: bool = False
    export_quant: str = "q8_0"
    clear_cache: bool = False

def generate_lora_config(config: TrainingConfig):
    lora_config = LoraConfig(
        r=config.rank,
        lora_alpha=config.rank * 2,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # Write to file
    Path("config/lora_config.json").write_text(json.dumps(lora_config.to_dict(), indent=2))
    print(f"✓ LoRA config written to config/lora_config.json (rank={config.rank})")
    return lora_config

def generate_deepspeed_config(config: TrainingConfig):
    ds_config = {
        "zero_optimization": {
            "stage": 2,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True
            },
            "allgather_partitions": True,
            "allgather_bucket_size": 2e8,
            "reduce_scatter": True,
            "reduce_bucket_size": 2e8,
            "overlap_comm": True,
            "contiguous_gradients": True
        },
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "wall_clock_breakdown": False
    }
    
    # Write to file
    Path("config/ds_zero2.json").write_text(json.dumps(ds_config, indent=2))
    print("✓ DeepSpeed ZeRO-2 config written to config/ds_zero2.json")
    return ds_config

def generate_training_args(config: TrainingConfig):
    # Set environment variables
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path("cache/torch_compile").absolute())
    os.environ["TORCH_COMPILE_MODE"] = "reduce-overhead"
    
    training_args = TrainingArguments(
        bf16=True,
        tf32=True,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_torch_fused",
        dataloader_num_workers=14,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=4,
        torch_compile=True,
        torch_compile_backend="inductor",
        deepspeed="config/ds_zero2.json",
        num_train_epochs=config.epochs,
        output_dir="adapters/bf16_r64",
        logging_dir="logs",
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        evaluation_strategy="steps",
        eval_steps=500,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=None,
    )
    
    return training_args

def main():
    # This function should be called from run_finetune.py with parsed args
    print("Training configuration generator initialized")
    # Actual logic will be called from main script after parsing arguments
    return True

if __name__ == "__main__":
    main()