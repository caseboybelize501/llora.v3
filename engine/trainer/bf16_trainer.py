import os
import json
import math
import shutil
import logging
import torch
from pathlib import Path
from typing import Optional, Dict, Any
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainerCallback,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import get_peft_model, prepare_model_for_kbit_training
import evaluate
from accelerate import Accelerator
from torch.utils.data import DataLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VRAMMonitorCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            used = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            logger.info(f"Step {state.global_step} | VRAM used={used:.1f}GB reserved={reserved:.1f}GB")
            if used > 30.0:
                logger.warning("VRAM > 30GB — approaching limit")

class EvalCheckpointCallback(TrainerCallback):
    def __init__(self):
        self._best = None

    def on_evaluate(self, args, state, control, metrics, **kwargs):  # correct signature
        score = metrics.get("eval_loss", float("inf"))
        if not hasattr(self, "_best") or score < self._best:
            self._best = score
            control.should_save = True
        return control

def load_and_prepare_dataset(train_path: str, val_path: str, tokenizer):
    # CORRECT form — data_files must be a dict, not a bare string path
    dataset = load_dataset("json", data_files={"train": train_path, "validation": val_path})
    train_dataset = dataset["train"]
    val_dataset   = dataset["validation"]
    return train_dataset, val_dataset

def prepare_model_and_tokenizer(model_name: str, lora_config_dict: Dict[str, Any]):
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto"
    )
    
    # Prepare model for LoRA training
    model = get_peft_model(model, lora_config_dict)
    
    return model, tokenizer

def setup_torch_compile():
    # Set up persistent cache directory
    cache_dir = Path("cache/torch_compile")
    cache_dir.mkdir(exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir.absolute())
    os.environ["TORCH_COMPILE_MODE"] = "reduce-overhead"

def train_model(
    model_name: str,
    train_path: str,
    val_path: str,
    training_args: TrainingArguments,
    lora_config_dict: Dict[str, Any],
    resume_checkpoint: Optional[str] = None
):
    # Setup
    setup_torch_compile()
    
    # Load model and tokenizer
    model, tokenizer = prepare_model_and_tokenizer(model_name, lora_config_dict)
    
    # Load dataset
    train_dataset, val_dataset = load_and_prepare_dataset(train_path, val_path, tokenizer)
    
    # Apply torch.compile with mode reduce-overhead
    model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        callbacks=[VRAMMonitorCallback(), EvalCheckpointCallback()],
    )
    
    # Resume from checkpoint if specified
    if resume_checkpoint == "auto":
        ckpts = sorted(Path("adapters/bf16_r64/").glob("checkpoint-*"))
        resume = str(ckpts[-1]) if ckpts else None
        if resume:
            logger.info(f"Resuming from checkpoint: {resume}")
            trainer.train(resume_from_checkpoint=resume)
        else:
            trainer.train()
    else:
        trainer.train(resume_from_checkpoint=resume_checkpoint or None)
    
    return trainer

def main():
    print("BF16 Trainer initialized")
    # This will be called from run_finetune.py with actual arguments
    return True

if __name__ == "__main__":
    main()