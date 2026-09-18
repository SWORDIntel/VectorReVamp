#!/usr/bin/env python3
"""
NVIDIA L40S Fine-Tuning Script for CRYPTOGRAM Universal Threat Detector (UTD).
Optimized for 48GB GDDR6 L40S GPU instances (e.g. Nebius Cloud / Lambda / AWS).
Supports Tier-1 (Llama-3.2-3B), Tier-2 (Llama-3.2-1B), and Tier-3 (Qwen-2.5-0.5B).
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Set tokenizers parallelism to avoid deadlocks
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = Path("/home/john/Documents/VectorReVamp")
TRAIN_FILE = BASE_DIR / "dataset" / "train.jsonl"
VAL_FILE = BASE_DIR / "dataset" / "val.jsonl"
OUTPUT_MODELS_DIR = BASE_DIR / "models"
OUTPUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIGS = {
    "tier1": {
        "name": "meta-llama/Llama-3.2-3B-Instruct",
        "description": "Tier 1: High accuracy for ≥2GB VRAM / NPU / Server",
        "batch_size": 16,
        "max_seq_length": 1024,
        "lr": 2e-4
    },
    "tier2": {
        "name": "meta-llama/Llama-3.2-1B-Instruct",
        "description": "Tier 2: Balanced lightweight for ≥1GB VRAM Dedicated GPUs",
        "batch_size": 32,
        "max_seq_length": 1024,
        "lr": 2e-4
    },
    "tier3": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "description": "Tier 3: Ultra-lightweight for CPU AVX2 / ~500MB VRAM",
        "batch_size": 64,
        "max_seq_length": 512,
        "lr": 3e-4
    }
}


def format_chat_prompt(sample: dict) -> str:
    """Format sample into instruction-tuning prompt structure."""
    instruction = sample.get("instruction", "")
    user_input = sample.get("input", "")
    output_raw = sample.get("output", "")
    if isinstance(output_raw, dict):
        output_str = json.dumps(output_raw)
    else:
        output_str = str(output_raw)

    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{user_input}<|im_end|>\n"
        f"<|im_start|>assistant\n{output_str}<|im_end|>"
    )


def run_training(tier: str, epochs: int, dry_run: bool):
    cfg = MODEL_CONFIGS.get(tier)
    if not cfg:
        print(f"Error: Unknown tier '{tier}'. Choose from: {list(MODEL_CONFIGS.keys())}")
        sys.exit(1)

    model_id = cfg["name"]
    output_path = OUTPUT_MODELS_DIR / f"utd_{tier}_{model_id.split('/')[-1]}"

    print("=================================================================")
    print(f"  STARTING UTD FINE-TUNING ON NVIDIA L40S ({tier.upper()})")
    print("=================================================================")
    print(f"  • Base Model:       {model_id}")
    print(f"  • Description:      {cfg['description']}")
    print(f"  • Training Dataset: {TRAIN_FILE}")
    print(f"  • Validation Set:   {VAL_FILE}")
    print(f"  • Output Directory: {output_path}")
    print(f"  • Target Epochs:    {epochs}")
    print(f"  • Batch Size:       {cfg['batch_size']}")
    print(f"  • Learning Rate:    {cfg['lr']}")
    print("=================================================================")

    if dry_run:
        print("[*] Dry run mode enabled. Validating dataset integrity...")
        with open(TRAIN_FILE, "r", encoding="utf-8") as f:
            train_count = sum(1 for line in f if line.strip())
        with open(VAL_FILE, "r", encoding="utf-8") as f:
            val_count = sum(1 for line in f if line.strip())
        print(f"[✓] Train samples verified: {train_count:,d}")
        print(f"[✓] Val samples verified:   {val_count:,d}")
        print("[✓] Ready for execution on L40S instance.")
        return

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from peft import LoraConfig, get_peft_model
        from trl import SFTTrainer
        from datasets import Dataset
    except ImportError as e:
        print(f"[-] Missing training dependency: {e}")
        print("    Install via: pip install torch transformers peft trl datasets bitsandbytes accelerate")
        sys.exit(1)

    # 1. Load Datasets
    print("[*] Loading training records...")
    train_records = []
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line.strip())
                train_records.append({"text": format_chat_prompt(obj)})

    val_records = []
    with open(VAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line.strip())
                val_records.append({"text": format_chat_prompt(obj)})

    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records)
    print(f"[+] Loaded {len(train_ds)} train & {len(val_ds)} val samples.")

    # 2. Tokenizer & Model
    print(f"[*] Initializing model {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    # 3. LoRA Configuration
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=2,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        fp16=False,
        bf16=True,
        save_total_limit=2,
        report_to="none"
    )

    # 5. SFT Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=cfg["max_seq_length"],
        tokenizer=tokenizer,
        args=training_args
    )

    print("[*] Launching training loop...")
    trainer.train()

    print(f"[+] Training complete. Saving LoRA adapter to {output_path}...")
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    print("[✓] Model checkpoint saved successfully.")


def main():
    parser = argparse.ArgumentParser(description="CRYPTOGRAM UTD NVIDIA L40S Fine-Tuning Runner")
    parser.add_argument("--tier", choices=["tier1", "tier2", "tier3"], default="tier2", help="Model tier to train")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset and print configuration without loading weights")

    args = parser.parse_args()
    run_training(args.tier, args.epochs, args.dry_run)


if __name__ == "__main__":
    main()
