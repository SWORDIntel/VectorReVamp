#!/usr/bin/env python3
"""
Tier-3 UTD Fine-Tuning Engine for Qwen/Qwen2.5-0.5B-Instruct.
Optimized for lightweight inference (~500MB VRAM / AVX2 CPU deployment).
Compatible with local execution and Nebius Cloud NVIDIA L40S instances.
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Prevent tokenizers parallelism deadlock
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = Path("/home/john/Documents/VectorReVamp")
TRAIN_FILE = BASE_DIR / "dataset" / "train.jsonl"
VAL_FILE = BASE_DIR / "dataset" / "val.jsonl"
TEST_FILE = BASE_DIR / "dataset" / "test.jsonl"

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = BASE_DIR / "models" / "utd_tier3_qwen_0.5b"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def format_chatml_sample(sample: dict) -> str:
    """Format sample into Qwen ChatML prompt structure."""
    instruction = sample.get("instruction", "")
    user_input = sample.get("input", "")
    output_raw = sample.get("output", "")
    if isinstance(output_raw, dict):
        output_str = json.dumps(output_raw, ensure_ascii=False)
    else:
        output_str = str(output_raw)

    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{user_input}<|im_end|>\n"
        f"<|im_start|>assistant\n{output_str}<|im_end|>"
    )


def train_tier3(epochs: int = 3, batch_size: int = 32, lr: float = 3e-4, dry_run: bool = False):
    print("=================================================================")
    print("  CRYPTOGRAM TIER-3 TRAINING HARNESS (Qwen2.5-0.5B-Instruct)     ")
    print("=================================================================")
    print(f"  • Model Target:      {MODEL_ID}")
    print(f"  • Deployment Tier:   Tier 3 (CPU AVX2 / ~500MB VRAM)")
    print(f"  • Training Dataset:  {TRAIN_FILE}")
    print(f"  • Validation Set:    {VAL_FILE}")
    print(f"  • Checkpoint Output: {OUTPUT_DIR}")
    print(f"  • Epochs:            {epochs}")
    print(f"  • Batch Size:        {batch_size}")
    print(f"  • Learning Rate:     {lr}")
    print("=================================================================")

    if dry_run:
        print("[*] Validating dataset records for Tier 3 training...")
        with open(TRAIN_FILE, "r", encoding="utf-8") as f:
            train_count = sum(1 for line in f if line.strip())
        with open(VAL_FILE, "r", encoding="utf-8") as f:
            val_count = sum(1 for line in f if line.strip())
        with open(TEST_FILE, "r", encoding="utf-8") as f:
            test_count = sum(1 for line in f if line.strip())

        print(f"[✓] Train samples: {train_count:,d}")
        print(f"[✓] Val samples:   {val_count:,d}")
        print(f"[✓] Test samples:  {test_count:,d}")
        print("[✓] ChatML formatting sample test:")
        sample = {"instruction": "System Instruction", "input": "Hello world", "output": "{\"result\": \"Safe\"}"}
        print("-----------------------------------------------------------------")
        print(format_chatml_sample(sample))
        print("-----------------------------------------------------------------")
        print("[✓] Tier 3 Training configuration verified and ready.")
        return

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from peft import LoraConfig, get_peft_model
        from trl import SFTTrainer
        from datasets import Dataset
    except ImportError as e:
        print(f"[-] Missing ML dependencies: {e}")
        print("    Install: pip install torch transformers peft trl datasets bitsandbytes accelerate")
        sys.exit(1)

    # 1. Load Data
    print("[*] Preparing datasets...")
    train_records = []
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                train_records.append({"text": format_chatml_sample(json.loads(line.strip()))})

    val_records = []
    with open(VAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                val_records.append({"text": format_chatml_sample(json.loads(line.strip()))})

    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records)
    print(f"[+] Loaded {len(train_ds)} train & {len(val_ds)} val samples.")

    # 2. Tokenizer & Base Model
    print(f"[*] Loading tokenizer and weights for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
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
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=2,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        fp16=False,
        bf16=(dtype == torch.bfloat16),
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
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args
    )

    print("[*] Starting Tier 3 training loop...")
    trainer.train()

    print(f"[+] Saving model and tokenizer to {OUTPUT_DIR}...")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print("[✓] Tier 3 model training completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CRYPTOGRAM Tier-3 Training Runner")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset and configuration only")

    args = parser.parse_args()
    train_tier3(args.epochs, args.batch_size, args.lr, args.dry_run)
