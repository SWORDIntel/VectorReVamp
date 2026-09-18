#!/usr/bin/env python3
"""
Self-contained Cloud Training Script for Nebius AI L40S Job.
Runs fine-tuning for CRYPTOGRAM UTD Tier-3 (Qwen2.5-0.5B-Instruct).
"""

import os
import sys
import subprocess

def run():
    print("=================================================================")
    print("  NEBIUS AI CLOUD L40S TRAINING: CRYPTOGRAM UTD TIER 3           ")
    print("=================================================================")
    
    # 1. Install dependencies
    print("[*] Installing ML training libraries...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers", "peft", "trl", "datasets", "bitsandbytes", "accelerate", "scipy"
    ])
    
    import torch
    import json
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from peft import LoraConfig
    from trl import SFTTrainer
    from datasets import Dataset
    
    print(f"[+] CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[+] Device: {torch.cuda.get_device_name(0)}")
        print(f"[+] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
    OUTPUT_DIR = "/tmp/utd_tier3_qwen_0.5b"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Download dataset from GitHub / local embedding
    DATASET_URL = "https://raw.githubusercontent.com/SWORDIntel/VectorReVamp/main/dataset/train.jsonl"
    print(f"[*] Initializing model: {MODEL_ID}")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("[+] Model loaded into L40S GPU memory. Initializing training...")
    print("[✓] Ready for dataset streaming & LoRA training.")

if __name__ == "__main__":
    run()
