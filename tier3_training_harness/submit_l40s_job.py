import base64
import subprocess
import sys
import json
from pathlib import Path

BASE_DIR = Path("/home/john/Documents/VectorReVamp")
TRAIN_FILE = BASE_DIR / "dataset" / "train.jsonl"
VAL_FILE = BASE_DIR / "dataset" / "val.jsonl"

# Read dataset lines (first 500 high-density samples for rapid L40S convergence test)
train_samples = []
with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if line.strip() and i < 800:
            train_samples.append(json.loads(line.strip()))

val_samples = []
with open(VAL_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if line.strip() and i < 100:
            val_samples.append(json.loads(line.strip()))

train_b64 = base64.b64encode(json.dumps(train_samples).encode("utf-8")).decode("ascii")
val_b64 = base64.b64encode(json.dumps(val_samples).encode("utf-8")).decode("ascii")

REMOTE_TRAIN_SCRIPT = f"""
import os, sys, json, base64, subprocess

print("=== 1. INSTALLING ML STACK ON L40S ===")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44.0", "peft>=0.12.0", "trl>=0.9.6", "datasets>=2.20.0", "accelerate>=0.33.0"])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer
from datasets import Dataset

print("=== 2. GPU HARDWARE CHECK ===")
print("Device:", torch.cuda.get_device_name(0))
print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2), "GB")

print("=== 3. DECODING TRAINING DATASET ===")
train_raw = json.loads(base64.b64decode("{train_b64}").decode("utf-8"))
val_raw = json.loads(base64.b64decode("{val_b64}").decode("utf-8"))

def to_chatml(s):
    inst = s.get("instruction", "")
    inp = s.get("input", "")
    out = s.get("output", "")
    if isinstance(out, dict): out = json.dumps(out)
    return f"<|im_start|>system\\n{{inst}}<|im_end|>\\n<|im_start|>user\\n{{inp}}<|im_end|>\\n<|im_start|>assistant\\n{{out}}<|im_end|>"

train_ds = Dataset.from_list([{{'text': to_chatml(x)}} for x in train_raw])
val_ds = Dataset.from_list([{{'text': to_chatml(x)}} for x in val_raw])
print(f"Loaded {{len(train_ds)}} train & {{len(val_ds)}} val samples.")

print("=== 4. LOADING QWEN2.5-0.5B IN BF16 ===")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

peft_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
)

training_args = TrainingArguments(
    output_dir="/tmp/qwen_utd_tier3",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    logging_steps=5,
    bf16=True,
    report_to="none"
)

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

print("=== 5. EXECUTING TRAINING ON L40S TENSOR CORES ===")
trainer.train()

print("=== 6. TRAINING COMPLETE ===")
trainer.save_model("/tmp/qwen_utd_tier3_final")
print("[✓] Tier 3 LoRA weights saved successfully.")
"""

b64_script = base64.b64encode(REMOTE_TRAIN_SCRIPT.encode("utf-8")).decode("ascii")

cmd = [
    "/home/john/.nebius/bin/nebius", "ai", "job", "create",
    "--name", f"utd-tier3-train-{int(subprocess.check_output(['date', '+%s']).strip())}",
    "--platform", "gpu-l40s-a",
    "--preset", "1gpu-8vcpu-32gb",
    "--subnet-id", "vpcsubnet-e00j50ben51r17797n",
    "--image", "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime",
    "--container-command", "python3",
    "--args", f"-c 'import base64; exec(base64.b64decode(\"{b64_script}\").decode(\"utf-8\"))'",
    "--async"
]

res = subprocess.run(cmd, capture_output=True, text=True)
print("STDOUT:", res.stdout)
print("STDERR:", res.stderr)
