#!/usr/bin/env python3
import os
import shutil
import subprocess
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_DIR = "/home/john/Documents/VectorReVamp"
MODELS_DIR = os.path.join(BASE_DIR, "models")
LLAMA_CPP_DIR = os.path.join(BASE_DIR, "llama.cpp")
OUTPUT_DIR = os.path.join(MODELS_DIR, "gguf")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PYTHON_EXE = os.path.join(LLAMA_CPP_DIR, "venv", "bin", "python")
CONVERT_SCRIPT = os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py")
QUANTIZE_BIN = os.path.join(LLAMA_CPP_DIR, "build", "bin", "llama-quantize")

TIERS = [
    {
        "tier": "Tier3_0.5B",
        "base_path": os.path.join(MODELS_DIR, "base", "Qwen2.5-0.5B"),
        "lora_path": os.path.join(MODELS_DIR, "checkpoints", "Tier3_0.5B"),
        "quant": "q8_0",
        "output_name": "qwen2.5-0.5b-utd-q8_0.gguf"
    },
    {
        "tier": "Tier2_1.5B",
        "base_path": os.path.join(MODELS_DIR, "base", "Qwen2.5-1.5B"),
        "lora_path": os.path.join(MODELS_DIR, "checkpoints", "Tier2_1.5B"),
        "quant": "q8_0",
        "output_name": "qwen2.5-1.5b-utd-q8_0.gguf"
    },
    {
        "tier": "Tier1_3B",
        "base_path": os.path.join(MODELS_DIR, "base", "Qwen2.5-3B"),
        "lora_path": os.path.join(MODELS_DIR, "checkpoints", "Tier1_3B"),
        "quant": "q4_k_m",
        "output_name": "qwen2.5-3b-utd-q4_k_m.gguf"
    }
]

def process_tier(tier_info):
    tier_name = tier_info["tier"]
    base_path = tier_info["base_path"]
    lora_path = tier_info["lora_path"]
    quant_type = tier_info["quant"]
    final_output = os.path.join(OUTPUT_DIR, tier_info["output_name"])

    print(f"\n=======================================================")
    print(f"[*] Processing {tier_name} -> {tier_info['output_name']}")
    print(f"=======================================================")

    temp_merged_hf = f"/tmp/merged_hf_{tier_name}"
    temp_fp16_gguf = f"/tmp/{tier_name}_fp16.gguf"

    if os.path.exists(temp_merged_hf):
        shutil.rmtree(temp_merged_hf)

    print(f"[*] Step 1: Loading base model from {base_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

    print(f"[*] Step 2: Merging LoRA adapter from {lora_path}...")
    model = PeftModel.from_pretrained(base_model, lora_path)
    merged_model = model.merge_and_unload()

    print(f"[*] Step 3: Saving merged model to {temp_merged_hf}...")
    merged_model.save_pretrained(temp_merged_hf)
    tokenizer.save_pretrained(temp_merged_hf)

    del base_model
    del model
    del merged_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[*] Step 4: Converting HF model to GGUF (FP16)...")
    subprocess.run([
        PYTHON_EXE,
        CONVERT_SCRIPT,
        temp_merged_hf,
        "--outfile", temp_fp16_gguf,
        "--outtype", "f16"
    ], check=True)

    print(f"[*] Step 5: Quantizing to {quant_type} -> {final_output}...")
    subprocess.run([
        QUANTIZE_BIN,
        temp_fp16_gguf,
        final_output,
        quant_type
    ], check=True)

    print(f"[*] Step 6: Cleaning up temporary artifacts...")
    if os.path.exists(temp_merged_hf):
        shutil.rmtree(temp_merged_hf)
    if os.path.exists(temp_fp16_gguf):
        os.remove(temp_fp16_gguf)

    print(f"[+] Successfully generated: {final_output} (Size: {os.path.getsize(final_output) / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    for t in TIERS:
        process_tier(t)
    print("\n[🎉] ALL TIERS SUCCESSFULLY MERGED AND QUANTIZED!")
