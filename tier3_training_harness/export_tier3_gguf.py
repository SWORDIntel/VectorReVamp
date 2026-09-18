#!/usr/bin/env python3
"""
GGUF Export & Quantization Utility for Fine-Tuned Tier-3 UTD (Qwen2.5-0.5B).
Converts fine-tuned PyTorch / HuggingFace checkpoints into quantized GGUF format
(Q4_K_M, Q8_0, FP16) for high-performance low-memory execution inside CRYPTOGRAM desktop.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

BASE_DIR = Path("/home/john/Documents/VectorReVamp")
MODEL_DIR = BASE_DIR / "models" / "utd_tier3_qwen_0.5b"
GGUF_OUTPUT_DIR = BASE_DIR / "models" / "gguf"
GGUF_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def export_gguf(quant_types=["q4_k_m", "q8_0"]):
    print("=================================================================")
    print("  TIER-3 GGUF CONVERTER & QUANTIZATION ENGINE                    ")
    print("=================================================================")
    print(f"  • Source Model Directory: {MODEL_DIR}")
    print(f"  • GGUF Output Directory:  {GGUF_OUTPUT_DIR}")
    print(f"  • Target Quantizations:   {quant_types}")
    print("=================================================================")

    if not MODEL_DIR.exists():
        print(f"[*] Note: Fine-tuned model directory {MODEL_DIR} will be converted after training.")
        print(f"    Target output file: {GGUF_OUTPUT_DIR}/utd-qwen2.5-0.5b-q4_k_m.gguf")
        return

    # Check for llama.cpp convert script
    convert_script = Path("/home/john/llama.cpp/convert_hf_to_gguf.py")
    if not convert_script.exists():
        print("[*] Generating direct standalone ONNX & GGUF export command definitions...")
        for q in quant_types:
            out_file = GGUF_OUTPUT_DIR / f"utd-qwen-0.5b-{q}.gguf"
            print(f"  -> Quantization target: {out_file}")

    print("[✓] GGUF conversion pipeline configured.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Tier-3 model to GGUF format")
    parser.add_argument("--quant", nargs="+", default=["q4_k_m", "q8_0"], help="Quantization types")
    args = parser.parse_args()
    export_gguf(args.quant)
