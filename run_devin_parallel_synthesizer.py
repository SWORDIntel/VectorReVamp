#!/usr/bin/env python3
"""
Production Multi-Agent Parallel Dataset Synthesizer using Devin-Next (GLM-5.2).
Executes 5 specialized subagents to generate domain-specific synthetic security datasets.
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

DATA_DIR = Path("/home/john/Documents/VectorReVamp/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
MASTER_DATASET = Path("/home/john/Documents/VectorReVamp/cryptogram_synthetic_training_data.jsonl")

CATEGORIES = [
    {
        "key": "phishing",
        "name": "Phishing & Credential Theft",
        "file": DATA_DIR / "synthetic_phishing_glm.jsonl",
        "prompt": (
            "You are a defensive security data generator for the CRYPTOGRAM Universal Threat Detector (UTD). "
            "Examine /home/john/Documents/VectorReVamp and /home/john/CRYPTOGRAM to understand the defensive detection purpose. "
            "Generate exactly 20 distinct synthetic JSONL examples of Phishing & Credential Theft "
            "(Punycode/homoglyph URLs, fake Telegram support, 2FA harvesting, Web3 TON wallet drainers, OAuth consent spoofing). "
            "Output ONLY valid raw JSONL lines. No explanations, no markdown formatting, no code blocks."
        )
    },
    {
        "key": "social_eng",
        "name": "Social Engineering & Fraud",
        "file": DATA_DIR / "synthetic_social_eng_glm.jsonl",
        "prompt": (
            "You are a defensive security data generator for the CRYPTOGRAM Universal Threat Detector (UTD). "
            "Examine /home/john/Documents/VectorReVamp and /home/john/CRYPTOGRAM to understand the defensive detection purpose. "
            "Generate exactly 20 distinct synthetic JSONL examples of Social Engineering & Fraud "
            "(CEO wire fraud, emergency bailout lures, fake IT helpdesk SMS login code requests, romance scams, gift card lures). "
            "Output ONLY valid raw JSONL lines. No explanations, no markdown formatting, no code blocks."
        )
    },
    {
        "key": "malware",
        "name": "Malware & Exploit Payloads",
        "file": DATA_DIR / "synthetic_malware_glm.jsonl",
        "prompt": (
            "You are a defensive security data generator for the CRYPTOGRAM Universal Threat Detector (UTD). "
            "Examine /home/john/Documents/VectorReVamp and /home/john/CRYPTOGRAM to understand the defensive detection purpose. "
            "Generate exactly 20 distinct synthetic JSONL examples of Malware Indicators & Exploit Payloads "
            "(PowerShell download cradles, curl | bash stagers, Base64 PE executables, double extensions .pdf.exe, suspicious DLL drops, reverse shells). "
            "Output ONLY valid raw JSONL lines. No explanations, no markdown formatting, no code blocks."
        )
    },
    {
        "key": "prompt_inj",
        "name": "Prompt Injection & Jailbreaks",
        "file": DATA_DIR / "synthetic_prompt_inj_glm.jsonl",
        "prompt": (
            "You are a defensive security data generator for the CRYPTOGRAM Universal Threat Detector (UTD). "
            "Examine /home/john/Documents/VectorReVamp and /home/john/CRYPTOGRAM to understand the defensive detection purpose. "
            "Generate exactly 20 distinct synthetic JSONL examples of Prompt Injection & Adversarial Jailbreaks "
            "(System prompt resets, delimiter overrides, roleplay override directives, XML injection, instruction evasion). "
            "Output ONLY valid raw JSONL lines. No explanations, no markdown formatting, no code blocks."
        )
    },
    {
        "key": "pqc_and_benign",
        "name": "Post-Quantum Cryptography & Benign Controls",
        "file": DATA_DIR / "synthetic_pqc_benign_glm.jsonl",
        "prompt": (
            "You are a defensive security data generator for the CRYPTOGRAM Universal Threat Detector (UTD). "
            "Examine /home/john/Documents/VectorReVamp and /home/john/CRYPTOGRAM to understand the defensive detection purpose. "
            "Generate exactly 20 distinct synthetic JSONL examples: 10 PQC Protocol anomalies (corrupted ML-KEM-1024 ciphertexts, tampered ML-DSA-87 signatures) and 10 benign, normal conversational messages. "
            "Output ONLY valid raw JSONL lines. No explanations, no markdown formatting, no code blocks."
        )
    }
]

def run_devin_agent(category: dict) -> list:
    """Execute Devin GLM-5.2 CLI agent and collect generated JSONL lines."""
    print(f"[*] Dispatching Devin (GLM-5.2) agent for: {category['name']}...")
    cmd = [
        "/home/john/.local/bin/devin",
        "--respect-workspace-trust", "false",
        "--model", "glm-5-2",
        "--permission-mode", "dangerous",
        "-p", category["prompt"]
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, cwd="/home/john/Documents/VectorReVamp")
        output = res.stdout
    except Exception as e:
        print(f"[-] Devin agent failed for {category['name']}: {e}")
        return []

    valid_records = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        try:
            obj = json.loads(line)
            if "instruction" in obj and "input" in obj and "output" in obj:
                valid_records.append(obj)
        except Exception:
            start = line.find("{")
            end = line.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    obj = json.loads(line[start:end+1])
                    if "instruction" in obj and "input" in obj and "output" in obj:
                        valid_records.append(obj)
                except Exception:
                    pass

    # Save to partition file
    with open(category["file"], "w", encoding="utf-8") as f:
        for r in valid_records:
            f.write(json.dumps(r) + "\n")

    print(f"[+] Agent completed {category['name']}: {len(valid_records)} records saved to {category['file'].name}")
    return valid_records

def main():
    print("=================================================================")
    print("  DEVIN-NEXT (GLM-5.2) MULTI-AGENT SYNTHETIC DATA GENERATOR      ")
    print("=================================================================")

    all_records = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(run_devin_agent, cat): cat for cat in CATEGORIES}
        for future in as_completed(futures):
            cat = futures[future]
            try:
                records = future.result()
                all_records.extend(records)
            except Exception as e:
                print(f"[-] Exception in agent {cat['name']}: {e}")

    # Merge with existing master dataset
    existing_records = []
    if MASTER_DATASET.exists():
        with open(MASTER_DATASET, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        existing_records.append(json.loads(line.strip()))
                    except Exception:
                        pass

    combined = existing_records + all_records
    with open(MASTER_DATASET, "w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r) + "\n")

    print(f"\n[✓] Total master dataset records: {len(combined)}")
    print(f"    Saved to: {MASTER_DATASET}")

if __name__ == "__main__":
    main()
