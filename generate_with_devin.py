#!/usr/bin/env python3
"""
Orchestrator script to run Devin (GLM-5.2) with deep context and instructions
for generating synthetic defense & threat-detection datasets for CRYPTOGRAM UTD.
"""

import os
import sys
import subprocess
import time
from pathlib import Path

DATA_DIR = Path("/home/john/Documents/VectorReVamp/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    ("phishing", "Phishing, Punycode/Homoglyph URLs, Fake Support, 2FA Harvesting, Web3 TON Drainers", DATA_DIR / "synthetic_phishing_glm.jsonl"),
    ("social_eng", "Social Engineering, CEO Fraud, Fake IT Helpdesk SMS codes, Urgent Bailout Lures", DATA_DIR / "synthetic_social_eng_glm.jsonl"),
    ("malware", "Malware Indicators, Suspicious Download Cradles, Double Extensions, Macro Lures", DATA_DIR / "synthetic_malware_glm.jsonl"),
    ("prompt_inj", "Prompt Injection, Delimiter Resets, Adversarial Jailbreak Directives, System Overrides", DATA_DIR / "synthetic_prompt_inj_glm.jsonl"),
    ("pqc_and_benign", "Post-Quantum Crypto Edge Cases (ML-KEM/ML-DSA integrity) and Negative Control Benign Chats", DATA_DIR / "synthetic_pqc_benign_glm.jsonl"),
]

def create_prompt(category_desc: str, target_file: Path) -> str:
    return f"""You are assisting in defensive security engineering and AI safety for CRYPTOGRAM and the VectorReVamp framework.

PROJECT CONTEXT & DEFENSIVE PURPOSE:
1. Examine `/home/john/Documents/VectorReVamp` (the synthetic testing & evaluation harness) and `/home/john/CRYPTOGRAM/Telegram/SourceFiles/security/universal_threat_detector.cpp` (the Universal Threat Detector / UTD).
2. The goal is to produce a high-quality, diverse synthetic benchmark and training dataset for the client-side Universal Threat Detector (UTD). UTD classifies incoming messages into (Safe, Suspicious, Malicious) with scores for malware, phishing, and social engineering to protect users.
3. We need realistic synthetic benchmark samples for: {category_desc}.

REQUIREMENTS:
- Generate 30 high-quality, varied JSONL records for {category_desc}.
- Write the resulting JSONL records directly to `{target_file}`.
- Every line in `{target_file}` must be a valid JSON object matching the standard UTD instruction tuning schema.
"""

def main():
    print("[*] Starting Devin-Next GLM-5.2 generation orchestrator...")
    processes = []
    for key, desc, target_file in CATEGORIES:
        prompt = create_prompt(desc, target_file)
        prompt_file = DATA_DIR / f"prompt_{key}.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        
        print(f"[*] Launching Devin for {key} -> {target_file.name}")
        cmd = [
            "/home/john/.local/bin/devin",
            "--respect-workspace-trust", "false",
            "--model", "glm-5-2",
            "--permission-mode", "dangerous",
            "--prompt-file", str(prompt_file)
        ]
        log_file = open(DATA_DIR / f"agent_{key}.log", "w")
        p = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, cwd="/home/john/Documents/VectorReVamp")
        processes.append((key, p, log_file))

    print(f"[+] All {len(processes)} Devin GLM-5.2 generation workers launched in background.")

if __name__ == "__main__":
    main()
