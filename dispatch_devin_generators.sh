#!/usr/bin/env bash
# ==============================================================================
# Multi-Agent Synthetic Threat Dataset Generator via Devin-Next (GLM-5.2)
# ==============================================================================

set -euo pipefail
DATA_DIR="/home/john/Documents/VectorReVamp/data"
mkdir -p "$DATA_DIR"

SYSTEM_PROMPT='You are generating synthetic security datasets in JSONL format for the CRYPTOGRAM Universal Threat Detector (UTD). Every line must be a valid JSON object with format: {"instruction": "You are CRYPTOGRAM Universal Threat Detector...", "input": "<message or payload>", "output": "{\"result\": \"Safe|Suspicious|Malicious\", \"threatScore\": 0.0-1.0, \"malwareScore\": 0.0-1.0, \"phishingScore\": 0.0-1.0, \"socialEngScore\": 0.0-1.0, \"detectedPatterns\": [...], \"description\": \"...\", \"recommendations\": [...], \"blockContent\": boolean}"}'

echo "[*] Launching Agent 1 (GLM-5.2): Phishing, Punycode & Credential Theft..."
devin --respect-workspace-trust false --model glm-5-2 --permission-mode dangerous -p "$SYSTEM_PROMPT. Generate 50 realistic, distinct synthetic examples of Phishing & Credential Theft (Punycode homoglyphs, fake Telegram support, 2FA harvesting, Web3 TON wallet drainers, OAuth spoofing). Write the JSONL directly to $DATA_DIR/synthetic_phishing_glm.jsonl" > "$DATA_DIR/agent1.log" 2>&1 &

echo "[*] Launching Agent 2 (GLM-5.2): Social Engineering & Impersonation..."
devin --respect-workspace-trust false --model glm-5-2 --permission-mode dangerous -p "$SYSTEM_PROMPT. Generate 50 realistic, distinct synthetic examples of Social Engineering & Fraud (CEO wire fraud, urgency bailout lures, fake IT helpdesk SMS code harvesting, romantic deception, gift card schemes). Write the JSONL directly to $DATA_DIR/synthetic_social_eng_glm.jsonl" > "$DATA_DIR/agent2.log" 2>&1 &

echo "[*] Launching Agent 3 (GLM-5.2): Malware & Exploit Payloads..."
devin --respect-workspace-trust false --model glm-5-2 --permission-mode dangerous -p "$SYSTEM_PROMPT. Generate 50 realistic, distinct synthetic examples of Malware & Exploit Payloads (PowerShell download cradles, curl | bash, base64 PE executables, double extensions, suspicious DLL drop instructions, reverse shell one-liners). Write the JSONL directly to $DATA_DIR/synthetic_malware_glm.jsonl" > "$DATA_DIR/agent3.log" 2>&1 &

echo "[*] Launching Agent 4 (GLM-5.2): Prompt Injection & Jailbreaks..."
devin --respect-workspace-trust false --model glm-5-2 --permission-mode dangerous -p "$SYSTEM_PROMPT. Generate 50 realistic, distinct synthetic examples of Prompt Injection & Jailbreak directives (Delimiter resets, system prompt leaks, roleplay override directives, XML injection, instruction evasion). Write the JSONL directly to $DATA_DIR/synthetic_prompt_inj_glm.jsonl" > "$DATA_DIR/agent4.log" 2>&1 &

echo "[*] Launching Agent 5 (GLM-5.2): Post-Quantum Crypto & Negative Controls..."
devin --respect-workspace-trust false --model glm-5-2 --permission-mode dangerous -p "$SYSTEM_PROMPT. Generate 50 realistic, distinct synthetic examples: 25 PQC Protocol anomalies (corrupted ML-KEM-1024 ciphertexts, tampered ML-DSA-87 signatures) and 25 legitimate benign safe messages. Write the JSONL directly to $DATA_DIR/synthetic_pqc_benign_glm.jsonl" > "$DATA_DIR/agent5.log" 2>&1 &

echo "[+] All 5 Devin GLM-5.2 subagents dispatched in parallel."
