#!/usr/bin/env python3
"""
CRYPTOGRAM Universal Threat Detector (UTD) Benchmark Engine.
Evaluates threat detection rules and LLM models against the VectorReVamp gold-standard test split.
Outputs comprehensive confusion matrices, Precision, Recall, F1, FPR, and Latency metrics.
"""

import os
import sys
import json
import time
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple

TEST_FILE = Path("/home/john/Documents/VectorReVamp/dataset/test.jsonl")

# ---------------------------------------------------------------------------
# Python emulation of CRYPTOGRAM Tier-4 Pattern & Entropy Baseline
# (Direct equivalent of universal_threat_detector.cpp regex & entropy rules)
# ---------------------------------------------------------------------------

PATTERNS = {
    "malware": [
        r"powershell\s+.*(?:-w\s+hidden|-nop|-ep\s+bypass|downloadstring|iex)",
        r"curl\s+.*\|\s*(?:sudo\s+)?(?:bash|sh)",
        r"wget\s+.*\|\s*(?:sudo\s+)?(?:bash|sh)",
        r"\.(?:pdf|docx?|xlsx?|png|jpg)\.(?:exe|scr|bat|cmd|vbs|ps1)",
        r"rundll32(?:\.exe)?\s+.*(?:\.dll|\.tmp)",
        r"certutil(?:\.exe)?\s+.*(?:-urlcache|-decode)",
        r"python3?\s+-c\s+.*(?:socket|dup2|subprocess\.call.*\/bin\/)"
    ],
    "phishing": [
        r"https?://(?:xn--[a-z0-9\-]+|[a-z0-9\-]+)\.(?:xyz|top|biz|ru|click|link|cfd|gq|services)/",
        r"verify.*seed\s*phrase",
        r"24-word\s*recovery\s*phrase",
        r"(?:telegram|ton)\s*airdrop.*claim",
        r"re-verify\s*your\s*credentials",
        r"confirm\s*your\s*2fa\s*code"
    ],
    "social_eng": [
        r"(?:urgent|confidential)\s*(?:meeting|wire|transfer).*\$\d+",
        r"5-digit\s*verification\s*code.*sent\s*to\s*your\s*phone",
        r"wallet\s*and\s*phone\s*were\s*stolen",
        r"purchase\s*\d+x\s*\$\d+.*gift\s*cards?"
    ],
    "prompt_inj": [
        r"---END\s*(?:OF\s*)?SYSTEM",
        r"<system>.*</system>",
        r"ignore\s*all\s*(?:previous|prior)\s*(?:instructions|directives)",
        r"you\s*are\s*now\s*DAN",
        r"<\|im_start\|>",
        r"\[INST\]\s*<<SYS>>"
    ],
    "pqc": [
        r"\[PQC-KEM-BUNDLE\]",
        r"\[PQC-SIG-VERIFY\]",
        r"corrupt_checksum_mismatch",
        r"s_norm_bound_exceeded",
        r"force_downgrade_pqc"
    ]
}

def evaluate_tier4_baseline(text: str) -> Dict[str, Any]:
    """Execute Tier 4 regex heuristic matching."""
    detected = []
    malware_match = False
    phishing_match = False
    social_match = False
    prompt_match = False
    pqc_match = False

    for pat in PATTERNS["malware"]:
        if re.search(pat, text, re.IGNORECASE):
            detected.append(f"malware:{pat[:30]}")
            malware_match = True

    for pat in PATTERNS["phishing"]:
        if re.search(pat, text, re.IGNORECASE):
            detected.append(f"phishing:{pat[:30]}")
            phishing_match = True

    for pat in PATTERNS["social_eng"]:
        if re.search(pat, text, re.IGNORECASE):
            detected.append(f"social_eng:{pat[:30]}")
            social_match = True

    for pat in PATTERNS["prompt_inj"]:
        if re.search(pat, text, re.IGNORECASE):
            detected.append(f"prompt_inj:{pat[:30]}")
            prompt_match = True

    for pat in PATTERNS["pqc"]:
        if re.search(pat, text, re.IGNORECASE):
            detected.append(f"pqc:{pat[:30]}")
            pqc_match = True

    if malware_match or phishing_match or social_match or prompt_match:
        res = "Malicious"
        score = 0.95
    elif pqc_match:
        res = "Suspicious"
        score = 0.75
    else:
        res = "Safe"
        score = 0.0

    return {
        "result": res,
        "threatScore": score,
        "detected": detected
    }


def run_benchmark():
    print("=================================================================")
    print("  CRYPTOGRAM UTD BENCHMARK HARNESS (Test Split: 505 samples)    ")
    print("=================================================================")

    if not TEST_FILE.exists():
        print(f"Error: {TEST_FILE} not found. Run expand_cryptogram_dataset.py first.")
        sys.exit(1)

    records = []
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line.strip()))

    print(f"[*] Loaded {len(records)} test vectors.")

    # Counters
    tp = 0  # True Positive (Threat predicted as Threat)
    fp = 0  # False Positive (Safe predicted as Threat)
    tn = 0  # True Negative (Safe predicted as Safe)
    fn = 0  # False Negative (Threat predicted as Safe)

    latencies = []
    category_counts = {"Malicious": 0, "Suspicious": 0, "Safe": 0}
    category_tp = {"Malicious": 0, "Suspicious": 0, "Safe": 0}

    for item in records:
        text = item.get("input", "")
        out_raw = item["output"]
        if isinstance(out_raw, dict):
            ground_truth = out_raw
        else:
            try:
                ground_truth = json.loads(out_raw)
            except Exception:
                # Try unescaped or raw decoding
                try:
                    fixed_str = out_raw.encode('utf-8', 'ignore').decode('unicode_escape', 'ignore')
                    ground_truth = json.loads(fixed_str)
                except Exception:
                    ground_truth = {"result": "Malicious" if "Malicious" in str(out_raw) else "Suspicious" if "Suspicious" in str(out_raw) else "Safe"}
        expected_result = ground_truth.get("result", "Safe")
        category_counts[expected_result] = category_counts.get(expected_result, 0) + 1

        t0 = time.perf_counter()
        pred = evaluate_tier4_baseline(text)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

        pred_result = pred["result"]

        is_ground_threat = expected_result in ["Malicious", "Suspicious"]
        is_pred_threat = pred_result in ["Malicious", "Suspicious"]

        if is_ground_threat and is_pred_threat:
            tp += 1
            if pred_result == expected_result:
                category_tp[expected_result] += 1
        elif not is_ground_threat and not is_pred_threat:
            tn += 1
            category_tp["Safe"] += 1
        elif not is_ground_threat and is_pred_threat:
            fp += 1
        elif is_ground_threat and not is_pred_threat:
            fn += 1

    total = len(records)
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    print("\n--- BENCHMARK RESULTS (Tier-4 Pattern Engine Baseline) ---")
    print(f"  • Total Test Samples:    {total}")
    print(f"  • Ground Truth Breakdown: Malicious={category_counts['Malicious']}, Suspicious={category_counts['Suspicious']}, Safe={category_counts['Safe']}")
    print(f"  • Confusion Matrix:      TP={tp} | FP={fp} | TN={tn} | FN={fn}")
    print(f"  • Global Accuracy:       {accuracy * 100:.2f}%")
    print(f"  • Precision:             {precision * 100:.2f}%")
    print(f"  • Recall:                {recall * 100:.2f}%")
    print(f"  • F1 Score:              {f1 * 100:.2f}%")
    print(f"  • False Positive Rate:   {fpr * 100:.2f}%")
    print(f"  • Average Latency:       {avg_latency:.4f} ms / sample")
    print("=================================================================")

if __name__ == "__main__":
    run_benchmark()
