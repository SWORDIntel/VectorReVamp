#!/usr/bin/env bash
# ==============================================================================
# Nebius AI Cloud Tier-3 Training Automation Launcher
# Provisions L40S GPU instance on Nebius, syncs dataset, trains Qwen-0.5B, and retrieves weights
# ==============================================================================

set -euo pipefail

NEBIUS_CLI="/home/john/.nebius/bin/nebius"
HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$HARNESS_DIR")"
SPEC_FILE="$HARNESS_DIR/nebius_l40s_tier3_spec.yaml"

echo "================================================================="
echo "  NEBIUS CLOUD TIER-3 (QWEN-0.5B) TRAINING AUTOMATION LAUNCHER   "
echo "================================================================="

if [ ! -f "$NEBIUS_CLI" ]; then
    echo "[-] Nebius CLI not found at $NEBIUS_CLI"
    exit 1
fi

echo "[*] Checking Nebius CLI profile..."
$NEBIUS_CLI profile list

echo "[*] Verifying training dataset files..."
if [ ! -f "$BASE_DIR/dataset/train.jsonl" ]; then
    echo "[-] Training dataset not found. Generating now via expand_cryptogram_dataset.py..."
    python3 "$BASE_DIR/expand_cryptogram_dataset.py"
fi

echo "[+] Train set: $(wc -l < "$BASE_DIR/dataset/train.jsonl") samples"
echo "[+] Val set:   $(wc -l < "$BASE_DIR/dataset/val.jsonl") samples"
echo "[+] Test set:  $(wc -l < "$BASE_DIR/dataset/test.jsonl") samples"

echo ""
echo "=== PROVISIONING & EXECUTION OPTIONS ==="
echo "1. Run Training Locally (Simulation / Local CPU/GPU):"
echo "   python3 $HARNESS_DIR/train_tier3_qwen.py --epochs 3 --batch-size 16"
echo ""
echo "2. Provision Nebius L40S GPU VM:"
echo "   $NEBIUS_CLI compute instance create --file $SPEC_FILE"
echo ""
echo "3. Execute Training via Nebius AI Serverless Job API:"
echo "   $NEBIUS_CLI ai job create --file $SPEC_FILE"
echo "================================================================="
