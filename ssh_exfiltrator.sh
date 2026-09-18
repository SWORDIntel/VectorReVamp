#!/bin/bash
JOB_ID="aijob-e00zeahex04wckxtz8"
OUTPUT_TAR="/home/john/Documents/VectorReVamp/utd_checkpoints.tar.gz"
OUTPUT_DIR="/home/john/Documents/VectorReVamp/models"

echo "[*] Starting SSH Polling Exfiltrator for $JOB_ID..."
echo "[*] Waiting for /tmp/utd_checkpoints.tar.gz to appear in cloud container..."

while true; do
    # Try to ls the file via SSH
    if /home/john/.nebius/bin/nebius ai job ssh $JOB_ID -s 'ls /tmp/utd_checkpoints.tar.gz' >/dev/null 2>&1; then
        echo -e "\n[+] WATCHDOG DETECTED LOCAL EXFILTRATION SIGNAL!"
        break
    fi
    sleep 10
done

echo "[*] Job has completed its training! Initiating direct SSH stream from Nebius Serverless Job..."
if /home/john/.nebius/bin/nebius ai job ssh $JOB_ID -s 'cat /tmp/utd_checkpoints.tar.gz' > "$OUTPUT_TAR"; then
    echo "[+] Stream complete. Verifying integrity..."
    SIZE=$(stat -c%s "$OUTPUT_TAR")
    if [ "$SIZE" -gt 1000000 ]; then
        echo "[*] Extracting checkpoints..."
        tar -xzf "$OUTPUT_TAR" -C "$OUTPUT_DIR"
        echo "[✓] Checkpoints extracted to $OUTPUT_DIR/tmp/checkpoints"
        
        echo "[*] Enforcing strict zero-overbilling: Deleting Nebius job $JOB_ID..."
        /home/john/.nebius/bin/nebius ai job delete $JOB_ID --async
        echo "================================================================="
        echo "  CRYPTOGRAM UTD 1-SHOT PIPELINE COMPLETED SUCCESSFULLY!         "
        echo "================================================================="
    else
        echo "[-] Exfiltrated file is too small, likely corrupted."
    fi
else
    echo "[-] Failed to download via SSH."
fi
