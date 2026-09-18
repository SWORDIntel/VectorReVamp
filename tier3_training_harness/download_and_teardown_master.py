#!/usr/bin/env python3
import subprocess
import re
import os
import time
import sys
import urllib.request

JOB_ID = "aijob-e00zeahex04wckxtz8"
OUTPUT_DIR = "/home/john/Documents/VectorReVamp/models"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"[*] Starting local watchdog for Job {JOB_ID}...")
print("[*] Streaming logs directly from Nebius AI Serverless...")

cmd = ["/home/john/.nebius/bin/nebius", "ai", "job", "logs", JOB_ID, "--follow"]
process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

download_url = None
try:
    for line in iter(process.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
        
        # Look for local SSH ready signal
        if "LOCAL SSH EXFILTRATION READY:" in line:
            print(f"\n[+] WATCHDOG DETECTED LOCAL EXFILTRATION SIGNAL!")
            break
            
    print(f"\n[*] Job has completed its training! Initiating direct SSH stream from Nebius Serverless Job...")
    tar_path = os.path.join(OUTPUT_DIR, "utd_checkpoints.tar.gz")
    
    download_success = False
    try:
        with open(tar_path, "wb") as f:
            print("[*] Streaming weights directly from cloud GPU memory...")
            subprocess.run(["/home/john/.nebius/bin/nebius", "ai", "job", "ssh", JOB_ID, "-s", "cat /tmp/utd_checkpoints.tar.gz"], stdout=f, check=True)
            
        print("[+] Stream complete. Verifying integrity...")
        if os.path.getsize(tar_path) > 1000000:  # Must be > 1MB
            print("[*] Extracting checkpoints...")
            subprocess.check_call(["tar", "-xzf", tar_path, "-C", OUTPUT_DIR])
            print(f"[✓] Checkpoints extracted to {OUTPUT_DIR}/tmp/checkpoints")
            download_success = True
        else:
            print("[-] Exfiltrated file is too small, likely corrupted.")
    except subprocess.CalledProcessError as e:
        print(f"[-] Download or extraction failed: {e}")
    except Exception as e:
        print(f"[-] Unexpected error during interception: {e}")

    # Only delete the job if we successfully downloaded the weights!
    if download_success:
        print(f"\n[*] Enforcing strict zero-overbilling: Deleting Nebius job {JOB_ID}...")
        try:
            subprocess.run(["/home/john/.nebius/bin/nebius", "ai", "job", "delete", JOB_ID, "--async"], check=True)
            print(f"[✓] Job {JOB_ID} successfully marked for deletion.")
        except subprocess.CalledProcessError as e:
            print(f"[!] Failed to delete job {JOB_ID}: {e}")
            
        print("\n=================================================================")
        print("  CRYPTOGRAM UTD 1-SHOT PIPELINE COMPLETED SUCCESSFULLY!         ")
        print("=================================================================\n")
    else:
        print(f"\n[!] Exfiltration failed. Job {JOB_ID} is STILL RUNNING so you can manually recover the weights via `nebius ai job ssh {JOB_ID}`.")
except KeyboardInterrupt:
    print("\n[-] Watchdog interrupted.")
finally:
    process.terminate()

sys.exit(0)
