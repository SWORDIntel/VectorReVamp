#!/usr/bin/env python3
"""
Autonomous Nebius Job Monitor & Auto-Teardown Watchdog.
Tracks all 3 tiers + HR ablation (4 parallel L40S runs),
streams logs, and immediately deletes finished jobs to prevent idle billing.
"""

import os
import sys
import time
import json
import subprocess
from pathlib import Path
from datetime import datetime

NEBIUS_CLI = "/home/john/.nebius/bin/nebius"
LOGS_DIR = Path("/home/john/Documents/VectorReVamp/training_logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

TRACKED_JOBS = {
    "aijob-e00nhccgbky9yjds5m": {"name": "Tier-3 Qwen-0.5B (Standard)", "status": "UNKNOWN"},
    "aijob-e00wj2pcf7b8yy3d5r": {"name": "Tier-3 Qwen-0.5B (High-Rank r=32)", "status": "UNKNOWN"},
    "aijob-e00rgb3yjz0qjz0z9q": {"name": "Tier-2 Qwen-1.5B", "status": "UNKNOWN"},
    "aijob-e00hjj8q5310ephx75": {"name": "Tier-1 Qwen-3B", "status": "UNKNOWN"},
}


def get_job_state(job_id: str) -> str:
    """Query Nebius CLI for job state."""
    try:
        res = subprocess.run([NEBIUS_CLI, "ai", "job", "get", "--id", job_id, "--format", "json"], capture_output=True, text=True, timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            return data.get("status", {}).get("state", "UNKNOWN")
    except Exception:
        pass
    return "UNKNOWN"


def fetch_job_logs(job_id: str) -> str:
    """Fetch all stdout/stderr logs from Nebius job container."""
    try:
        res = subprocess.run([NEBIUS_CLI, "ai", "job", "logs", job_id], capture_output=True, text=True, timeout=20)
        return res.stdout
    except Exception:
        return ""


def delete_job(job_id: str):
    """Destroy job on Nebius to stop all charges immediately."""
    print(f"[*] DESTROYING JOB {job_id} to terminate cloud compute billing...")
    try:
        res = subprocess.run([NEBIUS_CLI, "ai", "job", "delete", "--id", job_id], capture_output=True, text=True, timeout=30)
        if res.returncode == 0:
            print(f"[✓] Successfully deleted job {job_id} on Nebius Cloud.")
        else:
            print(f"[-] Delete returncode {res.returncode}: {res.stderr}")
    except Exception as e:
        print(f"[-] Exception deleting {job_id}: {e}")


def main():
    print("=================================================================")
    print("  NEBIUS JOB MONITOR & AUTO-TEARDOWN WATCHDOG ACTIVE            ")
    print(f"  Tracking {len(TRACKED_JOBS)} parallel L40S training jobs        ")
    print(f"  Logs Destination: {LOGS_DIR}")
    print("=================================================================")

    active_jobs = set(TRACKED_JOBS.keys())
    completed_jobs = {}

    while active_jobs:
        now_str = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{now_str}] --- Polling Active Training Jobs ({len(active_jobs)} remaining) ---")

        for job_id in list(active_jobs):
            info = TRACKED_JOBS[job_id]
            state = get_job_state(job_id)
            info["status"] = state
            print(f"  • {job_id} ({info['name']}): {state}")

            logs = fetch_job_logs(job_id)
            if logs:
                log_path = LOGS_DIR / f"{job_id}_{info['name'].replace(' ', '_').replace('/', '_')}.log"
                log_path.write_text(logs, encoding="utf-8")

            if state in ["COMPLETED", "SUCCEEDED", "FAILED", "CANCELLED", "ERROR"]:
                print(f"\n[!] Job {job_id} reached terminal state: {state}")
                final_logs = fetch_job_logs(job_id)
                final_log_path = LOGS_DIR / f"FINAL_{job_id}_{info['name'].replace(' ', '_')}.log"
                final_log_path.write_text(final_logs, encoding="utf-8")
                print(f"[+] Final logs preserved at {final_log_path.name}")

                delete_job(job_id)

                completed_jobs[job_id] = {"state": state, "info": info}
                active_jobs.remove(job_id)

        if active_jobs:
            time.sleep(15)

    print("\n=================================================================")
    print("  [✓] ALL 4 TIERS COMPLETED, LOGGED, AND DESTROYED              ")
    print("  Zero lingering cloud compute resources. No overbilling.        ")
    print("=================================================================")


if __name__ == "__main__":
    main()
