import base64
import subprocess
import sys
import time

SCRIPT_PATH = "/home/john/Documents/VectorReVamp/tier3_training_harness/unified_1shot_trainer.py"

with open(SCRIPT_PATH, "r", encoding="utf-8") as f:
    script_content = f.read()

b64_script = base64.b64encode(script_content.encode("utf-8")).decode("ascii")

job_name = f"cryptogram-utd-1shot-master-{int(time.time())}"

cmd = [
    "/home/john/.nebius/bin/nebius", "ai", "job", "create",
    "--name", job_name,
    "--platform", "gpu-l40s-a",
    "--preset", "1gpu-8vcpu-32gb",
    "--subnet-id", "vpcsubnet-e00j50ben51r17797n",
    "--image", "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime",
    "--container-command", "python3",
    "--args", f"-c",
    "--args", f"import base64; exec(base64.b64decode(\"{b64_script}\").decode(\"utf-8\"))"
]

print(f"[*] Submitting Job: {job_name}")
res = subprocess.run(cmd, capture_output=True, text=True)
print("STDOUT:", res.stdout)
print("STDERR:", res.stderr)
