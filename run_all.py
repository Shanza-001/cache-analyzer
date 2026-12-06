"""Runs the tests and every experiment, then lists the files in results/.
Usage:  python run_all.py"""
import subprocess
import sys
import time
from pathlib import Path

EXPERIMENTS = [
    "experiments.run_basic",
    "experiments.exp_size_assoc",
    "experiments.exp_3c",
    "experiments.exp_blocksize",
    "experiments.exp_policy",
    "experiments.exp_write",
    "experiments.exp_inclusion",
    "experiments.exp_prefetch",
]


def run(label, args):
    start = time.time()
    done = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    secs = time.time() - start
    status = "OK  " if done.returncode == 0 else "FAIL"
    print(f"[{status}] {label:32s} {secs:5.1f}s")
    if done.returncode != 0:
        print(done.stdout[-1500:])
        print(done.stderr[-1500:])
    return done.returncode == 0


Path("results").mkdir(exist_ok=True)
ok = run("tests", ["-m", "pytest", "-q"])
for module in EXPERIMENTS:
    ok = run(module, ["-m", module]) and ok

print("\nFiles in results/:")
for p in sorted(Path("results").iterdir()):
    print(f"  {p.name:24s} {p.stat().st_size:8d} bytes")
print("\nALL GOOD" if ok else "\nSOMETHING FAILED - read the messages above")
sys.exit(0 if ok else 1)