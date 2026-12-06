import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import save_csv, standard_traces
from src.twolevel import TwoLevel

L1, BLOCK = 4 * 1024, 32
L2_SIZES_KB = [4, 8, 16, 32, 64]
POLICIES = ["NINE", "INCLUSIVE", "EXCLUSIVE"]
NAMES = ["matmul ikj", "quicksort", "linked list", "random 32KB"]

traces = standard_traces()
rows = []
for name in NAMES:
    for kb in L2_SIZES_KB:
        for pol in POLICIES:
            h = TwoLevel(L1, kb * 1024, BLOCK, 2, 8, pol)
            for is_write, addr in traces[name]:
                h.access(addr, is_write)
            rows.append({"trace": name, "l2_kb": kb, "policy": pol,
                         "l1_miss_pct": round(100 * h.l1_miss_rate, 2),
                         "mem_reads": h.mem_reads, "mem_writes": h.mem_writes,
                         "amat": round(h.amat(100), 3)})
            print(f"{name:12s} L2={kb:3d}KB {pol:10s} memory reads={h.mem_reads:7d}  AMAT={h.amat(100):6.2f}")

save_csv("results/inclusion.csv", rows)
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, name in zip(axes.flat, NAMES):
    for pol in POLICIES:
        sub = [r for r in rows if r["trace"] == name and r["policy"] == pol]
        ax.plot([r["l2_kb"] for r in sub], [r["mem_reads"] for r in sub], marker="o", label=pol)
    ax.set_xscale("log", base=2)
    ax.set_title(name)
    ax.set_xlabel("L2 size (KB)")
    ax.set_ylabel("Reads from main memory")
    ax.grid(True, alpha=0.3)
axes[0][0].legend()
fig.suptitle(f"Inclusive vs exclusive vs NINE L2 (L1 = {L1 // 1024} KB, {BLOCK} B blocks)")
fig.tight_layout()
fig.savefig("results/inclusion.png", dpi=150)
print("saved results/inclusion.png")