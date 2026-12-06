import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import save_csv, standard_traces
from src.cache import Cache

SIZE, BLOCK, ASSOC = 4 * 1024, 32, 4
POLICIES = ["LRU", "FIFO", "RANDOM", "PLRU"]
NAMES = ["matmul ikj", "quicksort", "linked list", "binary search", "loop 6KB"]

traces = standard_traces()
rows = []
for name in NAMES:
    for pol in POLICIES:
        random.seed(7)                                   # makes RANDOM repeatable
        c = Cache("L1", SIZE, BLOCK, ASSOC, policy=pol)
        for is_write, addr in traces[name]:
            c.access(addr, is_write)
        rows.append({"trace": name, "policy": pol, "miss_rate_pct": round(100 * c.miss_rate, 3)})
        print(f"{name:14s} {pol:7s} miss rate={100 * c.miss_rate:6.2f}%")

save_csv("results/policies.csv", rows)
width = 0.2
plt.figure(figsize=(10, 4.8))
for i, pol in enumerate(POLICIES):
    ys = [next(r["miss_rate_pct"] for r in rows if r["trace"] == n and r["policy"] == pol) for n in NAMES]
    plt.bar([x + i * width for x in range(len(NAMES))], ys, width, label=pol)
plt.xticks([x + 1.5 * width for x in range(len(NAMES))], NAMES)
plt.ylabel("Miss rate (%)")
plt.title(f"Replacement policy comparison ({SIZE // 1024} KB, {ASSOC}-way, {BLOCK} B blocks)")
plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/policies.png", dpi=150)
print("saved results/policies.png")