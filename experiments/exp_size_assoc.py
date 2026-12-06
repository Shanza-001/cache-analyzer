import csv

import matplotlib
matplotlib.use("Agg")                    # draw straight to a file, no window
import matplotlib.pyplot as plt

from src.cache import Cache
from src.trace import gen_matmul

SIZES_KB = [1, 2, 4, 8, 16, 32, 64, 128]
ASSOCS = [1, 2, 4, 8]

trace = list(gen_matmul(64, "ikj"))
print("trace length:", len(trace))

rows = []
for assoc in ASSOCS:
    for kb in SIZES_KB:
        cache = Cache("L1", kb * 1024, 64, assoc)
        for is_write, addr in trace:
            cache.access(addr, is_write)
        rows.append({"assoc": assoc, "size_kb": kb, "miss_rate": cache.miss_rate})
        print(f"assoc={assoc}  size={kb}KB  miss rate={cache.miss_rate:.2%}")

with open("results/size_assoc.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["assoc", "size_kb", "miss_rate"])
    writer.writeheader()
    writer.writerows(rows)

plt.figure(figsize=(7, 4.5))
for assoc in ASSOCS:
    xs = [r["size_kb"] for r in rows if r["assoc"] == assoc]
    ys = [r["miss_rate"] * 100 for r in rows if r["assoc"] == assoc]
    plt.plot(xs, ys, marker="o", label=f"{assoc}-way")
plt.xscale("log", base=2)
plt.xlabel("L1 cache size (KB)")
plt.ylabel("Miss rate (%)")
plt.title("Miss rate vs cache size (matrix multiply ikj, 64 B blocks)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/size_assoc.png", dpi=150)
print("saved results/size_assoc.png")