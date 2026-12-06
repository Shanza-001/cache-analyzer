import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import save_csv, standard_traces
from src.cache import Cache

SIZE, BLOCK, ASSOC = 4 * 1024, 32, 2
MODES = [
    ("write-back + allocate", dict(write_back=True, write_allocate=True)),
    ("write-through + allocate", dict(write_back=False, write_allocate=True)),
    ("write-through + no-allocate", dict(write_back=False, write_allocate=False)),
]
NAMES = ["matmul ikj", "quicksort", "random 32KB"]

traces = standard_traces()
rows = []
for name in NAMES:
    writes = sum(1 for w, _ in traces[name] if w)
    for label, opts in MODES:
        c = Cache("L1", SIZE, BLOCK, ASSOC, **opts)
        for is_write, addr in traces[name]:
            c.access(addr, is_write)
        rows.append({"trace": name, "mode": label, "cpu_writes": writes, "mem_writes": c.mem_writes,
                     "mem_reads": c.mem_reads, "miss_rate_pct": round(100 * c.miss_rate, 3)})
        print(f"{name:12s} {label:28s} CPU writes={writes:7d}  memory writes={c.mem_writes:7d}  "
              f"memory reads={c.mem_reads:7d}  miss rate={100 * c.miss_rate:5.2f}%")

save_csv("results/write_policy.csv", rows)
width = 0.25
plt.figure(figsize=(9, 4.8))
for i, (label, _) in enumerate(MODES):
    ys = [next(r["mem_writes"] for r in rows if r["trace"] == n and r["mode"] == label) for n in NAMES]
    plt.bar([x + i * width for x in range(len(NAMES))], ys, width, label=label)
plt.xticks([x + width for x in range(len(NAMES))], NAMES)
plt.ylabel("Writes reaching main memory")
plt.title("Write policy: memory write traffic")
plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/write_policy.png", dpi=150)
print("saved results/write_policy.png")