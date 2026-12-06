import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import save_csv, standard_traces
from src.cache import Cache

SIZE, ASSOC = 4 * 1024, 2
BLOCKS = [16, 32, 64, 128, 256]
NAMES = ["matmul ikj", "quicksort", "linked list", "binary search"]
HIT_TIME = 1
MEM_LATENCY = 40          # cycles before the first byte arrives
BYTES_PER_CYCLE = 4       # then the block streams in at this speed

traces = standard_traces()
rows = []
for name in NAMES:
    for block in BLOCKS:
        c = Cache("L1", SIZE, block, ASSOC)
        for is_write, addr in traces[name]:
            c.access(addr, is_write)
        traffic_kb = c.mem_reads * block / 1024                 # data pulled in from memory
        penalty = MEM_LATENCY + block / BYTES_PER_CYCLE         # a bigger block takes longer to fetch
        amat = HIT_TIME + c.miss_rate * penalty
        rows.append({"trace": name, "block": block, "miss_rate_pct": round(100 * c.miss_rate, 3),
                     "mem_traffic_kb": round(traffic_kb, 1), "amat_cycles": round(amat, 3)})
        print(f"{name:14s} block={block:3d}B  miss rate={100 * c.miss_rate:6.2f}%  "
              f"traffic={traffic_kb:9.1f} KB  AMAT={amat:6.2f} cycles")

save_csv("results/blocksize.csv", rows)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
panels = [("miss_rate_pct", "Miss rate (%)", "Miss rate"),
          ("mem_traffic_kb", "Data fetched from memory (KB)", "Memory traffic"),
          ("amat_cycles", "AMAT (cycles)", "Average memory access time")]
for ax, (key, ylab, title) in zip(axes, panels):
    for name in NAMES:
        sub = [r for r in rows if r["trace"] == name]
        ax.plot([r["block"] for r in sub], [r[key] for r in sub], marker="o", label=name)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Block size (bytes)")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
axes[1].set_yscale("log")
axes[0].legend()
fig.suptitle(f"Block size effect ({SIZE // 1024} KB, {ASSOC}-way cache; miss penalty = {MEM_LATENCY} + block/{BYTES_PER_CYCLE} cycles)")
fig.tight_layout()
fig.savefig("results/blocksize.png", dpi=150)
print("saved results/blocksize.png")