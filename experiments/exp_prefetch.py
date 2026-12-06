import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import save_csv, standard_traces
from src import trace as T
from src.cache import Cache
from src.prefetch import PrefetchCache

SIZE, BLOCK, ASSOC = 4 * 1024, 32, 2
DEGREES = [0, 1, 2, 4]

traces = standard_traces()
traces["sequential"] = list(T.gen_sequential(50000))
traces["stride 128B"] = list(T.gen_strided(30000, 128))
NAMES = ["sequential", "stride 128B", "matmul ikj", "quicksort", "linked list", "random 32KB"]

rows = []
for name in NAMES:
    base = Cache("L1", SIZE, BLOCK, ASSOC)
    for w, a in traces[name]:
        base.access(a, w)
    for d in DEGREES:
        c = PrefetchCache("L1", SIZE, BLOCK, ASSOC, degree=d)
        for w, a in traces[name]:
            c.access(a, w)
        coverage = (base.misses - c.misses) / base.misses if base.misses else 0.0
        extra = c.mem_reads / base.mem_reads - 1 if base.mem_reads else 0.0
        rows.append({"trace": name, "degree": d, "miss_rate_pct": round(100 * c.miss_rate, 3),
                     "accuracy_pct": round(100 * c.accuracy, 1), "coverage_pct": round(100 * coverage, 1),
                     "extra_traffic_pct": round(100 * extra, 1)})
        print(f"{name:12s} degree={d}  miss rate={100 * c.miss_rate:6.2f}%  accuracy={100 * c.accuracy:5.1f}%  "
              f"coverage={100 * coverage:6.1f}%  extra memory traffic={100 * extra:6.1f}%")

save_csv("results/prefetch.csv", rows)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
w = 0.2
for i, d in enumerate(DEGREES):
    a1.bar([x + i * w for x in range(len(NAMES))],
           [next(r["miss_rate_pct"] for r in rows if r["trace"] == n and r["degree"] == d) for n in NAMES],
           w, label="no prefetch" if d == 0 else f"degree {d}")
    if d:
        a2.bar([x + (i - 1) * w for x in range(len(NAMES))],
               [next(r["extra_traffic_pct"] for r in rows if r["trace"] == n and r["degree"] == d) for n in NAMES],
               w, label=f"degree {d}")
        a1.set_ylim(0, 125)
for ax, t, yl in ((a1, "Miss rate", "Miss rate (%)"), (a2, "Extra memory traffic vs no prefetch", "Extra traffic (%)")):
    ax.set_xticks([x + 1.5 * w for x in range(len(NAMES))])
    ax.set_xticklabels(NAMES, rotation=20)
    ax.set_title(t)
    ax.set_ylabel(yl)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(ncol=2 if ax is a1 else 1, loc="upper center" if ax is a1 else "upper left")
fig.suptitle(f"Next-line prefetcher ({SIZE // 1024} KB, {ASSOC}-way, {BLOCK} B blocks)")
fig.tight_layout()
fig.savefig("results/prefetch.png", dpi=150)
print("saved results/prefetch.png")