import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import save_csv, standard_traces
from src.classify3c import classify

SIZE, BLOCK = 4 * 1024, 32
FA = SIZE // BLOCK                                   # fully associative = one set
ASSOCS = [1, 2, 4, 8, FA]
LABELS = ["1-way", "2-way", "4-way", "8-way", "full"]
NAMES = ["matmul ijk", "quicksort", "linked list", "loop 6KB"]

traces = standard_traces()
rows = []
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=False)
for ax, name in zip(axes.flat, NAMES):
    parts = {"compulsory": [], "capacity": [], "conflict": []}
    for assoc in ASSOCS:
        r = classify(SIZE, BLOCK, assoc, traces[name])
        for k in parts:
            parts[k].append(100 * r[k] / r["accesses"])
        rows.append({"trace": name, "assoc": assoc, **{k: r[k] for k in parts}, "accesses": r["accesses"]})
        print(f"{name:14s} assoc={assoc:3d}  compulsory={r['compulsory']:6d}  "
              f"capacity={r['capacity']:6d}  conflict={r['conflict']:6d}")
    bottom = [0] * len(ASSOCS)
    for k, color in zip(parts, ["#4c72b0", "#dd8452", "#55a868"]):
        ax.bar(LABELS, parts[k], bottom=bottom, label=k, color=color)
        bottom = [b + v for b, v in zip(bottom, parts[k])]
    ax.set_title(name)
    ax.set_ylabel("misses (% of accesses)")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3)
fig.suptitle(f"3C miss breakdown ({SIZE // 1024} KB cache, {BLOCK} B blocks)")
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.savefig("results/three_c.png", dpi=150)
save_csv("results/three_c.csv", rows)
print("saved results/three_c.png")