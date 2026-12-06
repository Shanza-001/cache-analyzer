from src.hierarchy import build, run
from src.stats import report
from src.trace import gen_matmul

LEVELS = [
    {"name": "L1", "size": 8 * 1024, "block": 64, "assoc": 2, "hit_time": 1},
    {"name": "L2", "size": 64 * 1024, "block": 64, "assoc": 8, "hit_time": 10},
]
MEM_TIME = 100

for order in ("ijk", "ikj", "tiled"):
    caches = build(LEVELS)
    n = run(caches, gen_matmul(64, order))
    print(f"\n=== Matrix multiply, loop order {order}  ({n} accesses) ===")
    print(report(caches, MEM_TIME))