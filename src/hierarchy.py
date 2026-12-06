from .cache import Cache


def build(levels):
    """levels: list of dicts, L1 first. Returns linked Cache objects [L1, L2, ...]."""
    caches = []
    below = None
    for cfg in reversed(levels):
        c = Cache(
            cfg["name"], cfg["size"], cfg["block"], cfg["assoc"],
            policy=cfg.get("policy", "LRU"),
            write_back=cfg.get("write_back", True),
            write_allocate=cfg.get("write_allocate", True),
            hit_time=cfg.get("hit_time", 1),
            next_level=below,
        )
        caches.append(c)
        below = c
    caches.reverse()
    return caches


def run(caches, trace):
    """Feed a trace (is_write, addr) into L1. Returns the number of accesses."""
    first = caches[0]
    count = 0
    for is_write, addr in trace:
        first.access(addr, is_write)
        count += 1
    return count