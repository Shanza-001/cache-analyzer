from collections import OrderedDict

from .cache import Cache


def classify(size, block, assoc, trace, policy="LRU"):
    """Run a single-level cache and sort every miss into compulsory / capacity / conflict."""
    cache = Cache("L1", size, block, assoc, policy=policy)
    shadow = OrderedDict()               # fully associative LRU cache of the same total size
    shadow_capacity = size // block
    seen = set()                         # every block touched so far
    out = {"hits": 0, "compulsory": 0, "capacity": 0, "conflict": 0}

    for is_write, addr in trace:
        b = addr >> cache.offset_bits
        shadow_hit = b in shadow
        if shadow_hit:
            shadow.move_to_end(b)
        else:
            shadow[b] = True
            if len(shadow) > shadow_capacity:
                shadow.popitem(last=False)

        if cache.access(addr, is_write):
            out["hits"] += 1
        elif b not in seen:
            out["compulsory"] += 1       # first time this block is ever used
        elif not shadow_hit:
            out["capacity"] += 1         # even a fully associative cache would miss
        else:
            out["conflict"] += 1         # only the limited associativity caused it
        seen.add(b)

    out["accesses"] = cache.accesses
    return out