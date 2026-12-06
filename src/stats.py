def amat(caches, mem_time):
    """Average memory access time, computed from memory upward."""
    t = mem_time
    for c in reversed(caches):
        t = c.hit_time + c.miss_rate * t
    return t


def report(caches, mem_time):
    lines = []
    for c in caches:
        lines.append(
            f"{c.name}: accesses={c.accesses}  hits={c.hits}  misses={c.misses}  "
            f"miss rate={c.miss_rate:.2%}  writebacks={c.writebacks}"
        )
    last = caches[-1]
    lines.append(f"Memory: reads={last.mem_reads}  writes={last.mem_writes}")
    lines.append(f"AMAT = {amat(caches, mem_time):.2f} cycles")
    return "\n".join(lines)