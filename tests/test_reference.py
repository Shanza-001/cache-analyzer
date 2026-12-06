import random

from src.cache import Cache
from src.reference import RefCache


def random_trace(rng, n, footprint):
    for _ in range(n):
        yield rng.random() < 0.3, rng.randrange(0, footprint, 4)


def compare(size, block, assoc, policy, wb, wa, trace):
    real = Cache("L1", size, block, assoc, policy=policy, write_back=wb, write_allocate=wa)
    ref = RefCache(size, block, assoc, policy=policy, write_back=wb, write_allocate=wa)
    for is_write, addr in trace:
        real.access(addr, is_write)
        ref.access(addr, is_write)
    mine = (real.hits, real.misses, real.writebacks, real.mem_reads, real.mem_writes)
    return mine, ref.counters()


def test_matches_reference_on_many_random_configs():
    rng = random.Random(2026)
    checked = 0
    while checked < 150:
        size = rng.choice([128, 256, 512, 1024, 4096])
        block = rng.choice([16, 32, 64])
        assoc = rng.choice([1, 2, 4, 8])
        if size < block * assoc:
            continue
        policy = rng.choice(["LRU", "FIFO"])
        wb = rng.choice([True, False])
        wa = rng.choice([True, False])
        trace = list(random_trace(rng, 3000, size * 4))
        mine, ref = compare(size, block, assoc, policy, wb, wa, trace)
        assert mine == ref, f"mismatch for {(size, block, assoc, policy, wb, wa)}: {mine} vs {ref}"
        checked += 1
