import random

from src.cache import Cache
from src.prefetch import PrefetchCache


def test_next_line_prefetch_halves_sequential_misses():
    plain = Cache("L1", 1024, 16, 2)
    pf = PrefetchCache("L1", 1024, 16, 2, degree=1)
    for i in range(8):                                   # one access per block, 8 blocks in a row
        plain.access(i * 16, False)
        pf.access(i * 16, False)
    assert plain.misses == 8
    assert pf.misses == 4                                # every second block was already prefetched
    assert pf.pf_issued == 4 and pf.pf_useful == 4


def test_prefetches_are_not_demand_accesses():
    rng = random.Random(9)
    pf = PrefetchCache("L1", 512, 32, 2, degree=2)
    for _ in range(3000):
        pf.access(rng.randrange(0, 8192, 4), rng.random() < 0.2)
    assert pf.hits + pf.misses == 3000
    assert pf.pf_useful <= pf.pf_issued


def test_degree_zero_equals_no_prefetching():
    rng = random.Random(10)
    trace = [(rng.random() < 0.3, rng.randrange(0, 4096, 4)) for _ in range(3000)]
    plain = Cache("L1", 512, 32, 2)
    pf = PrefetchCache("L1", 512, 32, 2, degree=0)
    for w, a in trace:
        plain.access(a, w)
        pf.access(a, w)
    assert (pf.hits, pf.misses, pf.mem_reads) == (plain.hits, plain.misses, plain.mem_reads)