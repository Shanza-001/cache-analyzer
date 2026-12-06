import random

from src.cache import Cache
from src.reference import RefCache


def test_plru_with_two_ways_is_exactly_lru():
    # with 2 ways, one tree bit is enough to remember the true LRU order
    rng = random.Random(11)
    for assoc in (1, 2):
        plru = Cache("L1", 256, 16, assoc, policy="PLRU")
        ref = RefCache(256, 16, assoc, policy="LRU")
        for _ in range(4000):
            addr = rng.randrange(0, 2048, 4)
            plru.access(addr, False)
            ref.access(addr, False)
        assert (plru.hits, plru.misses) == (ref.hits, ref.misses)


def test_plru_differs_from_lru_with_four_ways():
    # one set, 4 ways. Sequence A B C D A E: true LRU evicts B, tree-PLRU evicts C.
    seq = (0x00, 0x10, 0x20, 0x30, 0x00, 0x40)
    plru = Cache("L1", 64, 16, 4, policy="PLRU")
    lru = Cache("L1", 64, 16, 4, policy="LRU")
    for a in seq:
        plru.access(a, False)
        lru.access(a, False)
    assert plru.access(0x10, False) is True      # B survived under PLRU
    assert lru.access(0x10, False) is False      # B was evicted under LRU


def test_plru_never_overfills_a_set():
    rng = random.Random(3)
    c = Cache("L1", 512, 32, 4, policy="PLRU")
    for _ in range(5000):
        c.access(rng.randrange(0, 8192, 4), rng.random() < 0.3)
    assert all(len(s) <= 4 for s in c.sets)
    assert c.hits + c.misses == 5000