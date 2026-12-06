import pytest

from src.cache import Cache
from src.hierarchy import build


def test_direct_mapped_conflict():
    c = Cache("L1", 64, 16, 1)                  # 4 sets, 16-byte blocks
    for a in (0x00, 0x40, 0x00):                # 0x00 and 0x40 map to the same set
        c.access(a, False)
    assert (c.hits, c.misses) == (0, 3)


def test_two_way_removes_conflict():
    c = Cache("L1", 128, 16, 2)                 # 4 sets, 2 ways
    for a in (0x00, 0x40, 0x00):
        c.access(a, False)
    assert (c.hits, c.misses) == (1, 2)


def test_lru_vs_fifo():
    seq = (0x00, 0x10, 0x00, 0x20, 0x00)        # A B A C A in a single 2-way set
    lru = Cache("L1", 32, 16, 2, policy="LRU")
    fifo = Cache("L1", 32, 16, 2, policy="FIFO")
    for a in seq:
        lru.access(a, False)
        fifo.access(a, False)
    assert (lru.hits, lru.misses) == (2, 3)
    assert (fifo.hits, fifo.misses) == (1, 4)


def test_dirty_eviction_causes_writeback():
    c = Cache("L1", 16, 16, 1)                  # room for exactly one block
    c.access(0x00, True)                        # write miss -> block is dirty
    c.access(0x10, False)                       # evicts the dirty block
    assert c.writebacks == 1
    assert c.mem_writes == 1


def test_write_through_no_allocate():
    c = Cache("L1", 64, 16, 1, write_back=False, write_allocate=False)
    c.access(0x00, True)                        # write miss, block NOT installed
    c.access(0x00, False)                       # so this read misses too
    assert c.misses == 2
    assert c.mem_writes == 1
    assert c.writebacks == 0


def test_write_through_hit_forwards_write():
    c = Cache("L1", 64, 16, 1, write_back=False)
    c.access(0x00, False)
    c.access(0x00, True)
    assert c.hits == 1
    assert c.mem_writes == 1


def test_two_level_hierarchy_counts():
    l1, l2 = build([
        {"name": "L1", "size": 64, "block": 16, "assoc": 1},
        {"name": "L2", "size": 256, "block": 16, "assoc": 4},
    ])
    for a in (0x00, 0x40, 0x00):
        l1.access(a, False)
    assert (l1.hits, l1.misses) == (0, 3)
    assert (l2.hits, l2.misses) == (1, 2)


def test_bad_sizes_are_rejected():
    with pytest.raises(ValueError):
        Cache("L1", 100, 16, 1)