import random

from src.cache import Cache
from src.twolevel import TwoLevel


def random_accesses(seed, n=6000, footprint=4096):
    rng = random.Random(seed)
    return [(rng.random() < 0.3, rng.randrange(0, footprint, 4)) for _ in range(n)]


def run(policy, trace, l1=128, l2=512, block=32, a1=2, a2=4):
    h = TwoLevel(l1, l2, block, a1, a2, policy)
    for w, a in trace:
        h.access(a, w)
    return h


def test_exclusive_uses_both_levels_as_one_big_cache():
    # L1 holds 1 block, L2 holds 1 block. Alternating A B A B: exclusive keeps both blocks on chip.
    seq = [(False, a) for a in (0x00, 0x20, 0x00, 0x20)]
    exc = TwoLevel(32, 32, 32, 1, 1, "EXCLUSIVE")
    nine = TwoLevel(32, 32, 32, 1, 1, "NINE")
    for w, a in seq:
        exc.access(a, w)
        nine.access(a, w)
    assert exc.mem_reads == 2
    assert nine.mem_reads == 4


def test_inclusive_invariant_l1_is_subset_of_l2():
    h = run("INCLUSIVE", random_accesses(1))
    assert h.l1.blocks() <= h.l2.blocks()
    assert h.back_invalidations > 0


def test_exclusive_invariant_no_block_in_both_levels():
    h = run("EXCLUSIVE", random_accesses(2))
    assert not (h.l1.blocks() & h.l2.blocks())


def test_l1_behaves_like_a_plain_cache_for_nine_and_exclusive():
    # neither policy ever removes anything from L1 behind its back, so L1 alone must match a single cache
    trace = random_accesses(3)
    plain = Cache("L1", 128, 32, 2)
    for w, a in trace:
        plain.access(a, w)
    for policy in ("NINE", "EXCLUSIVE"):
        h = run(policy, trace)
        assert (h.l1_hits, h.l1_misses) == (plain.hits, plain.misses)


def test_counters_add_up():
    for policy in ("NINE", "INCLUSIVE", "EXCLUSIVE"):
        h = run(policy, random_accesses(4))
        assert h.l1_hits + h.l1_misses == 6000
        assert h.l2_hits + h.l2_misses == h.l1_misses
        assert h.mem_reads == h.l2_misses


def test_huge_l2_makes_all_policies_agree_on_memory_reads():
    trace = random_accesses(5)
    reads = {p: run(p, trace, l2=1 << 20).mem_reads for p in ("NINE", "INCLUSIVE", "EXCLUSIVE")}
    assert len(set(reads.values())) == 1