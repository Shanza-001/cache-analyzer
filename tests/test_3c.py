from src.classify3c import classify


def test_conflict_misses():
    # 4 blocks, direct mapped. 0x00 and 0x40 collide, but 4 blocks of space are plenty.
    r = classify(64, 16, 1, [(False, a) for a in (0x00, 0x40, 0x00, 0x40)])
    assert (r["compulsory"], r["capacity"], r["conflict"]) == (2, 0, 2)


def test_capacity_misses():
    # fully associative, 4 blocks, sweeping 5 blocks twice: LRU misses every time
    sweep = [(False, b * 16) for b in range(5)] * 2
    r = classify(64, 16, 4, sweep)
    assert (r["compulsory"], r["capacity"], r["conflict"]) == (5, 5, 0)


def test_all_misses_are_classified():
    import random
    rng = random.Random(5)
    t = [(False, rng.randrange(0, 4096, 4)) for _ in range(5000)]
    r = classify(512, 32, 2, t)
    assert r["hits"] + r["compulsory"] + r["capacity"] + r["conflict"] == r["accesses"]