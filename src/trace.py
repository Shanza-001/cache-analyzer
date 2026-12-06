import random


def read_simple(path):
    """Reads lines like  R 0x1000  or  W 0x2000."""
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 2 and p[0] in ("R", "W"):
                yield p[0] == "W", int(p[1], 16)


def read_lackey(path):
    """Reads Valgrind lackey output (data accesses only). Used later on Linux/WSL."""
    with open(path) as f:
        for line in f:
            if line[:2] in (" L", " S", " M"):
                kind = line[1]
                addr = int(line[3:].split(",")[0], 16)
                if kind == "M":                 # modify = load then store
                    yield False, addr
                    yield True, addr
                else:
                    yield kind == "S", addr


def write_simple(path, trace):
    with open(path, "w") as f:
        for is_write, addr in trace:
            f.write(f"{'W' if is_write else 'R'} 0x{addr:x}\n")


def gen_sequential(n, base=0x10000, step=4):
    for i in range(n):
        yield False, base + i * step


def gen_strided(n, stride, base=0x10000, footprint=1 << 20):
    for i in range(n):
        yield False, base + (i * stride) % footprint


def gen_random(n, footprint=1 << 20, base=0x10000, write_ratio=0.2, seed=1):
    rng = random.Random(seed)
    for _ in range(n):
        yield rng.random() < write_ratio, base + rng.randrange(0, footprint, 4)


def gen_matmul(n=64, order="ijk", tile=16):
    """Memory accesses of C = A x B for n x n matrices of 8-byte doubles (row-major).
    order: 'ijk' (walks B by column, bad), 'ikj' (walks rows, good), 'tiled' (blocked)."""
    base_a = 0x100000
    base_b = base_a + n * n * 8
    base_c = base_b + n * n * 8

    def a(i, j):
        return base_a + (i * n + j) * 8

    def b(i, j):
        return base_b + (i * n + j) * 8

    def c(i, j):
        return base_c + (i * n + j) * 8

    if order == "ijk":
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    yield False, a(i, k)
                    yield False, b(k, j)
                yield False, c(i, j)
                yield True, c(i, j)
    elif order == "ikj":
        for i in range(n):
            for k in range(n):
                yield False, a(i, k)
                for j in range(n):
                    yield False, b(k, j)
                    yield False, c(i, j)
                    yield True, c(i, j)
    elif order == "tiled":
        for ii in range(0, n, tile):
            for kk in range(0, n, tile):
                for jj in range(0, n, tile):
                    for i in range(ii, min(ii + tile, n)):
                        for k in range(kk, min(kk + tile, n)):
                            yield False, a(i, k)
                            for j in range(jj, min(jj + tile, n)):
                                yield False, b(k, j)
                                yield False, c(i, j)
                                yield True, c(i, j)
    else:
        raise ValueError("order must be ijk, ikj or tiled")
    

# ---------------------------------------------------------------------------
# Stage 2: more realistic workloads
# ---------------------------------------------------------------------------

def gen_loop(footprint, passes=4, base=0x10000, step=4):
    """Sweep an array of `footprint` bytes `passes` times (reads only)."""
    for _ in range(passes):
        for off in range(0, footprint, step):
            yield False, base + off


def gen_quicksort(n=3000, seed=1, base=0x200000, elem=4):
    """Real quicksort on random data. Every array read and write becomes an access."""
    rng = random.Random(seed)
    data = [rng.randrange(1 << 30) for _ in range(n)]
    out = []

    def rd(i):
        out.append((False, base + i * elem))
        return data[i]

    def wr(i, v):
        out.append((True, base + i * elem))
        data[i] = v

    stack = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        pivot = rd(hi)
        i = lo
        for j in range(lo, hi):
            vj = rd(j)
            if vj < pivot:
                vi = rd(i)
                wr(i, vj)
                wr(j, vi)
                i += 1
        vi = rd(i)
        wr(i, pivot)
        wr(hi, vi)
        stack.append((lo, i - 1))
        stack.append((i + 1, hi))
    yield from out


def gen_linked_list(n=2000, passes=10, seed=1, base=0x400000, node=16):
    """Pointer chasing: nodes sit at random places in a heap 4x bigger than the list."""
    rng = random.Random(seed)
    slots = rng.sample(range(n * 4), n)
    for _ in range(passes):
        for k in range(n):
            addr = base + slots[k] * node
            yield False, addr + 8        # read the value field
            yield False, addr            # read the next pointer


def gen_binary_search(n=4096, queries=4000, seed=1, base=0x300000, elem=4):
    """Repeated binary searches in a sorted array of n elements."""
    rng = random.Random(seed)
    for _ in range(queries):
        target = rng.randrange(n)
        lo, hi = 0, n - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            yield False, base + mid * elem
            if mid == target:
                break
            if mid < target:
                lo = mid + 1
            else:
                hi = mid - 1
    