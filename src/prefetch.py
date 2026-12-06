from .cache import Cache


class PrefetchCache(Cache):
    """A Cache that also prefetches the next `degree` blocks after every demand miss.

    Prefetches are not demand accesses, so they never change hits/misses.
    They do cost memory traffic (mem_reads) and can pollute the cache."""

    def __init__(self, *args, degree=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.degree = degree
        self.block_size = 1 << self.offset_bits
        self.pf_pending = set()      # (index, tag) of prefetched blocks nobody has used yet
        self.pf_issued = 0
        self.pf_useful = 0           # prefetched blocks that were later hit by a real access

    def access(self, addr, is_write, demand=True):
        tag, idx = self._split(addr)
        key = (idx, tag)
        was_pending = key in self.pf_pending
        hit = super().access(addr, is_write, demand)
        if not demand:
            return hit
        if hit:
            if was_pending:
                self.pf_useful += 1
                self.pf_pending.discard(key)
        else:
            self.pf_pending.discard(key)                 # a stale marker: that block was evicted unused
            base = addr & ~(self.block_size - 1)
            for k in range(1, self.degree + 1):
                self._prefetch(base + k * self.block_size)
        return hit

    def _prefetch(self, paddr):
        tag, idx = self._split(paddr)
        if tag in self.sets[idx]:
            return                                       # already here, nothing to do
        super().access(paddr, False, demand=False)       # fetch it like a miss, but not a demand access
        self.pf_issued += 1
        self.pf_pending.add((idx, tag))

    @property
    def accuracy(self):
        return self.pf_useful / self.pf_issued if self.pf_issued else 0.0