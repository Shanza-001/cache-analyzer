from collections import OrderedDict


class Level:
    """A set-associative LRU array of blocks. Keys are full block numbers (address // block size)."""

    def __init__(self, size, block, assoc):
        self.assoc = assoc
        self.num_sets = size // (block * assoc)
        self.sets = [OrderedDict() for _ in range(self.num_sets)]   # block number -> dirty

    def _set(self, b):
        return self.sets[b % self.num_sets]

    def has(self, b):
        return b in self._set(b)

    def touch(self, b):
        self._set(b).move_to_end(b)

    def set_dirty(self, b):
        self._set(b)[b] = True

    def remove(self, b):
        """Remove a block and return its dirty bit."""
        return self._set(b).pop(b)

    def insert(self, b, dirty):
        """Insert a block. Returns (victim_block, victim_dirty) if something was evicted, else None."""
        s = self._set(b)
        victim = None
        if len(s) >= self.assoc:
            victim = s.popitem(last=False)          # the least recently used block
        s[b] = dirty
        return victim

    def blocks(self):
        return {b for s in self.sets for b in s}


class TwoLevel:
    """L1 + L2 with three ways of relating the two levels.

    NINE       non-inclusive, non-exclusive: L2 fills on every miss, nothing is forced either way.
    INCLUSIVE  everything in L1 is also in L2; when L2 evicts a block it is removed from L1 too.
    EXCLUSIVE  a block lives in L1 or in L2, never both; L2 only receives L1's victims.
    Both levels are write-back + write-allocate with LRU and use the same block size."""

    def __init__(self, l1_size, l2_size, block, l1_assoc, l2_assoc, policy="NINE",
                 l1_time=1, l2_time=10):
        policy = policy.upper()
        if policy not in ("NINE", "INCLUSIVE", "EXCLUSIVE"):
            raise ValueError("policy must be NINE, INCLUSIVE or EXCLUSIVE")
        self.policy = policy
        self.offset_bits = block.bit_length() - 1
        self.l1 = Level(l1_size, block, l1_assoc)
        self.l2 = Level(l2_size, block, l2_assoc)
        self.l1_time, self.l2_time = l1_time, l2_time
        self.l1_hits = self.l1_misses = 0
        self.l2_hits = self.l2_misses = 0          # demand lookups that came from an L1 miss
        self.mem_reads = self.mem_writes = 0
        self.back_invalidations = 0

    # ---- helpers -----------------------------------------------------------
    def _install_l2(self, b, dirty):
        victim = self.l2.insert(b, dirty)
        if victim is None:
            return
        vb, vdirty = victim
        if self.policy == "INCLUSIVE" and self.l1.has(vb):      # keep L1 a subset of L2
            vdirty = self.l1.remove(vb) or vdirty
            self.back_invalidations += 1
        if vdirty:
            self.mem_writes += 1

    def _install_l1(self, b, dirty):
        victim = self.l1.insert(b, dirty)
        if victim is None:
            return
        vb, vdirty = victim
        if self.policy == "EXCLUSIVE":                          # every L1 victim moves down to L2
            v2 = self.l2.insert(vb, vdirty)
            if v2 is not None and v2[1]:
                self.mem_writes += 1
        elif vdirty:                                            # NINE / INCLUSIVE: write back only if dirty
            if self.l2.has(vb):
                self.l2.touch(vb)
                self.l2.set_dirty(vb)
            else:
                self.mem_writes += 1                            # L2 no longer has it (NINE only)

    # ---- one CPU access ----------------------------------------------------
    def access(self, addr, is_write):
        b = addr >> self.offset_bits
        if self.l1.has(b):
            self.l1_hits += 1
            self.l1.touch(b)
            if is_write:
                self.l1.set_dirty(b)
            return
        self.l1_misses += 1
        dirty = False
        if self.l2.has(b):
            self.l2_hits += 1
            if self.policy == "EXCLUSIVE":
                dirty = self.l2.remove(b)                       # the block moves up to L1
            else:
                self.l2.touch(b)
        else:
            self.l2_misses += 1
            self.mem_reads += 1
            if self.policy != "EXCLUSIVE":                      # exclusive fetches straight into L1
                self._install_l2(b, False)
        self._install_l1(b, dirty or is_write)

    # ---- results -----------------------------------------------------------
    @property
    def accesses(self):
        return self.l1_hits + self.l1_misses

    @property
    def l1_miss_rate(self):
        return self.l1_misses / self.accesses if self.accesses else 0.0

    @property
    def l2_local_miss_rate(self):
        return self.l2_misses / self.l1_misses if self.l1_misses else 0.0

    def amat(self, mem_time=100):
        return self.l1_time + self.l1_miss_rate * (self.l2_time + self.l2_local_miss_rate * mem_time)