import math
import random
from collections import OrderedDict


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


class Cache:
    """One cache level. Levels are chained with next_level (None = main memory)."""

    def __init__(self, name, size, block_size, assoc, policy="LRU",
                 write_back=True, write_allocate=True, hit_time=1, next_level=None):
        if not (_is_pow2(size) and _is_pow2(block_size) and _is_pow2(assoc)):
            raise ValueError("size, block_size and assoc must be powers of two")
        if size < block_size * assoc:
            raise ValueError("cache is too small for this block size and associativity")
        self.name = name
        self.policy = policy.upper()
        if self.policy not in ("LRU", "FIFO", "RANDOM", "PLRU"):
            raise ValueError("policy must be LRU, FIFO, RANDOM or PLRU")
        self.assoc = assoc
        self.hit_time = hit_time
        self.next = next_level
        self.write_back = write_back
        self.write_allocate = write_allocate
        self.num_sets = size // (block_size * assoc)
        self.offset_bits = int(math.log2(block_size))
        self.index_bits = int(math.log2(self.num_sets))
        # one OrderedDict per set: tag -> dirty bit. The first entry is the oldest.
        self.sets = [OrderedDict() for _ in range(self.num_sets)]
        if self.policy == "PLRU":
            # tree pseudo-LRU needs fixed "ways": which tag sits in which way,
            # plus assoc-1 tree bits per set
            self.slot_tag = [[None] * assoc for _ in range(self.num_sets)]
            self.way_of = [dict() for _ in range(self.num_sets)]
            self.tree = [[0] * (assoc - 1) for _ in range(self.num_sets)]
        self.hits = 0          # demand hits (accesses that came from the CPU side)
        self.misses = 0        # demand misses
        self.writebacks = 0    # dirty blocks evicted from this cache
        self.mem_reads = 0     # only used when this is the last level
        self.mem_writes = 0

    @property
    def accesses(self):
        return self.hits + self.misses

    @property
    def miss_rate(self):
        return self.misses / self.accesses if self.accesses else 0.0

    def _split(self, addr):
        block = addr >> self.offset_bits
        return block >> self.index_bits, block & (self.num_sets - 1)   # tag, index

    def _read_below(self, addr, demand):
        if self.next:
            self.next.access(addr, False, demand)
        else:
            self.mem_reads += 1

    def _write_below(self, addr):
        if self.next:
            self.next.access(addr, True, False)   # not a demand access
        else:
            self.mem_writes += 1

    # ---- tree pseudo-LRU helpers -------------------------------------------
    def _plru_touch(self, idx, way):
        """Point every tree bit on the path AWAY from the way just used."""
        bits = self.tree[idx]
        node = way + self.assoc - 1
        while node > 0:
            parent = (node - 1) // 2
            bits[parent] = 1 if node == 2 * parent + 1 else 0
            node = parent

    def _plru_victim_way(self, idx):
        """Follow the tree bits down to the way that was used least recently (roughly)."""
        bits = self.tree[idx]
        node = 0
        while node < self.assoc - 1:
            node = 2 * node + 1 + bits[node]
        return node - (self.assoc - 1)

    def access(self, addr, is_write, demand=True):
        """Returns True on a hit, False on a miss."""
        tag, idx = self._split(addr)
        s = self.sets[idx]

        if tag in s:                                    # ---- HIT
            if demand:
                self.hits += 1
            if self.policy == "LRU":
                s.move_to_end(tag)                      # now the newest
            elif self.policy == "PLRU":
                self._plru_touch(idx, self.way_of[idx][tag])
            if is_write:
                if self.write_back:
                    s[tag] = True                       # mark dirty
                else:
                    self._write_below(addr)             # write-through
            return True

        if demand:                                      # ---- MISS
            self.misses += 1
        if is_write and not self.write_allocate:
            self._write_below(addr)                     # no-write-allocate
            return False
        self._read_below(addr, demand)                  # fetch the block
        if len(s) >= self.assoc:
            self._evict(s, idx)
        s[tag] = bool(is_write and self.write_back)
        if self.policy == "PLRU":
            way = self.slot_tag[idx].index(None)        # the free way
            self.slot_tag[idx][way] = tag
            self.way_of[idx][tag] = way
            self._plru_touch(idx, way)
        if is_write and not self.write_back:
            self._write_below(addr)                     # write-through
        return False

    def _evict(self, s, idx):
        if self.policy == "RANDOM":
            victim = random.choice(list(s))
        elif self.policy == "PLRU":
            way = self._plru_victim_way(idx)
            victim = self.slot_tag[idx][way]
            self.slot_tag[idx][way] = None
            del self.way_of[idx][victim]
        else:                                           # LRU and FIFO: oldest entry
            victim = next(iter(s))
        dirty = s.pop(victim)
        if dirty:
            self.writebacks += 1
            victim_addr = ((victim << self.index_bits) | idx) << self.offset_bits
            self._write_below(victim_addr)