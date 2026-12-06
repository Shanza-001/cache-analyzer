class RefCache:
    """A deliberately SIMPLE, independent cache model used only to check src/cache.py.

    It uses plain lists and division/modulo instead of bit tricks and OrderedDict,
    so a bug in one implementation is very unlikely to also appear in the other.
    Single level only (it talks straight to main memory)."""

    def __init__(self, size, block, assoc, policy="LRU", write_back=True, write_allocate=True):
        self.block = block
        self.assoc = assoc
        self.policy = policy
        self.write_back = write_back
        self.write_allocate = write_allocate
        self.num_sets = size // (block * assoc)
        self.sets = [[] for _ in range(self.num_sets)]   # each: list of [block_number, dirty], oldest first
        self.hits = self.misses = self.writebacks = 0
        self.mem_reads = self.mem_writes = 0

    def access(self, addr, is_write):
        number = addr // self.block
        ways = self.sets[number % self.num_sets]

        for pos, entry in enumerate(ways):
            if entry[0] == number:                       # hit
                self.hits += 1
                if self.policy == "LRU":
                    ways.append(ways.pop(pos))           # move to the newest position
                if is_write:
                    if self.write_back:
                        entry[1] = True
                    else:
                        self.mem_writes += 1
                return

        self.misses += 1                                 # miss
        if is_write and not self.write_allocate:
            self.mem_writes += 1
            return
        self.mem_reads += 1
        if len(ways) == self.assoc:
            old = ways.pop(0)                            # oldest entry is the victim
            if old[1]:
                self.writebacks += 1
                self.mem_writes += 1
        ways.append([number, is_write and self.write_back])
        if is_write and not self.write_back:
            self.mem_writes += 1

    def counters(self):
        return (self.hits, self.misses, self.writebacks, self.mem_reads, self.mem_writes)
