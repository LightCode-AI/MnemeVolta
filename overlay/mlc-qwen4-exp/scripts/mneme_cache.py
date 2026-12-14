"""Process-local LRU of committed prompt states, shared by the two service slots."""

from array import array
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock


def cache_budget(value=None):
    """Return a byte budget. Only an unset variable gets the 16 GiB default."""
    if value is None:
        return 16 << 30
    if (not value.isascii() or not value.isdecimal() or len(value) > 10 or
            int(value) > 1048576):
        raise ValueError('QV_CONTEXT_CACHE_MIB must be an integer from 0 to 1048576')
    return int(value) << 20


class RankBackend:
    """Both ranks are addressed by a single Disco call; only scalar replies leave them."""

    def __init__(self, target):
        self.target = target
        self.chunk = target.chunk
        self._prefix = target.call('mlc.qwen4_long_cache.host_prefix')
        self._drop = target.call('mlc.qwen4_long_cache.drop_prefix')

    @staticmethod
    def _both(result):
        return [int(result.debug_get_from_remote(rank)) for rank in (0, 1)]

    def _call(self, slot, handle, n, load):
        return self._both(self._prefix(self.target.cache, self.target.rnn, slot.index, n, handle, load))

    def sizes(self, slot, n):
        return self._call(slot, 0, n, False)

    def save(self, slot, handle, n):
        return self._call(slot, handle, n, False)

    def restore(self, slot, handle, n):
        return self._call(slot, handle, n, True)

    def drop(self, handle):
        self._both(self._drop(self.target.cache, handle))

    def reset(self, slot):
        self.target.reset(slot)


@dataclass(frozen=True)
class Entry:
    handle: int
    length: int
    anchor: int
    charge: int


class ContextCache:
    """The scheduler is the sole writer. Health readers only see published counters."""

    def __init__(self, backend, budget_bytes):
        if budget_bytes < 0:
            raise ValueError('negative cache size')
        self.backend = backend
        self.budget = budget_bytes
        self.entries = OrderedDict()
        self.used = self.serial = 0
        self.hits = self.misses = self.evictions = self.skipped = self.reused = 0
        self._lock = Lock()
        self._publish()

    def _publish(self):
        with self._lock:
            self._stats = dict(policy='lru', budget_bytes=self.budget, used_bytes=self.used,
                               entries=len(self.entries), hits=self.hits, misses=self.misses,
                               evictions=self.evictions, skipped=self.skipped, reused_tokens=self.reused)

    def stats(self):
        with self._lock:
            return self._stats.copy()

    def _remove(self, key):
        entry = self.entries[key]
        self.backend.drop(entry.handle)
        self.used -= entry.charge
        del self.entries[key]

    def clear(self):
        while self.entries:
            self._remove(next(iter(self.entries)))
        self._publish()

    def restore(self, slot, ids):
        if not self.budget:
            return 0, None
        # Byte comparison, not a hash-only match. The cache belongs to exactly
        # one model, tokenizer, graph and set of decoding parameters.
        query = array('I', ids).tobytes()
        key = query if query in self.entries else None
        if key is None:
            # Different final prefill sizes may select different numeric paths.
            # Reuse only complete chunks for continuations, never a decoded tail.
            key = max((k for k, v in self.entries.items()
                       if v.length < len(ids) and v.length % self.backend.chunk == 0
                       and query.startswith(k)), key=len, default=None)
        if key is not None:
            entry = self.entries[key]
            n = entry.length
            if self.backend.restore(slot, entry.handle, n) == [n, n]:
                slot.length = n
                self.entries.move_to_end(key)
                self.hits += 1
                self.reused += n
                self._publish()
                return n, entry.anchor if n == len(ids) else None
            # A missing or inconsistent image must never leave one rank restored.
            self.backend.reset(slot)
            self._remove(key)
        self.misses += 1
        self._publish()
        return 0, None

    def save(self, slot, ids, offset, anchor):
        if not self.budget:
            return False
        if slot.length != offset or not 0 < offset <= len(ids):
            raise ValueError('snapshot must describe a committed prefix')
        key = array('I', ids[:offset]).tobytes()
        if key in self.entries:
            self.entries.move_to_end(key)
            return True
        sizes = self.backend.sizes(slot, offset)
        # Charge both workers' payloads (rounded up to pages), the full key,
        # and a conservative allowance for the entry and worker map nodes.
        charge = 4096 + len(key) + sum((size + 4095) // 4096 * 4096 for size in sizes)
        if len(sizes) != 2 or min(sizes) <= 0 or charge > self.budget:
            self.skipped += 1
            self._publish()
            return False
        while self.used + charge > self.budget:
            self._remove(next(iter(self.entries)))
            self.evictions += 1
        self.serial += 1
        if self.backend.save(slot, self.serial, offset) != sizes:
            self.backend.drop(self.serial)
            self.skipped += 1
            self._publish()
            return False
        self.entries[key] = Entry(self.serial, offset, anchor, charge)
        self.used += charge
        self._publish()
        return True
