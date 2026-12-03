import hashlib
import random
import sys
from array import array


class BloomFilter:
    def __init__(self, bits, hashes, seed=2026):
        if bits <= 0 or hashes <= 0:
            raise ValueError('positive bits and hashes required')
        self.bits, self.hashes, self.seed = bits, hashes, seed
        self.data = bytearray((bits + 7) // 8)

    def positions(self, key):
        # Two domain-separated 64-bit halves; double hashing, odd stride for power-of-two m.
        digest = hashlib.blake2b(str(key).encode('ascii'), digest_size=16,
                                 key=self.seed.to_bytes(8, 'little')).digest()
        h1 = int.from_bytes(digest[:8], 'little')
        h2 = int.from_bytes(digest[8:], 'little') | 1
        return ((h1 + i * h2) % self.bits for i in range(self.hashes))

    def contains(self, key):
        return all(self.data[p >> 3] & (1 << (p & 7)) for p in self.positions(key))

    def add(self, key):
        for p in self.positions(key):
            self.data[p >> 3] |= 1 << (p & 7)

    def memory_bytes(self):
        return sys.getsizeof(self) + sys.getsizeof(self.__dict__) + sum(sys.getsizeof(v) for v in self.__dict__.values())

    def payload_bytes(self):
        return len(self.data)


class CountMinSketch:
    def __init__(self, width, depth, seed=2026):
        if width <= 0 or depth <= 0:
            raise ValueError('positive width and depth required')
        self.width, self.depth = width, depth
        self.data = array('Q', [0]) * (width * depth)
        rng = random.Random(seed)
        self.params = [(rng.randrange(1, 2147483647), rng.randrange(2147483647)) for _ in range(depth)]

    def positions(self, key):
        # Independent universal-hash rows, prime modulus; Q counters avoid small-count overflow.
        return (r * self.width + ((a * key + b) % 2147483647) % self.width
                for r, (a, b) in enumerate(self.params))

    def add(self, key):
        for p in self.positions(key):
            self.data[p] += 1

    def estimate(self, key):
        return min(self.data[p] for p in self.positions(key))

    def payload_bytes(self):
        return len(self.data) * self.data.itemsize

    def memory_bytes(self):
        return (sys.getsizeof(self) + sys.getsizeof(self.__dict__) +
                sum(sys.getsizeof(v) for v in self.__dict__.values()) +
                sum(sys.getsizeof(t) + sum(sys.getsizeof(x) for x in t) for t in self.params))
