from collections import Counter
from algorithms import BloomFilter, CountMinSketch

def main():
    stream = [7]*100 + [13]*30 + list(range(100,300)) + [7,13,999]
    exact = Counter(stream)
    for seed in (0,2026,2027):
        bf = BloomFilter(64,4,seed)
        assert not bf.contains(7)
        cms = CountMinSketch(2,3,seed)
        for key in stream:
            bf.add(key); cms.add(key)
        assert all(bf.contains(key) for key in exact)
        assert all(cms.estimate(key) >= value for key,value in exact.items())
        assert any(cms.estimate(key) > value for key,value in exact.items())
        assert sum(cms.data) == len(stream)*3
        before = bytes(bf.data)
        bf.add(7)
        assert before == bytes(bf.data)
    one = CountMinSketch(1,1)
    for key in stream:
        one.add(key)
    assert one.estimate(12345) == len(stream)
    assert BloomFilter(9,2).payload_bytes() == 2
    print('PASS: no false negatives, CMS upper bound, forced collisions, row totals, idempotence, byte packing')

if __name__ == '__main__':
    main()
