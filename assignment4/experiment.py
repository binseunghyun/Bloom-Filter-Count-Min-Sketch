import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from algorithms import BloomFilter, CountMinSketch


def stream(path):
    with path.open(encoding='ascii') as f:
        for line in f:
            user, movie, rating, timestamp = line.rstrip().split('::')
            yield int(movie)


def deep_size(obj):
    seen = set()
    def visit(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        return sys.getsizeof(x) + (sum(visit(k) + visit(v) for k, v in x.items()) if isinstance(x, dict)
                                  else sum(visit(v) for v in x) if isinstance(x, (list, tuple, set)) else 0)
    return visit(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('C:/ml-1m'))
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--out', type=Path, default=Path('results'))
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error('repeats must be positive')
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.data / 'ratings.dat'
    truth = Counter(stream(path))
    n, distinct = sum(truth.values()), len(truth)
    assert n >= 100000
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    meta = dict(records=n, distinct_movies=distinct, sha256=digest.hexdigest(),
                python=sys.version, platform=platform.platform(), processor=platform.processor(),
                repeats=args.repeats, data_path=str(path), order='original file order, NOT chronological',
                timing='warm-cache stream parsing + insert/update; accuracy/truth excluded',
                seeds=[2026 + i for i in range(args.repeats)])
    (args.out / 'environment.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    rows = []
    configs = [('Bloom', m, k) for m, k in [(8192,2),(16384,2),(32768,2),(65536,2),(32768,4),(32768,8),(32768,12)]]
    configs += [('CMS', w, d) for w, d in [(256,3),(512,3),(1024,3),(2048,3),(1024,1),(1024,5)]]
    configs += [('Set',0,0),('Counter',0,0)]
    runs = []
    # Rotate order across repetitions to reduce fixed execution-order bias.
    for repeat in range(args.repeats):
        order = configs[repeat:] + configs[:repeat]
        for kind, a, b in order:
            seed = 2026 + repeat
            obj = BloomFilter(a,b,seed) if kind == 'Bloom' else CountMinSketch(a,b,seed) if kind == 'CMS' else set() if kind == 'Set' else Counter()
            start = time.perf_counter()
            if kind == 'Counter':
                for key in stream(path):
                    obj[key] += 1
            else:
                for key in stream(path):
                    obj.add(key)
            elapsed = time.perf_counter() - start
            row = dict(algorithm=kind, a=a, b=b, repeat=repeat, seed=seed, seconds=elapsed,
                       events_per_second=n/elapsed,
                       memory_bytes=obj.memory_bytes() if kind in ('Bloom','CMS') else deep_size(obj),
                       payload_bytes=obj.payload_bytes() if kind in ('Bloom','CMS') else 0)
            if kind == 'Bloom':
                # Explicitly synthetic integer movie IDs outside the observed domain.
                # Reproducible probe set, no claim these correspond to actual catalog movies.
                probes = range(max(truth)+1, max(truth)+50001)
                false_positives = sum(obj.contains(k) for k in probes)
                false_negatives = sum(not obj.contains(k) for k in truth)
                assert false_negatives == 0
                row.update(fpr=false_positives/50000, false_positives=false_positives,
                           negative_queries=50000, false_negatives=false_negatives,
                           theoretical_fpr=(1-math.exp(-b*distinct/a))**b,
                           occupancy=sum(x.bit_count() for x in obj.data)/a)
            elif kind == 'CMS':
                errors = [obj.estimate(k)-v for k,v in truth.items()]
                assert min(errors) >= 0
                row.update(mae=statistics.mean(errors),
                           mean_relative_error=statistics.mean(e/v for e,v in zip(errors,truth.values())),
                           exact_fraction=sum(e==0 for e in errors)/distinct,
                           max_overestimate=max(errors),
                           epsilon_n=math.e*n/a, delta=math.exp(-b))
            runs.append(row)
            print(f'{kind} {a} {b} run={repeat+1}: {elapsed:.3f}s', flush=True)
    fields = sorted(set().union(*(r.keys() for r in runs)))
    with (args.out/'raw_runs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(runs)
    for kind,a,b in configs:
        selected=[r for r in runs if (r['algorithm'],r['a'],r['b'])==(kind,a,b)]
        result=dict(algorithm=kind,a=a,b=b)
        for name in selected[0]:
            if name not in ('algorithm','a','b','repeat','seed'):
                values=[r[name] for r in selected]
                result[name]=statistics.mean(values)
                if name in ('seconds','fpr','mae','mean_relative_error'):
                    result[name+'_sd']=statistics.stdev(values) if len(values)>1 else 0
        rows.append(result)
    (args.out/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    with (args.out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=sorted(set().union(*(r.keys() for r in rows)))
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(rows)
    with (args.out/'exact_movie_counts.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f); wr.writerow(['movie_id','rating_count']); wr.writerows(sorted(truth.items()))
    print(json.dumps(meta,indent=2))


if __name__ == '__main__':
    main()
