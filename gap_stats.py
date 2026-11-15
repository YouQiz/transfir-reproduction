"""How stale is the evidence a test query actually needs?

PATCH 7 (a recency decay on the chain attention) helped both metrics on ICEWS05-15
but only traded one metric for another on ICEWS14.  The obvious mechanism story is
that the two datasets live at different time scales: ICEWS14 spans 365 days,
ICEWS05-15 spans 11 years.  This script measures it directly -- for every test
query, the gap in days between the query and the head entity's last appearance in
train/valid -- and reports the same buckets slice_analysis.py uses.

    python gap_stats.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
BUCKETS = (('0-10', 0, 10), ('11-30', 11, 30), ('31-90', 31, 90), ('90+', 91, 10 ** 9))


def read(path):
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split('\t')
        if len(parts) < 4:
            continue
        s, r, o, t = (int(x) for x in parts[:4])
        out.append((s, r, o, t))
    return out


def analyse(dataset):
    train = read(DATA / dataset / 'train.txt')
    valid = read(DATA / dataset / 'valid.txt')
    test = read(DATA / dataset / 'test.txt')

    spans = [t for _, _, _, t in train + valid + test]
    last = {}
    for s, _, o, t in train + valid:
        last[s] = max(last.get(s, -1), t)
        last[o] = max(last.get(o, -1), t)

    gaps, counts, never = [], {b[0]: 0 for b in BUCKETS}, 0
    for s, _, _, t in test:
        if s not in last:
            never += 1
            continue
        g = t - last[s]
        gaps.append(g)
        for name, lo, hi in BUCKETS:
            if lo <= g <= hi:
                counts[name] += 1
                break

    gaps.sort()
    n = len(gaps)
    med = gaps[n // 2] if n else None
    q90 = gaps[int(n * 0.9)] if n else None
    return {
        'dataset': dataset,
        'n_triples': len(train) + len(valid) + len(test),
        'time_min': min(spans),
        'time_max': max(spans),
        'time_span_days': max(spans) - min(spans) + 1,
        'test_queries': len(test),
        'head_never_seen': never,
        'gap_median_days': med,
        'gap_p90_days': q90,
        'gap_mean_days': round(sum(gaps) / n, 1) if n else None,
        'bucket_share': {k: round(v / len(test), 4) for k, v in counts.items()},
    }


rows = [analyse(d) for d in ('ICEWS14', 'ICEWS05-15')]

print(f"{'dataset':12s} {'span(days)':>11s} {'test':>7s} {'gap median':>11s} "
      f"{'gap p90':>8s} | " + ' '.join(f'{b[0]:>6s}' for b in BUCKETS))
for r in rows:
    print(f"{r['dataset']:12s} {r['time_span_days']:11d} {r['test_queries']:7d} "
          f"{r['gap_median_days']:11d} {r['gap_p90_days']:8d} | " +
          ' '.join(f"{r['bucket_share'][b[0]]:6.2%}" for b in BUCKETS))

(HERE.parent / 'gap_stats.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
print('\nwrote gap_stats.json')
