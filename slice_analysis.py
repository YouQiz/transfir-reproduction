"""Slice analysis for error diagnosis (S4).

Reads the per-query ranks dumped by eval_filtered.py --dump_ranks and breaks
MRR / H@10 down by:
  - tail-entity frequency in training
  - relation frequency in training
  - recency (gap between query time and head entity's last train appearance)
  - emerging status (entity unseen in train+valid)

No GPU needed.
"""
import argparse, json
import numpy as np

import sys
_real = sys.stdout
import utils
import main as M
sys.stdout = _real


def buckets_freq(c):
    if c == 0:
        return '0 (unseen)'
    if c == 1:
        return '1'
    if c <= 5:
        return '2-5'
    if c <= 20:
        return '6-20'
    return '20+'


def buckets_rel(c):
    if c <= 10:
        return '1-10'
    if c <= 50:
        return '11-50'
    if c <= 200:
        return '51-200'
    return '200+'


def buckets_gap(g):
    if g < 0:
        return 'never'
    if g <= 10:
        return '0-10'
    if g <= 30:
        return '11-30'
    if g <= 90:
        return '31-90'
    return '90+'


def summarize(name, keys, ranks):
    rows = []
    for b in sorted(set(keys)):
        m = np.array([k == b for k in keys])
        if m.sum() == 0:
            continue
        r = ranks[m].astype(np.float64)
        rows.append({'bucket': b, 'n': int(m.sum()),
                     'MRR': float(np.mean(1.0 / r)),
                     'H@1': float(np.mean(r <= 1)),
                     'H@10': float(np.mean(r <= 10))})
    print(f'\n=== by {name} ===')
    print(f"{'bucket':>12} | {'n':>7} | {'MRR':>7} | {'H@1':>7} | {'H@10':>7}")
    for r in rows:
        print(f"{r['bucket']:>12} | {r['n']:7d} | {r['MRR']:7.4f} | {r['H@1']:7.4f} | {r['H@10']:7.4f}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='ICEWS14')
    p.add_argument('--split_ratio', type=int, default=30)
    p.add_argument('--npz', required=True)
    p.add_argument('--out', default='slice_report.json')
    args = p.parse_args()

    data = utils.load_data(args.dataset)
    ratio = {10: [0.8, 0.1, 0.1], 30: [0.5, 0.2, 0.3],
             50: [0.3, 0.2, 0.5], 70: [0.2, 0.1, 0.7]}[args.split_ratio]
    data = M.re_spilt(data, ratio)
    tr = data.train
    num_rel = len(np.unique(tr[:, 1]))

    ent_cnt, rel_cnt, last_seen = {}, {}, {}
    for s, r, o, t in tr:
        for e in (int(s), int(o)):
            ent_cnt[e] = ent_cnt.get(e, 0) + 1
        rel_cnt[int(r)] = rel_cnt.get(int(r), 0) + 1
        last_seen[int(s)] = max(last_seen.get(int(s), -1), int(t))

    z = np.load(args.npz)
    tri = z['triples']
    rank = z['rank_all']
    eme = set(z['emerging_idx'].tolist())

    keys = {'tail_freq': [], 'rel_freq': [], 'recency': [], 'emerging': []}
    for i, (s, r, o, t) in enumerate(tri):
        s, r, o, t = int(s), int(r), int(o), int(t)
        keys['tail_freq'].append(buckets_freq(ent_cnt.get(o, 0)))
        keys['rel_freq'].append(buckets_rel(rel_cnt.get(r % num_rel, 0)))
        keys['recency'].append(buckets_gap(t - last_seen.get(s, -10**9)) if s in last_seen else 'never')
        keys['emerging'].append('emerging' if i in eme else 'known')

    report = {'n': int(len(tri)),
              'overall': {'MRR': float(np.mean(1.0 / rank)),
                          'H@1': float(np.mean(rank <= 1)),
                          'H@10': float(np.mean(rank <= 10))}}
    print(f"overall: n={len(tri)}  MRR={report['overall']['MRR']:.4f}  H@10={report['overall']['H@10']:.4f}")

    for name, k in keys.items():
        report[name] = summarize(name, k, rank)

    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print('\nsaved to', args.out)


if __name__ == '__main__':
    main()
