"""Per-epoch (valid, test) emerging-MRR trajectories from training logs.

The training loop evaluates both validation and test after every epoch, so the log
contains the full curve.  For each run we report:

  * the epoch that validation selects and the test score there (that is the number
    the training loop itself reports);
  * the best test score ever observed (oracle epoch selection), which bounds how
    much of a shortfall could possibly be attributed to a bad selection rule;
  * Spearman rho between the valid and test curves.

Usage:
  python trajectory.py --dir 2026-11-07_01-20-48_ICEWS14_s30_L30_d768_l3_c50
  python trajectory.py --manifest ../ice14_rerun_manifest.json
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'

EPOCH = re.compile(r'Epoch: (\d+), (Valid|Test) Loss')
EME = re.compile(r'Emerging_MRR: ([0-9.]+)')
SEEDMARK = re.compile(r'Running with seed (\d+)')


def parse(path):
    """{seed_label: {epoch: {'valid': x, 'test': y}}}"""
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    out, cur, kind = {}, 'default', None
    for line in text.splitlines():
        if ' - INFO - ' not in line:
            continue
        m = SEEDMARK.search(line)
        if m:
            cur, kind = m.group(1), None
            out.setdefault(cur, {})
            continue
        e = EPOCH.search(line)
        if e:
            kind = e.group(2).lower()
            out.setdefault(cur, {}).setdefault(int(e.group(1)), {})
            continue
        v = EME.search(line)
        if v and kind:
            ep = max(out[cur]) if out[cur] else 0
            out[cur].setdefault(ep, {})[kind] = float(v.group(1))
            kind = None
    return out


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float('nan')


def summarise(label, curve):
    pairs = [(ep, d['valid'], d['test']) for ep, d in sorted(curve.items())
             if 'valid' in d and 'test' in d]
    if not pairs:
        return None
    bv = max(range(len(pairs)), key=lambda i: pairs[i][1])
    bt = max(range(len(pairs)), key=lambda i: pairs[i][2])
    return {
        'run': label,
        'n_epochs': len(pairs),
        'best_valid_epoch': pairs[bv][0],
        'valid_at_best_valid': pairs[bv][1],
        'test_at_best_valid': pairs[bv][2],
        'oracle_epoch': pairs[bt][0],
        'oracle_test': pairs[bt][2],
        'cost_of_selection': round(pairs[bt][2] - pairs[bv][2], 4),
        'spearman': round(spearman([p[1] for p in pairs], [p[2] for p in pairs]), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', action='append', default=[])
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    dirs = list(args.dir)
    labels = {d: d.split('_', 2)[-1] for d in dirs}
    if args.manifest:
        for r in json.loads(Path(args.manifest).read_text(encoding='utf-8-sig')):
            for d in str(r.get('dir') or '').split(';'):
                if d and d not in dirs:
                    dirs.append(d)
                    labels[d] = f"{r['tag']}(seed {r['seed']})"

    rows = []
    for d in dirs:
        p = RESULTS / d / 'log.txt'
        if not p.exists():
            print(f'!! no log for {d}')
            continue
        curves = parse(p)
        for seed, curve in curves.items():
            label = labels.get(d, d) if len(curves) == 1 else f'{labels.get(d, d)}/seed{seed}'
            s = summarise(label, curve)
            if s:
                rows.append(s)

    hdr = (f"{'run':<34} {'n':>3} {'bv ep':>5} {'test@bv':>8} {'oracle ep':>9} "
           f"{'oracle':>7} {'cost':>7} {'rho':>6}")
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        print(f"{r['run']:<34} {r['n_epochs']:3d} {r['best_valid_epoch']:5d} "
              f"{r['test_at_best_valid']:8.4f} {r['oracle_epoch']:9d} {r['oracle_test']:7.4f} "
              f"{r['cost_of_selection']:+7.4f} {r['spearman']:6.3f}")

    if rows:
        tv = [r['test_at_best_valid'] for r in rows]
        orc = [r['oracle_test'] for r in rows]
        print(f"\nvalidation-selected test : min {min(tv):.4f}  max {max(tv):.4f}  "
              f"spread {max(tv) - min(tv):.4f}")
        print(f"oracle test              : min {min(orc):.4f}  max {max(orc):.4f}  "
              f"spread {max(orc) - min(orc):.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print('saved to', args.out)


if __name__ == '__main__':
    main()
