"""Extract (valid, test) emerging-MRR pairs from the training logs.

The training loop evaluates test only when validation improves, so the log contains a
selected subset of epochs. That is enough to ask two questions:
  1. How well does validation rank epochs by test performance?
  2. How much does the selection rule cost relative to an oracle that picks the best test epoch?
"""
import os, re, json

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = {
    '42': 'log_train_full_icews14.txt',
    '1': 'log_train_seeds12.txt',
    '2': 'log_train_seeds12.txt',
}

EPOCH = re.compile(r'Epoch: (\d+), (Valid|Test) Loss')
EME = re.compile(r'Emerging_MRR: ([0-9.]+)')
SEEDMARK = re.compile(r'Running with seed (\d+)')


def read_text(path):
    """Logs were written by PowerShell redirection, so some are UTF-16LE and others UTF-8."""
    raw = open(path, 'rb').read()
    if raw[:2] == b'\xff\xfe':
        return raw.decode('utf-16-le', errors='ignore')
    if raw[:2] == b'\xfe\xff':
        return raw.decode('utf-16-be', errors='ignore')
    if raw[:3] == b'\xef\xbb\xbf':
        return raw[3:].decode('utf-8', errors='ignore')
    return raw.decode('utf-8', errors='ignore')


def parse(path):
    """Return {seed: [(epoch, valid_emr, test_emr), ...]}."""
    text = read_text(path)
    blocks, cur = {}, None
    for l in text.split('\n'):
        if ' - INFO - ' not in l:
            continue
        sm = SEEDMARK.search(l)
        if sm:
            cur = sm.group(1)
            blocks.setdefault(cur, [])
            continue
        if cur is None:
            cur = 'default'
            blocks.setdefault(cur, [])
        m = EPOCH.search(l)
        if m:
            blocks[cur].append({'epoch': int(m.group(1)), 'kind': m.group(2), 'eme': None})
        else:
            e = EME.search(l)
            if e and blocks[cur] and blocks[cur][-1]['eme'] is None:
                blocks[cur][-1]['eme'] = float(e.group(1))

    out = {}
    for seed, seq in blocks.items():
        pairs, pending = [], None
        for item in seq:
            if item['kind'] == 'Valid' and item['eme'] is not None:
                pending = (item['epoch'], item['eme'])
            elif item['kind'] == 'Test' and item['eme'] is not None and pending:
                pairs.append((pending[0], pending[1], item['eme']))
                pending = None
        out[seed] = pairs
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


out = {}
for seed, log in LOGS.items():
    path = os.path.join(ROOT, log)
    blocks = parse(path)
    pairs = blocks.get(seed, [])
    if not pairs:
        continue
    vals = [p[1] for p in pairs]
    tests = [p[2] for p in pairs]
    best_valid_idx = max(range(len(pairs)), key=lambda i: vals[i])
    best_test_idx = max(range(len(pairs)), key=lambda i: tests[i])
    out[seed] = {
        'n_epochs_evaluated': len(pairs),
        'best_valid_epoch': pairs[best_valid_idx][0],
        'valid_at_best_valid': vals[best_valid_idx],
        'test_at_best_valid': tests[best_valid_idx],
        'best_epoch_by_test': pairs[best_test_idx][0],
        'best_test_observed': tests[best_test_idx],
        'cost_of_selection': round(tests[best_test_idx] - tests[best_valid_idx], 4),
        'spearman_valid_test': round(spearman(vals, tests), 3),
        'pairs': pairs,
    }

print(f"{'seed':>5} | {'n':>3} | {'best-valid ep':>13} | {'test@bv':>8} | {'oracle ep':>9} | {'oracle':>7} | {'cost':>7} | {'rho':>6}")
for s, d in out.items():
    print(f"{s:>5} | {d['n_epochs_evaluated']:3d} | {d['best_valid_epoch']:13d} | "
          f"{d['test_at_best_valid']:8.4f} | {d['best_epoch_by_test']:9d} | "
          f"{d['best_test_observed']:7.4f} | {d['cost_of_selection']:+7.4f} | {d['spearman_valid_test']:6.3f}")

with open(os.path.join(ROOT, 'selection_gap.json'), 'w') as f:
    json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in out.items()}, f, indent=2)
print('\nwrote selection_gap.json')
