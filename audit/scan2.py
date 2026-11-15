"""Second-pass audit: scan the full source of each downloaded repository for filtered-ranking idioms.

The function-level detector misses evaluation code that uses different variable names, so here we
look for the vocabulary that any filtered implementation must contain:
    all_ans, filtered, filter_score, filters, a large negative sentinel (-1e9 / -10000000 / -inf)
and, separately, for tie handling (optimistic / pessimistic) and for raw argsort ranking.
"""
import os, re, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '_audit')

PATTERNS = {
    'all_ans':     re.compile(r'\ball_ans\b'),
    'filtered':    re.compile(r'filtered|filter_mask|filter_score|filters\b'),
    'neg_sentinel': re.compile(r'-1e9|-1e10|-10000000|-9999999|float\(["\']-inf'),
    'tie_aware':   re.compile(r'optimistic|pessimistic', re.I),
    'argsort':     re.compile(r'argsort|torch\.sort'),
}

rows = []
for d in sorted(os.listdir(ROOT)):
    path = os.path.join(ROOT, d)
    if not os.path.isdir(path):
        continue
    counts = collections.Counter()
    samples = {}
    for dp, _, files in os.walk(path):
        if any(s in dp.lower() for s in ('data', '.git', '__pycache__')):
            continue
        for f in files:
            if not f.endswith('.py'):
                continue
            try:
                txt = open(os.path.join(dp, f), encoding='utf-8', errors='ignore').read()
            except Exception:
                continue
            for k, pat in PATTERNS.items():
                ms = pat.findall(txt)
                if ms:
                    counts[k] += len(ms)
                    if k not in samples:
                        ln = txt.split('\n')
                        for i, l in enumerate(ln):
                            if pat.search(l):
                                samples[k] = f'{os.path.relpath(os.path.join(dp, f), path)}:{i+1}  {l.strip()[:80]}'
                                break
    ev = 'filtered' if (counts['all_ans'] or counts['filtered'] or counts['neg_sentinel']) else '-'
    tie = 'yes' if counts['tie_aware'] else '-'
    rows.append((d, ev, tie, counts['all_ans'], counts['filtered'], counts['neg_sentinel'],
                 counts['argsort'], samples.get('filtered') or samples.get('all_ans') or ''))

print(f"{'repository':38s} {'filter-eval':>11} {'tie':>4} {'all_ans':>7} {'filt':>5} {'sentinel':>8} {'sort':>5}")
print('-' * 92)
for r in rows:
    print(f'{r[0]:38s} {r[1]:>11} {r[2]:>4} {r[3]:7d} {r[4]:5d} {r[5]:8d} {r[6]:5d}')

print()
ev = sum(1 for r in rows if r[1] == 'filtered')
print(f'repositories with filtered-evaluation evidence: {ev}/{len(rows)}')
print(f'repositories with explicit tie handling      : {sum(1 for r in rows if r[2] == "yes")}/{len(rows)}')
print('\nsample evidence lines:')
for r in rows:
    if r[7]:
        print(f'  {r[0]:36s} {r[7]}')

# ---- machine-readable dump so the paper's numbers stay traceable ----
import json
out = {
    'n_repositories': len(rows),
    'n_filtered_evidence': ev,
    'n_tie_aware': sum(1 for r in rows if r[2] == 'yes'),
    'n_no_filter_evidence': sum(1 for r in rows if r[1] != 'filtered'),
    'repositories': [
        {'name': r[0], 'filtered_evidence': r[1] == 'filtered', 'tie_aware': r[2] == 'yes',
         'counts': {'all_ans': r[3], 'filtered': r[4], 'neg_sentinel': r[5], 'sort': r[6]}}
        for r in rows
    ],
}
with open(os.path.join(HERE, 'audit_results.json'), 'w') as f:
    json.dump(out, f, indent=2)
print('\nwrote audit_results.json')
