"""Heuristic classification of the ranking protocol used by each audited repository.

Reads eval_functions.txt (produced by audit_eval.py) and, for each repository, reports:
  - whether a filtering helper exists (name contains 'filter')
  - whether the ranking path references it (all_ans / filter_score / filters)
  - whether tie handling is explicit (optimistic/pessimistic)
This is a first pass; borderline cases are listed for manual review.
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(HERE, 'eval_functions.txt'), encoding='utf-8').read()

sections = re.split(r'\n={78}\n', text)
repos = []
for i in range(1, len(sections) - 1, 2):
    header = sections[i].strip()
    body = sections[i + 1]
    m = re.match(r'(.+?)\s+\((\d+) candidate functions\)', header)
    if m:
        repos.append((m.group(1), int(m.group(2)), body))

print(f"{'repository':42s} {'fn':>3} {'filter?':>8} {'used?':>6} {'tie?':>5}  note")
print('-' * 96)

rows = []
for name, n, body in repos:
    has_filter_fn = bool(re.search(r'def \w*filter\w*\(', body))
    uses_filter = bool(re.search(r'all_ans|filter_score|filters\b|filter_mask', body))
    explicit_tie = bool(re.search(r'optimistic|pessimistic', body, re.I))
    note = ''
    if has_filter_fn and not uses_filter:
        note = 'filter helper present but no call site seen'
    if not has_filter_fn and not uses_filter:
        note = 'no filtering evidence'
    rows.append((name, n, has_filter_fn, uses_filter, explicit_tie, note))
    print(f'{name:42s} {n:3d} {str(has_filter_fn):>8} {str(uses_filter):>6} '
          f'{str(explicit_tie):>5}  {note}')

print()
print('summary:')
print(f'  repositories with a filtering helper      : {sum(1 for r in rows if r[2])}/{len(rows)}')
print(f'  repositories whose ranking uses filtering : {sum(1 for r in rows if r[3])}/{len(rows)}')
print(f'  repositories with explicit tie handling   : {sum(1 for r in rows if r[4])}/{len(rows)}')
