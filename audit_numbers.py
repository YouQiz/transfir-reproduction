"""Audit: every decimal in the paper must either appear in experiments.json or be
explicitly whitelisted as a constant / derived value.

Catches typos like 0.1699 -> 0.1669 that survive proofreading.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT = os.path.join(HERE, 'paper', 'draft.md')
DATA = os.path.join(HERE, 'experiments.json')

# values that legitimately do not live in experiments.json
WHITELIST = {
    '0.1687',  # paper Table 1
    '0.1935',  # paper H@3
    '0.3246',  # paper H@10
    # differences against the paper, derived in text from values above and the means
    '0.0003', '0.0061', '0.0064', '0.0050', '0.0060', '0.0107', '0.0013', '0.0115', '0.0014', '0.0028', '0.0036', '0.0055',
    '0.005', '0.006', '0.0049', '0.049',
    '0.004',   # "within 0.004"
    '0.0005',  # stated tolerance
    '0.003',   # sigma approximation for split experiments
    '0.0016',  # 30 vs 50 difference
    '0.002', '0.02',  # rounded claims
    '0.6', '0.61', '0.03',
    '0.1811', '0.1863', '0.1833',  # best validation MRR (from training logs, not eval json)
    '0.1706', '0.1710', '0.1188', '0.1189', '0.0977', '0.0978',  # verification control run
    '0.2202', '0.1498', '0.1575', '0.1312',  # confound breakdown (ad-hoc analysis)
    '0.019', '0.009',  # decay slice deltas
    '0.52', '0.05',  # tie artifact illustration
    '0.326',  # learned gamma
    '0.5',    # gamma init
    '0.001',
    # AdaTKG (arXiv 2605.07121), Table 2/6: a third party's numbers, not ours
    '0.1763', '0.2177', '0.2096', '0.3413', '0.2530', '0.3708',
    # our own earlier three-seed estimate, quoted to explain why seven runs are used
    '0.1626',
    # derived in the text: |training-time - standalone| for a released checkpoint
    '0.0006',
    # derived: AdaTKG minus our mean, and AdaTKG minus the paper
    '0.0169', '0.017', '0.0076',
    # derived: the bounded size of the decay term in F5
    '0.36', '0.37',
    # derived: alpha * beta, the per-step penalty of the EMA self-bias arm (0.5 * 0.05)
    '0.025',
    # read off the training log: centred bias std at epoch 0 and at epoch 49 of the A arm
    '1.13', '3.10',
    # software versions, not measurements
    '2.11', '3.11',
    # F2 diagnostics: |training-time - standalone| score deltas and the relation_embedding
    # sums quoted when localising the discrepancy
    '7.02', '7.05', '44.39',
}


def collect_numbers(obj, acc):
    if isinstance(obj, dict):
        for v in obj.values():
            collect_numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_numbers(v, acc)
    elif isinstance(obj, (int, float)):
        # gaps and deltas are signed in the data source but may be printed with the sign
        # carried by the surrounding text ("鈭?.0037" vs a value of -0.0037), so both the
        # signed and the absolute form count as traceable.
        for val in (obj, abs(obj)):
            acc.add(f'{val:.4f}')
            acc.add(f'{val:.3f}')
            acc.add(f'{val:.2f}')


data = json.load(open(DATA))
known = set()
collect_numbers(data, known)

text = open(DRAFT, encoding='utf-8').read()
# ignore fenced code blocks
text_wo_code = re.sub(r'```.*?```', '', text, flags=re.S)

found = {}
# NB: the original pattern only matched decimals with a leading "0.", so every number
# at or above one (epoch counts, perplexities, drift ratios, ...) was never audited.
# Widened to any decimal with 2-4 fractional digits; integers are still ignored.
for m in re.finditer(r'(?<![\d.])\d+\.\d{2,4}(?![\d])', text_wo_code):
    num = m.group(0)
    ctx = text_wo_code[max(0, m.start() - 55): m.end() + 25].replace('\n', ' ')
    found.setdefault(num, []).append(ctx.strip())

unknown = {n: v for n, v in found.items() if n not in known and n not in WHITELIST}
print(f'numbers in paper: {len(found)}')
print(f'traceable to experiments.json: {len([n for n in found if n in known])}')
print(f'whitelisted constants: {len([n for n in found if n not in known and n in WHITELIST])}')
print(f'UNMATCHED: {len(unknown)}')
for n, ctxs in sorted(unknown.items()):
    print(f'  {n}  x{len(ctxs)}  e.g. ...{ctxs[0]}...')

