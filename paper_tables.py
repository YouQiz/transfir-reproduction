"""Generate every table the paper needs, from the eval JSONs, in one pass.

Run after the ICEWS05-15 released-configuration reruns finish:

    python paper_tables.py            # writes ../paper_tables.md and .json

Nothing here is hand-typed: if a number in the paper does not come out of this
script, it is a bug.
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'release' / 'results'
OUT_MD = HERE.parent / 'paper_tables.md'
OUT_JSON = HERE.parent / 'paper_tables.json'

PAPER = {'ICEWS14': 0.1687, 'ICEWS05-15': 0.2204}

# ---- inputs: which json belongs to which (dataset, architecture, seed) ------
IC14_RELEASED = [
    ('orig', 42, 'eval_ic14_v2_seed42.json'),
    ('rep1', 42, 'eval_seed42_rep1.json'),
    ('rep2', 42, 'eval_seed42_rep2.json'),
    ('orig', 1, 'eval_ic14_v2_seed1.json'),
    ('orig', 2, 'eval_ic14_v2_seed2.json'),
    ('new', 3, 'eval_seed3.json'),
    ('new', 4, 'eval_seed4.json'),
]
IC14_DECAY = [
    ('legacy', 42, 'eval_decay.json'),
    ('new', 42, 'eval_decay_seed42.json'),
    ('new', 1, 'eval_decay_seed1.json'),
    ('new', 2, 'eval_decay_seed2.json'),
]


def files_for_ic05(suffix):
    return [(f'seed{s}', s, f'eval_0515_seed{s}{suffix}.json') for s in (42, 1, 2)]


def load(name):
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def mrr(d, proto):
    """emerging-subset MRR, or None when the protocol is absent from this json."""
    try:
        return d['protocols'][proto]['emerging']['MRR']
    except KeyError:
        return None


def rowset(spec):
    rows = []
    for tag, seed, fn in spec:
        d = load(fn)
        if not d:
            continue
        rows.append({'tag': tag, 'seed': seed, 'file': fn,
                     'plain': mrr(d, 'none'),
                     'same': mrr(d, 'same') if mrr(d, 'same') is not None else mrr(d, 'ts'),
                     'full': mrr(d, 'all')})
    return rows


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = st.mean(vals)
    return m, (st.stdev(vals) if len(vals) > 1 else 0.0)


def fmt(m, sd, nd=4):
    if m is None:
        return '—'
    return f'{m:.{nd}f} ± {sd:.{nd}f}'


def protocol_table(rows, paper, label):
    lines = [f'### {label}', '',
             '| protocol | n | mean ± sd | paper | gap | gap / sd |',
             '|---|---|---|---|---|---|']
    out = {}
    for key, name in (('plain', 'released (raw)'), ('same', 'same-timestamp'),
                      ('full', 'full-graph')):
        vals = [r[key] for r in rows if r[key] is not None]
        m, sd = ms(vals)
        gap = m - paper if m is not None else None
        lines.append(f'| {name} | {len(vals)} | {fmt(m, sd)} | {paper:.4f} | '
                     f'{gap:+.4f} | {(gap / sd):+.2f}σ |' if m is not None else
                     f'| {name} | 0 | — | {paper:.4f} | — | — |')
        out[key] = {'n': len(vals), 'mean': m, 'sd': sd, 'gap': gap,
                    'gap_in_sd': (gap / sd) if (gap is not None and sd) else None,
                    'per_run': vals}
    return lines, out


def per_run_table(rows, label):
    lines = [f'### {label}', '',
             '| run | seed | released (raw) | same-timestamp | full-graph |',
             '|---|---|---|---|---|']
    for r in rows:
        def f(v):
            return '—' if v is None else f'{v:.4f}'
        lines.append(f"| {r['tag']} | {r['seed']} | {f(r['plain'])} | "
                     f"{f(r['same'])} | {f(r['full'])} |")
    return lines


def main():
    payload = {}
    md = []

    ic14 = rowset(IC14_RELEASED)
    ic05 = rowset(files_for_ic05('_released'))
    ic05_gamma = rowset(files_for_ic05(''))
    ic14_gamma = rowset([r for r in IC14_DECAY if r[0] != 'legacy'])

    # ---------------- per-run numbers ----------------
    md += per_run_table(ic14, 'ICEWS14, released architecture — every run') + ['']
    if ic05:
        md += per_run_table(ic05, 'ICEWS05-15, released architecture — every run') + ['']
    payload['ic14_runs'] = ic14
    payload['ic05_runs'] = ic05

    # ---------------- protocol summaries ----------------
    lines, s14 = protocol_table(ic14, PAPER['ICEWS14'], 'ICEWS14 — protocol summary')
    md += lines + ['']
    payload['ic14_protocols'] = s14
    if ic05:
        lines, s05 = protocol_table(ic05, PAPER['ICEWS05-15'], 'ICEWS05-15 — protocol summary')
        md += lines + ['']
        payload['ic05_protocols'] = s05

    # ---------------- variance decomposition ----------------
    lines = ['### ICEWS14 — variance decomposition', '']
    by_seed42 = [r['plain'] for r in ic14 if r['seed'] == 42]
    m42, sd42 = ms(by_seed42)
    by_seed = {}
    for r in ic14:
        by_seed.setdefault(r['seed'], []).append(r['plain'])
    seed_means = [st.mean(v) for v in by_seed.values()]
    msd = st.stdev(seed_means) if len(seed_means) > 1 else None
    lines += [f'- seed 42 repeated {len(by_seed42)} times: ' +
              ', '.join(f'{v:.4f}' for v in by_seed42) + f' → sd **{sd42:.4f}**',
              f'- {len(seed_means)} distinct seeds: ' +
              ', '.join(f'{s}:{st.mean(v):.4f}' for s, v in sorted(by_seed.items())) +
              f' → sd **{msd:.4f}**',
              f'- best single run of all: **{max(r["plain"] for r in ic14):.4f}**']
    payload['variance'] = {'seed42_runs': by_seed42, 'seed42_sd': sd42,
                           'seed_means': {str(s): st.mean(v) for s, v in by_seed.items()},
                           'seed_sd': msd, 'best_run': max(r['plain'] for r in ic14)}
    md += lines + ['']

    # ---------------- recency prior (PATCH 7) ----------------
    lines = ['### Recency prior (PATCH 7) — paired by seed', '',
             '| dataset | released | + decay | Δ |', '|---|---|---|---|']
    pairs = []
    for key, rel, dec in (('ICEWS14', ic14, ic14_gamma), ('ICEWS05-15', ic05, ic05_gamma)):
        rel_by = {r['seed']: r['plain'] for r in rel if r['plain'] is not None}
        dec_by = {r['seed']: r['plain'] for r in dec if r['plain'] is not None}
        common = sorted(set(rel_by) & set(dec_by))
        if not common:
            continue
        a = st.mean([rel_by[s] for s in common])
        b = st.mean([dec_by[s] for s in common])
        lines.append(f'| {key} | {a:.4f} (n={len(common)}) | {b:.4f} (n={len(common)}) | '
                     f'{b - a:+.4f} |')
        pairs.append({'dataset': key, 'seeds': common, 'released': a, 'decay': b,
                      'delta': b - a})
    payload['decay'] = pairs
    md += lines + ['']

    OUT_MD.write_text('\n'.join(md), encoding='utf-8')
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print('\n'.join(md))
    print('wrote', OUT_MD, 'and', OUT_JSON)


if __name__ == '__main__':
    main()
