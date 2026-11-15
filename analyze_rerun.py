"""Evaluate the Phase-15 ICEWS14 reruns and separate the two variance components.

For every run listed in the manifest we run eval_filtered.py on its checkpoint and
report the emerging-entity MRR under the four ranking protocols.  Then:

  * run-to-run sigma  -> three samples of seed 42 (the 2026-10-23 baseline plus the
    two fresh repeats) give the spread of *repeating the same experiment*;
  * seed sigma        -> five distinct seeds give the spread of the seed population.

The gap to the published number is then quoted in units of both.  This decides
whether "0.1687" is inside run-to-run noise or genuinely above it.

    python analyze_rerun.py
    python analyze_rerun.py --manifest ../ice0515_rerun_manifest.json \
        --dataset ICEWS05-15 --hidden_dim 1024 --num_code 30 --max_length 10 \
        --paper 0.2204 --prefix eval_0515rerun
"""
import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# this script lives inside the repo, so HERE is the repo root
REPO = HERE if (HERE / 'results').exists() else HERE / 'zhaodazhuang2333-TransFIR-0ccc729'
OUT_DIR = HERE.parent          # repro/, next to the other eval_*.json files
PROTOCOLS = ['none', 'same', 'all', 'ts']


def load_emerging(path):
    """emerging-subset MRR for every protocol present in an eval json."""
    d = json.loads(Path(path).read_text())
    out = {}
    for p in PROTOCOLS:
        if p in d['protocols']:
            out[p] = d['protocols'][p]['emerging']['MRR']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(OUT_DIR / 'ice14_rerun_manifest.json'))
    ap.add_argument('--dataset', default='ICEWS14')
    ap.add_argument('--split_ratio', type=int, default=30)
    ap.add_argument('--max_length', type=int, default=30)
    ap.add_argument('--hidden_dim', type=int, default=768)
    ap.add_argument('--num_layers', type=int, default=3)
    ap.add_argument('--num_code', type=int, default=50)
    ap.add_argument('--paper', type=float, required=True,
                    help='number published for this dataset in our table')
    ap.add_argument('--prefix', default='eval_rerun')
    ap.add_argument('--no_eval', action='store_true',
                    help='only re-aggregate json files that already exist')
    args = ap.parse_args()

    # PowerShell 5.1 writes a BOM, so read utf-8-sig
    runs = json.loads(Path(args.manifest).read_text(encoding='utf-8-sig'))
    if isinstance(runs, dict):
        runs = [runs]

    rows = []
    for r in runs:
        tag = r['tag']
        out_json = OUT_DIR / f'{args.prefix}_{tag}.json'
        if not out_json.exists():
            if args.no_eval:
                continue
            dirs = [d for d in str(r.get('dir') or '').split(';') if d]
            if not dirs:
                print(f'!! {tag}: no result dir recorded, skipped')
                continue
            d = REPO / 'results' / dirs[-1]
            seed = int(r['seed'])
            ck = d / f'model_{args.dataset}_s{args.split_ratio}_L{args.max_length}' \
                    f'_d{args.hidden_dim}_l{args.num_layers}_c{args.num_code}_seed_{seed}.pth'
            em = d / f'embedding_{args.dataset}_s{args.split_ratio}_L{args.max_length}' \
                    f'_d{args.hidden_dim}_l{args.num_layers}_c{args.num_code}_seed_{seed}.pth'
            if not (ck.exists() and em.exists()):
                print(f'!! {tag}: checkpoint missing in {d.name}, skipped')
                continue
            cmd = [sys.executable, 'eval_filtered.py',
                   '--dataset', args.dataset,
                   '--split_ratio', str(args.split_ratio),
                   '--max_length', str(args.max_length),
                   '--hidden_dim', str(args.hidden_dim),
                   '--num_layers', str(args.num_layers),
                   '--num_code', str(args.num_code),
                   '--seed', str(seed),
                   '--ckpt_model', str(ck), '--ckpt_embedding', str(em),
                   '--out', str(out_json)]
            print(f'>> eval {tag} ({dirs[-1]})')
            res = subprocess.run(cmd, cwd=REPO)
            if res.returncode != 0 or not out_json.exists():
                print(f'!! {tag}: eval_failed (exit {res.returncode})')
                continue
        m = load_emerging(out_json)
        rows.append({'tag': tag, 'seed': int(r['seed']), 'dir': r.get('dir'),
                     'minutes': r.get('minutes'), **m})

    if not rows:
        print('nothing to report')
        return

    print('\n## per-run emerging MRR\n')
    head = '| run | seed | ' + ' | '.join(PROTOCOLS) + ' | train (min) |'
    print(head)
    print('|' + '---|' * (len(PROTOCOLS) + 3))
    for x in rows:
        cells = ' | '.join(f'{x[p]:.4f}' if p in x else '—' for p in PROTOCOLS)
        print(f"| {x['tag']} | {x['seed']} | {cells} | {x['minutes'] or '—'} |")

    # ---- variance decomposition on the released protocol ('none') ----------
    proto = 'none'
    canon = {}
    for s in (42, 1, 2):
        f = OUT_DIR / 'release' / 'results' / (
            f'eval_seed{s}_final.json' if args.dataset == 'ICEWS14' else f'eval_0515_seed{s}.json')
        if f.exists():
            canon[s] = load_emerging(f)[proto]

    rep42 = [x[proto] for x in rows if x['seed'] == 42]
    seed42_samples = ([canon[42]] if 42 in canon else []) + rep42
    print(f'\n## seed 42, repeated runs ({len(seed42_samples)} samples)')
    for v in seed42_samples:
        print(f'  {v:.4f}')
    sd_run = st.stdev(seed42_samples) if len(seed42_samples) > 1 else float('nan')
    print(f'  mean = {st.mean(seed42_samples):.4f}   sd = {sd_run:.4f}')

    # five distinct seeds: seed 42 is represented by the mean of its repeats
    seed_means = {}
    for s in sorted({x['seed'] for x in rows} | set(canon)):
        vals = [x[proto] for x in rows if x['seed'] == s]
        if s in canon:
            vals = [canon[s]] + vals
        seed_means[s] = st.mean(vals)
    print(f'\n## distinct seeds ({len(seed_means)})')
    for s, v in seed_means.items():
        print(f'  seed {s:>3}: {v:.4f}')
    sd_seed = st.stdev(seed_means.values()) if len(seed_means) > 1 else float('nan')
    mean_seed = st.mean(seed_means.values())
    sem_seed = sd_seed / len(seed_means) ** 0.5
    print(f'  mean = {mean_seed:.4f}   sd = {sd_seed:.4f}   sem = {sem_seed:.4f}')

    gap = args.paper - mean_seed
    print(f'\n## gap to the published {args.paper:.4f}  ({args.dataset}, {proto})')
    print(f'  ours = {mean_seed:.4f}   gap = {gap:+.4f}')
    if sd_seed == sd_seed and sd_seed > 0:
        print(f'  in units of seed sd          : {gap / sd_seed:+.2f} sigma')
        print(f'  in units of the sem          : {gap / sem_seed:+.2f} sigma')
    if sd_run == sd_run and sd_run > 0:
        print(f'  in units of the run-to-run sd: {gap / sd_run:+.2f} sigma')

    payload = {'dataset': args.dataset, 'protocol': proto, 'paper': args.paper,
               'runs': rows, 'canonical': {str(k): v for k, v in canon.items()},
               'seed42_samples': seed42_samples, 'sd_run': sd_run,
               'seed_means': {str(k): v for k, v in seed_means.items()},
               'mean_seed': mean_seed, 'sd_seed': sd_seed, 'sem_seed': sem_seed,
               'gap': gap}
    dest = OUT_DIR / f'{args.prefix}_analysis.json'
    dest.write_text(json.dumps(payload, indent=2))
    print(f'\nsaved to {dest}')


if __name__ == '__main__':
    main()
