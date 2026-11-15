"""Consolidate every number used in the paper into one JSON + a readable summary.

Single source of truth so that tables in the paper cannot drift from the logs.

Phase 16 (2026-11-07): ICEWS14 now has seven runs over five seeds, all evaluated
with the same eval_filtered.py, so the seven runs are directly comparable.  The
three 2026-10-23 checkpoints were re-evaluated (eval_ic14_v2_seed*.json) because
the original evals predate PATCH 5 and are therefore not on the same footing.
"""
import json, os, statistics as st

ROOT = os.environ.get('REPRO_ROOT', os.path.dirname(os.path.abspath(__file__)))
PAPER_IC14 = 0.1687
PAPER_IC05 = 0.2204


def load(name):
    # raw evaluation outputs live in results/ in the packaged artifact and next to
    # this script in the working tree
    for cand in (os.path.join(ROOT, 'results', name), os.path.join(ROOT, name)):
        if os.path.exists(cand):
            p = cand
            break
    else:
        return None
    with open(p) as f:
        return json.load(f)


def mean_sd(vals):
    m = sum(vals) / len(vals)
    sd = (sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
    return round(m, 4), round(sd, 4)


def metrics(d, proto):
    return {k: round(d['protocols'][proto]['emerging'][k], 4) for k in ('MRR', 'H@1', 'H@3', 'H@10')}


out = {}

# ---- F1: ICEWS14, seven runs over five seeds, one evaluation script ----
IC14_RUNS = [
    # tag, seed, file, note
    ('seed42_orig', 42, 'eval_ic14_v2_seed42.json', 'first run, 2026-10-23'),
    ('seed1_orig', 1, 'eval_ic14_v2_seed1.json', 'first run, 2026-10-23'),
    ('seed2_orig', 2, 'eval_ic14_v2_seed2.json', 'first run, 2026-10-23'),
    ('seed42_rep1', 42, 'eval_seed42_rep1.json', 'repeat, 2026-11-07'),
    ('seed42_rep2', 42, 'eval_seed42_rep2.json', 'repeat, 2026-11-07'),
    ('seed3', 3, 'eval_seed3.json', 'new seed, 2026-11-07'),
    ('seed4', 4, 'eval_seed4.json', 'new seed, 2026-11-07'),
]

repro = {}
for tag, seed, fn, note in IC14_RUNS:
    d = load(fn)
    if not d:
        continue
    repro[tag] = {
        'seed': seed,
        'note': note,
        'unfiltered': metrics(d, 'none'),
        'same_timestamp': metrics(d, 'same'),
        'all_timestamp': metrics(d, 'all'),
        'n_emerging': d['n_emerging_subset'],
        'n_test': d['n_test_triples'],
    }
out['reproduction'] = repro

_PROTO_ROW = (('unfiltered', 'none'), ('same_timestamp', 'same'), ('all_timestamp', 'all'))
if repro:
    summary = {'paper_reported': PAPER_IC14, 'n_runs': len(repro),
               'n_seeds': len({v['seed'] for v in repro.values()})}
    for key, _ in _PROTO_ROW:
        vals = [r[key]['MRR'] for r in repro.values()]
        m, sd = mean_sd(vals)
        summary[f'{key}_mean'] = m
        summary[f'{key}_sd'] = sd
        summary[f'{key}_gap'] = round(m - PAPER_IC14, 4)
        summary[f'{key}_gap_in_sd'] = round((m - PAPER_IC14) / sd, 2) if sd else None
        for metric in ('MRR', 'H@1', 'H@3', 'H@10'):
            mm, ss = mean_sd([r[key][metric] for r in repro.values()])
            summary[f'{key}_{metric}_mean'] = mm
            summary[f'{key}_{metric}_sd'] = ss

    # variance decomposition: repeat runs at a fixed seed vs the seed population
    per_seed42 = [r['unfiltered']['MRR'] for r in repro.values() if r['seed'] == 42]
    per_seed = {}
    for r in repro.values():
        per_seed.setdefault(r['seed'], []).append(r['unfiltered']['MRR'])
    seed_means = [st.mean(v) for v in per_seed.values()]
    summary['seed42_runs'] = per_seed42
    summary['seed42_run_sd'] = round(st.stdev(per_seed42), 4) if len(per_seed42) > 1 else None
    summary['seed_means'] = {str(k): round(st.mean(v), 4) for k, v in sorted(per_seed.items())}
    summary['seed_population_sd'] = round(st.stdev(seed_means), 4) if len(seed_means) > 1 else None
    # seed_population_sd divides seed 42's three runs by three before comparing, so it
    # understates the per-run spread; these two are the honest alternatives.
    _single = [v[0] for v in per_seed.values() if len(v) == 1]
    _all = [r['unfiltered']['MRR'] for r in repro.values()]
    summary['between_seed_sd_one_run_each'] = round(st.stdev(_single), 4) if len(_single) > 1 else None
    summary['all_run_sd'] = round(st.stdev(_all), 4) if len(_all) > 1 else None
    summary['seed_population_sd_note'] = (
        'computed over seed means, and seed 42 contributes the mean of three runs, so its '
        'deviation is shrunk by sqrt(3).  Quote all_run_sd or between_seed_sd_one_run_each '
        'instead when describing per-run uncertainty.')
    # thresholds for calling a difference real, from the measured per-run sd
    _sd = summary['all_run_sd']
    if _sd:
        import math
        summary['noise_floor'] = {
            'per_run_sd': _sd,
            'single_vs_single_95': round(1.96 * math.sqrt(2) * _sd, 4),
            'three_vs_three_95': round(2.776 * _sd * math.sqrt(2 / 3), 4),
            'five_vs_five_95': round(2.306 * _sd * math.sqrt(2 / 5), 4),
            'note': ('two-sided 95% thresholds for comparing independent groups of runs, '
                     'using the t quantile for the relevant degrees of freedom.'),
        }
    summary['seed_population_sem'] = (round(st.stdev(seed_means) / len(seed_means) ** 0.5, 4)
                                      if len(seed_means) > 1 else None)
    summary['best_of_all_runs'] = round(max(r['unfiltered']['MRR'] for r in repro.values()), 4)
    out['reproduction_summary'] = summary

# ---- F1b: run-to-run trajectories (which epoch validation picks) ----
d = load('trajectory_ic14.json')
if d:
    out['trajectory'] = [
        {k: r[k] for k in ('run', 'n_epochs', 'best_valid_epoch', 'valid_at_best_valid',
                           'test_at_best_valid', 'oracle_epoch', 'oracle_test',
                           'cost_of_selection', 'spearman')}
        for r in d
    ]

# ---- every per-run metric, so that no number in the appendix is untraceable ----
_all_runs = {}
for _tag, _seed, _fn, _note in IC14_RUNS:
    _d = load(_fn)
    if _d:
        _all_runs[_tag] = {
            'dataset': 'ICEWS14', 'seed': _seed,
            'raw': metrics(_d, 'none'), 'same_timestamp': metrics(_d, 'same'),
            'full_graph': metrics(_d, 'all')}
out['all_run_metrics'] = _all_runs

# ---- protocol comparison on the first seed-42 checkpoint ----
d = load('eval_ic14_v2_seed42.json')
if d:
    out['protocol_effect_seed42'] = {
        p: {sub: metrics_sub for sub, metrics_sub in
            {sub: {k: round(d['protocols'][p][sub][k], 4) for k in ('MRR', 'H@1', 'H@3', 'H@10')}
             for sub in ('all', 'unknown', 'emerging')}.items()}
        for p in ('none', 'same', 'all')
    }

# ---- S3: temporal splits ----
splits = {}
for ratio, fn in [(10, 'eval_split_10.json'), (30, 'eval_ic14_v2_seed42.json'),
                  (50, 'eval_split_50.json'), (70, 'eval_split_70.json')]:
    d = load(fn)
    if d:
        splits[str(ratio)] = {
            'n_test': d['n_test_triples'],
            'n_emerging': d['n_emerging_subset'],
            'filtered': metrics(d, 'all'),
            'unfiltered_mrr': round(d['protocols']['none']['emerging']['MRR'], 4),
        }
out['temporal_splits'] = splits

# ---- S4 / S5: slices ----
for tag, fn in [('baseline', 'slice_seed42_s30.json'), ('chain_off', 'slice_ablate_chain.json'),
                ('text_off', 'slice_ablate_text.json'), ('decay', 'slice_decay.json')]:
    d = load(fn)
    if d:
        out.setdefault('slices', {})[tag] = {
            'overall': {k: round(d['overall'][k], 4) for k in ('MRR', 'H@1', 'H@10')},
            'tail_freq': {r['bucket']: round(r['MRR'], 4) for r in d['tail_freq']},
            'rel_freq': {r['bucket']: round(r['MRR'], 4) for r in d['rel_freq']},
            'recency': {r['bucket']: round(r['MRR'], 4) for r in d['recency']},
            'emerging': {r['bucket']: round(r['MRR'], 4) for r in d['emerging']},
        }

# ---- S5b: decay experiment (single run, seed 42) ----
d = load('eval_decay.json')
if d:
    out['decay_experiment'] = {
        'note': ('single run, seed 42, PATCH 7 enabled (learnable decay).  With a '
                 'measured run-to-run sd of 0.0037 this one run cannot establish the '
                 'effect on its own; it is reported as a hypothesis.'),
        'unfiltered_emerging': metrics(d, 'none'),
        'same_timestamp_emerging': metrics(d, 'same'),
        'all_timestamp_emerging': metrics(d, 'all'),
        'unfiltered_emerging_mrr': round(d['protocols']['none']['emerging']['MRR'], 4),
        'filtered_all_entities_mrr': round(d['protocols']['all']['all']['MRR'], 4),
        'delta_unfiltered_vs_baseline': round(
            d['protocols']['none']['emerging']['MRR'] - 0.1635, 4),
        'learned_gamma': 0.3264,
    }

# ---- F3: model selection (valid vs test ranking, first three runs) ----
d = load('selection_gap.json')
if d:
    out['model_selection'] = {
        seed: {
            'n_pairs': v['n_epochs_evaluated'],
            'rho_valid_test': v['spearman_valid_test'],
            'test_at_best_valid': v['test_at_best_valid'],
            'best_test_observed': v['best_test_observed'],
            'cost_of_selection': v['cost_of_selection'],
        }
        for seed, v in d.items()
    }

# ---- secondary dataset (ICEWS05-15) ----
# The 2026-11-05 runs were trained with PATCH 7 (153 params, gamma~0.37) and are
# therefore *not* a reproduction of the released model; 2026-11-07 reruns are.
_IC05_SEEDS = (1, 2, 42)
_IC05_SUFFIX = '_released'


ic05 = {}
for _s in _IC05_SEEDS:
    _d = load(f'eval_0515_seed{_s}{_IC05_SUFFIX}.json')
    if _d:
        ic05[_s] = _d
ic05_gamma = {}
for _s in _IC05_SEEDS:
    _d = load(f'eval_0515_seed{_s}.json')   # the 2026-11-05 runs, decay on
    if _d:
        ic05_gamma[_s] = _d

# extend the per-run metric dump with the secondary dataset
if ic05:
    out.setdefault('all_run_metrics', {})
    for _s, _d in ic05.items():
        out['all_run_metrics'][f'ic05_seed{_s}'] = {
            'dataset': 'ICEWS05-15', 'seed': _s,
            'raw': metrics(_d, 'none'), 'same_timestamp': metrics(_d, 'ts'),
            'full_graph': metrics(_d, 'all')}


def _proto_stats(store, proto):
    vals = [v['protocols'][proto]['emerging']['MRR'] for v in store.values()]
    m, sd = mean_sd(vals)
    n = len(store)
    return {
        'MRR_mean': m,
        'MRR_sd': sd,
        'MRR_per_seed': {str(s): round(v['protocols'][proto]['emerging']['MRR'], 4)
                         for s, v in store.items()},
        'H@1_mean': round(sum(v['protocols'][proto]['emerging']['H@1'] for v in store.values()) / n, 4),
        'H@3_mean': round(sum(v['protocols'][proto]['emerging']['H@3'] for v in store.values()) / n, 4),
        'H@10_mean': round(sum(v['protocols'][proto]['emerging']['H@10'] for v in store.values()) / n, 4),
    }


if ic05:
    _u, _t, _a = _proto_stats(ic05, 'none'), _proto_stats(ic05, 'ts'), _proto_stats(ic05, 'all')
    _first = next(iter(ic05.values()))
    out['secondary_dataset'] = {
        'dataset': 'ICEWS05-15',
        'n_test': _first['n_test_triples'],
        'n_emerging': _first['n_emerging_subset'],
        'seeds': sorted(ic05),
        'note': ('released architecture (no decay, 152 params, VQ_EMA_EVAL=1), same '
                 'hyperparameters as the released run (s30 / L10 / d1024 / l3 / c30); '
                 'each checkpoint is reloaded with --seed equal to its training seed'),
        'unfiltered': _u,
        'time_aware': _t,
        'full_graph_filtered': _a,
        'paper_reported': {'MRR': 0.2204, 'H@3': 0.2617, 'H@10': 0.3827},
        'delta_vs_paper': {
            'unfiltered': round(_u['MRR_mean'] - PAPER_IC05, 4),
            'unfiltered_in_sd': (round((_u['MRR_mean'] - PAPER_IC05) / _u['MRR_sd'], 1)
                                 if _u['MRR_sd'] else None),
            'time_aware': round(_t['MRR_mean'] - PAPER_IC05, 4),
            'full_graph_filtered': round(_a['MRR_mean'] - PAPER_IC05, 4),
        },
    }

if ic05_gamma:
    out['secondary_dataset_withdrawn'] = {
        'note': ('the 2026-11-05 ICEWS05-15 runs were trained with PATCH 7 enabled '
                 '(learnable staleness decay, 153 parameters in state_dict, gamma '
                 '0.37).  They are kept for the record but are NOT a reproduction of '
                 'the released model and must not be compared with the paper.'),
        'unfiltered': _proto_stats(ic05_gamma, 'none'),
        'time_aware': _proto_stats(ic05_gamma, 'ts'),
        'full_graph_filtered': _proto_stats(ic05_gamma, 'all'),
    }

# ---- filtering scope: all-timestamp vs same-timestamp ----
# Both datasets share one schema so the paper's table reads straight off this block.
def _scope(series, paper):
    blk = {}
    for k, vals in series.items():
        m, sd = mean_sd(vals)
        blk[k] = {'mean': m, 'sd': sd, 'gap_to_paper': round(m - paper, 4),
                  'gap_in_sd': round((m - paper) / sd, 2) if sd else None}
    blk['paper_reported'] = paper
    blk['all_minus_same'] = round(blk['all_timestamp']['mean'] - blk['same_timestamp']['mean'], 4)
    blk['filter_minus_none'] = round(blk['all_timestamp']['mean'] - blk['unfiltered']['mean'], 4)
    return blk


out['filtering_scope'] = {}
if repro:
    out['filtering_scope']['ICEWS14'] = _scope({
        'unfiltered':     [r['unfiltered']['MRR'] for r in repro.values()],
        'same_timestamp': [r['same_timestamp']['MRR'] for r in repro.values()],
        'all_timestamp':  [r['all_timestamp']['MRR'] for r in repro.values()],
    }, PAPER_IC14)

if ic05:
    _rows = [v for _, v in sorted(ic05.items())]
    out['filtering_scope']['ICEWS05-15'] = _scope({
        'unfiltered':     [v['protocols']['none']['emerging']['MRR'] for v in _rows],
        'same_timestamp': [v['protocols']['ts']['emerging']['MRR'] for v in _rows],
        'all_timestamp':  [v['protocols']['all']['emerging']['MRR'] for v in _rows],
    }, PAPER_IC05)

_seen = []
for _tag, _seed, _fn, _note in IC14_RUNS:
    _d = load(_fn)
    if _d and 'seen' in _d['protocols']:
        _seen.append(_d['protocols']['seen']['emerging']['MRR'])
_seen_mean = round(sum(_seen) / len(_seen), 4) if _seen else None

# ---- F1 diagnostics: hypotheses tested and eliminated ----
_s = out.get('reproduction_summary', {})
out['reproduction_diagnostics'] = {
    'paper_reported': PAPER_IC14,
    'n_runs': _s.get('n_runs'),
    'released_protocol_mean': _s.get('unfiltered_mean'),
    'released_protocol_sd': _s.get('unfiltered_sd'),
    'released_protocol_gap': _s.get('unfiltered_gap'),
    'released_protocol_gap_in_sd': _s.get('unfiltered_gap_in_sd'),
    'seven_run_max': _s.get('best_of_all_runs'),
    'run_to_run_sd_seed42': _s.get('seed42_run_sd'),
    'seed_population_sd': _s.get('seed_population_sd'),
    'seen_candidates_only': _seen_mean,
    'seen_minus_paper': round(_seen_mean - PAPER_IC14, 4) if _seen_mean else None,
    'seen_n_runs': len(_seen),
    # historical: one-off control experiment on the first seed, kept for the record
    'ema_update_at_eval': 0.1634,
    'no_ema_at_eval': 0.1638,
    'epoch0_loss_run_a': 6.6207,
    'epoch0_loss_run_b': 6.6426,
}

# ---- F2 fix experiment: the four parameters registered ----
_REG_BASE = {42: 0.1635, 1: 0.1598, 2: 0.1630}   # released checkpoints, same seeds
reg = {}
for _seed in (42, 1, 2):
    _d = load(f'eval_register_reg_seed{_seed}.json')
    if _d:
        reg[_seed] = round(_d['protocols']['none']['emerging']['MRR'], 4)
if reg:
    _deltas = {s: round(reg[s] - _REG_BASE[s], 4) for s in reg}
    out['register_experiment'] = {
        'note': ('ICEWS14, seeds 42/1/2, TRANSFIR_REGISTER=1.  Baseline is the '
                 'released-protocol checkpoint evaluation of the same seed.  All three '
                 'seeds get worse, so this is reported as a negative result: the defect '
                 'costs reproducibility, not accuracy.'),
        'per_seed': reg,
        'baseline': {s: _REG_BASE[s] for s in reg},
        'delta': _deltas,
        'mean_registered': round(sum(reg.values()) / len(reg), 4),
        'mean_baseline': round(sum(_REG_BASE[s] for s in reg) / len(reg), 4),
        'mean_delta': round(sum(_deltas.values()) / len(_deltas), 4),
    }

# ---- F5 staleness: how old is the evidence behind each test query ----
_gap = load('gap_stats.json')
if _gap:
    out['staleness'] = {g['dataset']: {
        'time_span_days': g['time_span_days'],
        'test_queries': g['test_queries'],
        'gap_median_days': g['gap_median_days'],
        'gap_p90_days': g['gap_p90_days'],
        'share_beyond_90_days': g['bucket_share']['90+'],
    } for g in _gap}

# ---- F5 paired decay comparison, both datasets ----
_decay05 = {}
for _seed in (42, 1, 2):
    _r = load(f'eval_0515_seed{_seed}_released.json')
    _g = load(f'eval_0515_seed{_seed}.json')
    if _r and _g:
        _decay05[_seed] = round(_g['protocols']['none']['emerging']['MRR']
                             - _r['protocols']['none']['emerging']['MRR'], 4)
if _decay05:
    _d05 = list(_decay05.values())
    _sd05 = (sum((x - sum(_d05) / len(_d05)) ** 2 for x in _d05) / (len(_d05) - 1)) ** 0.5
    out['decay_paired'] = {
        'ICEWS05-15_per_seed_delta': _decay05,
        'ICEWS05-15_mean_delta': round(sum(_d05) / len(_d05), 4),
        'ICEWS05-15_delta_sem': round(_sd05 / len(_d05) ** 0.5, 4),
        'ICEWS14_seed42_delta': 0.0036,
        'note': ('single-run comparison on ICEWS14 (0.1671 vs 0.1635); three paired '
                 'runs on ICEWS05-15.  Neither reaches significance given a run-to-run '
                 'sd of 0.0037.'),
    }

# ---- F5: how large the decay term can actually get ----
_GAMMA = {'ICEWS14': [0.3264], 'ICEWS05-15': [0.4373, 0.3713, 0.3362]}
out['decay_scale'] = {}
for _ds, _g in _GAMMA.items():
    _gap = load('gap_stats.json')
    _p90 = {g['dataset']: g['gap_p90_days'] for g in _gap}[_ds] if _gap else None
    _mu = sum(_g) / len(_g)
    _sd = (sum((x - _mu) ** 2 for x in _g) / (len(_g) - 1)) ** 0.5 if len(_g) > 1 else 0.0
    out['decay_scale'][_ds] = {
        'learned_gamma_per_run': _g,
        'learned_gamma_mean': round(_mu, 4),
        'learned_gamma_sd': round(_sd, 4),
        'p90_gap_days': _p90,
        'p90_penalty_logits': round(_mu * _p90 / 365.0, 4) if _p90 else None,
        'note': 'the decay term is gamma * delta_t / 365, so this is its largest realistic size',
    }

# ---- protocol audit of released code ----
_audit = os.path.join(ROOT, 'audit', 'audit_results.json')
if os.path.exists(_audit):
    with open(_audit) as f:
        a = json.load(f)
    out['protocol_audit'] = {
        'n_repositories': a['n_repositories'],
        'n_filtered_evidence': a['n_filtered_evidence'],
        'n_tie_aware': a['n_tie_aware'],
        'n_no_filter_evidence': a['n_no_filter_evidence'],
    }

with open(os.path.join(ROOT, 'experiments.json'), 'w') as f:
    json.dump(out, f, indent=2)

# readable summary
print(f"=== reproduction: {_s.get('n_runs')} runs, {_s.get('n_seeds')} seeds ===")
for tag, v in repro.items():
    print(f"  {tag:12s} seed {v['seed']:>2}: plain {v['unfiltered']['MRR']:.4f}  "
          f"same-ts {v['same_timestamp']['MRR']:.4f}  full-graph {v['all_timestamp']['MRR']:.4f}")
for key, _ in _PROTO_ROW:
    print(f"  {key:14s} mean {_s[f'{key}_mean']:.4f} sd {_s[f'{key}_sd']:.4f} "
          f"gap {_s[f'{key}_gap']:+.4f} ({_s[f'{key}_gap_in_sd']:+.2f} sd)")
print(f"\n  seed-42 repeats {_s['seed42_runs']} -> sd {_s['seed42_run_sd']}")
print(f"  seed means {_s['seed_means']} -> sd {_s['seed_population_sd']}")
print('\n=== temporal splits ===')
for r, v in splits.items():
    print(f"  {r:>2}%: n={v['n_test']:6d} emerging={v['n_emerging']:5d} "
          f"full-graph MRR {v['filtered']['MRR']:.4f}")
print('\nwrote', os.path.join(ROOT, 'experiments.json'))
