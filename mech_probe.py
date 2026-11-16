"""Mechanism probe: is the codebook actually doing more work in the B model?

The paper's repair section leaves one question open: blanking 15% of the training chains
lifts the *warm* query buckets too, and we do not know why.  The hypothesis is that the
empty-chain path forces the pseudo-type codebook and the text-only branch to carry
gradient, and the codebook feeds the drift term that every candidate entity passes
through.  If that is right, B should show (a) more codewords in use and a flatter usage
distribution, (b) a larger drift-to-static ratio on the candidate set, and (c) more
distinct query types per timestep than the released model and than the truncation
control.

Data comes from PATCH 14 accumulators inside MyModel.forward (MECH_DUMP), so the numbers
are measured on the real inference path, not on a re-implementation.

    python mech_probe.py --tag baseline --ckpt_model <...> --ckpt_embedding <...> --out ../mech_baseline.json
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as M            # noqa: E402  (redirects stdout on import)
sys.stdout = sys.__stdout__
import utils                # noqa: E402
from model import MyModel   # noqa: E402

os.environ.setdefault('VQ_EMA_EVAL', '1')   # same setting as every other reported eval


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='ICEWS14')
    p.add_argument('--split_ratio', type=int, default=30)
    p.add_argument('--max_length', type=int, default=30)
    p.add_argument('--num_layers', type=int, default=3)
    p.add_argument('--hidden_dim', type=int, default=768)
    p.add_argument('--num_heads', type=int, default=8)
    p.add_argument('--num_code', type=int, default=50)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--history_len', type=int, default=14)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=3,
                   help='number of test timesteps to sweep (aggregates over thousands of '
                        'entities and queries, so three is plenty)')
    p.add_argument('--tag', default='run')
    p.add_argument('--ckpt_model', required=True)
    p.add_argument('--ckpt_embedding', required=True)
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = utils.load_data(args.dataset)
    ratio = {10: [0.8, 0.1, 0.1], 30: [0.5, 0.2, 0.3],
             50: [0.3, 0.2, 0.5], 70: [0.2, 0.1, 0.7]}[args.split_ratio]
    data = M.re_spilt(data, ratio)

    all_triple = np.concatenate([data.train, data.valid, data.test], axis=0)
    times = np.unique(all_triple[:, 3])
    n_tr = int(len(times) * ratio[0])
    n_va = int(len(times) * (ratio[0] + ratio[1]))

    all_relations = np.unique(all_triple[:, 1])
    inv = all_triple[:, [2, 1, 0, 3]]
    inv[:, 1] += len(all_relations)
    all_triple_full = np.concatenate([all_triple, inv], axis=0)
    all_entities = np.unique(np.concatenate([all_triple[:, 0], all_triple[:, 2]]))

    entity_history = {}
    for e in all_entities:
        t = all_triple_full[all_triple_full[:, 0] == e]
        entity_history[e] = t[np.argsort(t[:, 3])]
    dataset = M.TKGDataset(entity_history, all_triple_full)

    with open(f'data/{args.dataset}/{args.dataset}_T_{args.history_len}.pkl', 'rb') as f:
        history_dataset = pickle.load(f)

    M.set_random_seed(args.seed)
    embedding_dict = M.get_init_embedding(
        f'data/{args.dataset}/{args.dataset}_Bert_Entity_Embedding.npy',
        data.num_nodes, data.num_rels, args.hidden_dim, device=device)

    sd = torch.load(args.ckpt_model, map_location=device)
    for flag, key in (('TRANSFIR_DECAY', 'time_decay_gamma'),
                      ('TRANSFIR_REGISTER', 'relation_embedding')):
        if key in sd:
            os.environ[flag] = '1'
        else:
            os.environ.pop(flag, None)

    model = MyModel(data.num_nodes, data.num_rels, num_heads=args.num_heads,
                    entity_dim=args.hidden_dim, relation_dim=args.hidden_dim,
                    num_layers=args.num_layers, dropout=args.dropout,
                    word_embedding=True,
                    word_embedding_path=f'data/{args.dataset}/{args.dataset}_Bert_Entity_Embedding.npy',
                    layer_norm=True, word_embedding_dim=768,
                    num_code=args.num_code, ablation='None').to(device)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not unexp and not miss, (miss, unexp)
    saved = torch.load(args.ckpt_embedding, map_location=device)
    for k in ('relation_embedding', 'cls_embedding', 'missing_embedding'):
        embedding_dict[k] = saved[k]
    model.eval()

    model._mech = {
        'n_batches': 0, 'n_queries': 0,
        'ent_hist': torch.zeros(args.num_code, dtype=torch.int64),
        'query_hist': torch.zeros(args.num_code, dtype=torch.int64),
        'n_query_types': [],
        'drift_norm': 0.0, 'static_norm': 0.0,
        'drift_max_norm': 0.0, 'query_norm': 0.0,
    }

    start_year = n_tr + (n_va - n_tr)
    with torch.no_grad():
        for year in range(start_year, min(start_year + args.steps, len(dataset))):
            data_for_year = dataset[year]
            hist = history_dataset[year]
            chain_emb, chain_mask, select_chain = M.prepare_data_one_hop_chain(
                data_for_year, hist, embedding_dict, model, one_hop_length=args.max_length)
            for b_i in range(2):
                a = int(b_i * len(data_for_year) / 2)
                b = int((b_i + 1) * len(data_for_year) / 2)
                if b <= a:
                    continue
                triples = data_for_year[a:b].to(device)
                model(triples, chain_emb[a:b], chain_mask[a:b], embedding_dict,
                      dt=torch.as_tensor(select_chain[a:b, :, 3],
                                         dtype=torch.float, device=device))

    m = model._mech
    nb = max(m['n_batches'], 1)

    def entropy_stats(hist):
        h = hist.numpy().astype(np.float64)
        p = h / max(h.sum(), 1)
        nz = p[p > 0]
        ent = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
        return {
            'codes_used': int((h > 0).sum()),
            'codes_total': int(len(h)),
            'entropy_nats': ent,
            'entropy_normalised': ent / np.log(len(h)) if len(h) > 1 else 0.0,
            'max_share': float(p.max()) if len(p) else 0.0,
            'perplexity': float(np.exp(ent)),
        }

    out = {
        'tag': args.tag,
        'checkpoint': os.path.basename(args.ckpt_model),
        'dataset': args.dataset,
        'num_code': args.num_code,
        'n_batches': m['n_batches'],
        'n_queries': m['n_queries'],
        'entity_level': entropy_stats(m['ent_hist']),
        'query_level': entropy_stats(m['query_hist']),
        'query_types_per_batch_mean': float(np.mean(m['n_query_types'])) if m['n_query_types'] else 0.0,
        'drift_norm_mean': m['drift_norm'] / nb,
        'static_norm_mean': m['static_norm'] / nb,
        'drift_over_static': (m['drift_norm'] / nb) / max(m['static_norm'] / nb, 1e-9),
        'drift_max_over_static': (m['drift_max_norm'] / nb) / max(m['static_norm'] / nb, 1e-9),
        'query_norm_mean': m['query_norm'] / nb,
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)

    print(f"\n=== {out['tag']} ({out['checkpoint']}) ===")
    print(f"  codewords used     : {out['entity_level']['codes_used']}/{out['num_code']} entities, "
          f"{out['query_level']['codes_used']}/{out['num_code']} queries")
    print(f"  usage entropy      : entity {out['entity_level']['entropy_normalised']:.3f} "
          f"(ppl {out['entity_level']['perplexity']:.1f}), "
          f"query {out['query_level']['entropy_normalised']:.3f} "
          f"(ppl {out['query_level']['perplexity']:.1f})")
    print(f"  max single share   : entity {out['entity_level']['max_share']:.3f}, "
          f"query {out['query_level']['max_share']:.3f}")
    print(f"  query types/batch  : {out['query_types_per_batch_mean']:.2f}")
    print(f"  drift / static     : {out['drift_over_static']:.4f}  "
          f"(max {out['drift_max_over_static']:.4f})")
    print(f"  saved to {args.out}")


if __name__ == '__main__':
    main()
