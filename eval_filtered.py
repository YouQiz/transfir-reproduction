"""Filtered vs unfiltered re-evaluation of a trained TransFIR checkpoint.

Loads an existing checkpoint (no retraining) and recomputes test metrics under
three ranking protocols:
  none : released-code behaviour (raw ranking, no filtering)
  same : filter only other true tails of the SAME timestep
  all  : filter every true tail of the same (subject, relation) in the WHOLE graph
"""
import os, sys, pickle, argparse, json
import numpy as np
import torch

_real_stdout = sys.stdout
import main as M                      # module-level code hijacks sys.stdout
sys.stdout = _real_stdout

import utils
from model import MyModel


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
    p.add_argument('--ckpt_model', required=True)
    p.add_argument('--ckpt_embedding', required=True)
    p.add_argument('--out', default='eval_result.json')
    p.add_argument('--dump_ranks', default=None,
                   help='optional .npz path: save per-query ranks for slice analysis')
    p.add_argument('--ablate', default='none', choices=['none', 'chain', 'text', 'both'],
                   help='inference-time ablation: zero the interaction chain and/or the BERT entity embedding')
    return p.parse_args()


def metrics(rank_tensor, triples_list, subset_index=None):
    r = torch.cat(rank_tensor).float()
    if subset_index is not None and len(subset_index) > 0:
        r = r[subset_index]
    return {
        'MRR': float(torch.mean(1.0 / r).item()),
        'H@1': float(torch.mean((r <= 1).float()).item()),
        'H@3': float(torch.mean((r <= 3).float()).item()),
        'H@10': float(torch.mean((r <= 10).float()).item()),
        'n': int(r.numel()),
    }


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = utils.load_data(args.dataset)
    ratio = {10: [0.8, 0.1, 0.1], 30: [0.5, 0.2, 0.3],
             50: [0.3, 0.2, 0.5], 70: [0.2, 0.1, 0.7]}[args.split_ratio]
    data = M.re_spilt(data, ratio)

    known_entity = set(data.train[:, 0].tolist() + data.train[:, 2].tolist())
    unknown_entity_index = torch.tensor(list(set(range(data.num_nodes)) - known_entity), dtype=torch.long)
    known_tv = set(data.train[:, 0].tolist() + data.train[:, 2].tolist()
                   + data.valid[:, 0].tolist() + data.valid[:, 2].tolist())
    known_tv_index = torch.tensor(list(known_tv), dtype=torch.long)

    all_triple = np.concatenate([data.train, data.valid, data.test], axis=0)
    times = np.unique(all_triple[:, 3])
    n_tr = int(len(times) * ratio[0])
    n_va = int(len(times) * (ratio[0] + ratio[1]))
    train_time = times[:n_tr]
    valid_time = times[n_tr:n_va]
    test_time = times[n_va:][:-1]

    all_entities = np.unique(np.concatenate([all_triple[:, 0], all_triple[:, 2]]))
    all_relations = np.unique(all_triple[:, 1])
    inv = all_triple[:, [2, 1, 0, 3]]
    inv[:, 1] += len(all_relations)
    all_triple_full = np.concatenate([all_triple, inv], axis=0)

    entity_history = {}
    for e in all_entities:
        t = all_triple_full[all_triple_full[:, 0] == e]
        entity_history[e] = t[np.argsort(t[:, 3])]
    dataset = M.TKGDataset(entity_history, all_triple_full)

    with open(f'data/{args.dataset}/{args.dataset}_T_{args.history_len}.pkl', 'rb') as f:
        history_dataset = pickle.load(f)

    # global (s, r) -> tails index for the "all" protocol
    filter_all = {}
    for s, r, o, t in all_triple_full:
        filter_all.setdefault((int(s), int(r)), set()).add(int(o))

    # [PATCH 6] four attributes are nn.Parameter(...).to(device) -> plain Tensors:
    # xavier-initialised, never trained, absent from state_dict. Reproduce the
    # same RNG stream as training (seed -> get_init_embedding -> MyModel) so they
    # get identical values.
    M.set_random_seed(args.seed)
    embedding_dict = M.get_init_embedding(
        f'data/{args.dataset}/{args.dataset}_Bert_Entity_Embedding.npy',
        data.num_nodes, data.num_rels, args.hidden_dim, device=device)
    model = MyModel(data.num_nodes, data.num_rels, num_heads=args.num_heads,
                    entity_dim=args.hidden_dim, relation_dim=args.hidden_dim,
                    num_layers=args.num_layers, dropout=args.dropout,
                    word_embedding=True,
                    word_embedding_path=f'data/{args.dataset}/{args.dataset}_Bert_Entity_Embedding.npy',
                    layer_norm=True, word_embedding_dim=768,
                    num_code=args.num_code, ablation='None').to(device)

    model.load_state_dict(torch.load(args.ckpt_model, map_location=device))
    saved = torch.load(args.ckpt_embedding, map_location=device)
    for k in ('relation_embedding', 'cls_embedding', 'missing_embedding'):
        embedding_dict[k] = saved[k]
    model.eval()
    if args.ablate in ('text', 'both'):
        # remove the textual prior: entity name embedding is no longer informative
        model.entity_embedding.zero_()
    print('checkpoint loaded:', os.path.basename(args.ckpt_model), '| ablate =', args.ablate)

    ranks = {'none': [], 'same': [], 'all': [], 'orig': []}
    test_triples = []
    start_year = len(train_time) + len(valid_time)
    end_year = start_year + len(test_time) - 1

    with torch.no_grad():
        for year in range(start_year, end_year):
            data_for_year = dataset[year]
            hist = history_dataset[year]
            same_map = {}
            for s, r, o, t in data_for_year:
                same_map.setdefault((int(s), int(r)), set()).add(int(o))

            year_triples = []
            for batch_id in range(2):
                a = int(batch_id * len(data_for_year) / 2)
                b = int((batch_id + 1) * len(data_for_year) / 2)
                chain_emb, chain_mask, select_chain = M.prepare_data_one_hop_chain(
                    data_for_year, hist, embedding_dict, model, one_hop_length=args.max_length)
                if args.ablate in ('chain', 'both'):
                    chain_emb = torch.zeros_like(chain_emb)
                triples = data_for_year[a:b].to(device)
                score, _ = model(triples, chain_emb[a:b], chain_mask[a:b], embedding_dict,
                                 dt=torch.as_tensor(select_chain[a:b, :, 3], dtype=torch.float, device=device))
                if os.environ.get('DUMP_DIR') and year == start_year and batch_id == 0:
                    _dd = os.environ['DUMP_DIR']
                    os.makedirs(_dd, exist_ok=True)
                    np.save(os.path.join(_dd, 'score_eval.npy'), score.detach().cpu().numpy())
                    np.save(os.path.join(_dd, 'triples_eval.npy'), triples.cpu().numpy())
                    np.save(os.path.join(_dd, 'chain_eval.npy'), chain_emb[a:b].detach().cpu().numpy())
                    import json as _json
                    _sums = {
                        'model.entity_embedding': float(model.entity_embedding.sum()),
                        'dict.entity_embedding': float(embedding_dict['entity_embedding'].sum()),
                        'model.relation_embedding': float(model.relation_embedding.sum()),
                        'dict.relation_embedding': float(embedding_dict['relation_embedding'].sum()),
                        'codebook': float(model.VQDecoder.codebook.sum()),
                        'ema_count': 0.0,
                        'rel_absmax': float(model.relation_embedding.abs().max()),
                        'rel_absmean': float(model.relation_embedding.abs().mean()),
                        'model_cls_absmax': float(model.cls_embedding.abs().max()),
                        'model_empty_absmax': float(model.empty_embedding.abs().max()),
                        'dict_cls': float(embedding_dict['cls_embedding'].sum()),
                        'dict_missing': float(embedding_dict['missing_embedding'].sum()),
                        'bn_relation.mean': float(model.bn_relation.running_mean.sum()),
                        'project.w': float(model.project.weight.sum()),
                        'model.training': int(model.training),
                    }
                    with open(os.path.join(_dd, 'sums_eval.json'), 'w') as _jf:
                        _json.dump(_sums, _jf, indent=2)

                tri_np = triples.cpu().numpy()
                label = torch.as_tensor(tri_np[:, 2], dtype=torch.long, device=device)
                true_score = score.gather(1, label.unsqueeze(1)).squeeze(1)
                base = (score > true_score.unsqueeze(1)).sum(1) + 1
                # original released-code ranking, for A/B comparison
                ranks['orig'].append(utils.get_rank(score, label).cpu())

                for i in range(tri_np.shape[0]):
                    s, r, o, t = (int(tri_np[i, 0]), int(tri_np[i, 1]),
                                  int(tri_np[i, 2]), int(tri_np[i, 3]))
                    ranks['none'].append(int(base[i]))

                    same = same_map.get((s, r), set()) - {o}
                    if same:
                        idx = torch.as_tensor(sorted(same), dtype=torch.long, device=device)
                        corr = int((score[i, idx] > true_score[i]).sum().item())
                        ranks['same'].append(int(base[i]) - corr)
                    else:
                        ranks['same'].append(int(base[i]))

                    glob = filter_all.get((s, r), set()) - {o}
                    if glob:
                        idx = torch.as_tensor(sorted(glob), dtype=torch.long, device=device)
                        corr = int((score[i, idx] > true_score[i]).sum().item())
                        ranks['all'].append(int(base[i]) - corr)
                    else:
                        ranks['all'].append(int(base[i]))

                year_triples.append(tri_np)

            # one entry per timestep, matching main.py (get_emerging_index
            # refreshes the known-entity set after every list element)
            test_triples.append(np.concatenate(year_triples, axis=0))

            print(f'  year {year - start_year + 1}/{end_year - start_year} done', flush=True)

    unk_idx = utils.get_unkown_index(test_triples, unknown_entity_index)
    eme_idx = utils.get_emerging_index(test_triples, known_tv_index)

    if args.dump_ranks:
        np.savez_compressed(
            args.dump_ranks,
            triples=np.concatenate(test_triples, axis=0),
            rank_all=np.asarray(ranks['all'], dtype=np.int64),
            rank_none=np.asarray(ranks['none'], dtype=np.int64),
            emerging_idx=eme_idx.numpy().astype(np.int64),
            unknown_idx=unk_idx.numpy().astype(np.int64),
        )
        print('ranks dumped to', args.dump_ranks)

    result = {'checkpoint': os.path.basename(args.ckpt_model),
              'n_test_triples': int(sum(len(t) for t in test_triples)),
              'n_unknown_subset': int(len(unk_idx)),
              'n_emerging_subset': int(len(eme_idx)),
              'protocols': {}}
    for proto in ('none', 'same', 'all', 'orig'):
        ranks[proto] = [torch.cat(ranks[proto]) if proto == 'orig' else torch.tensor(ranks[proto])]
        result['protocols'][proto] = {
            'all': metrics(ranks[proto], test_triples),
            'unknown': metrics(ranks[proto], test_triples, unk_idx),
            'emerging': metrics(ranks[proto], test_triples, eme_idx),
        }

    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)

    print('\n=== results ===')
    print(f"{'protocol':>8} | {'subset':>9} | {'MRR':>7} | {'H@1':>7} | {'H@3':>7} | {'H@10':>7} | n")
    for proto in ('none', 'same', 'all', 'orig'):
        for sub in ('all', 'unknown', 'emerging'):
            m = result['protocols'][proto][sub]
            print(f"{proto:>8} | {sub:>9} | {m['MRR']:7.4f} | {m['H@1']:7.4f} | {m['H@3']:7.4f} | {m['H@10']:7.4f} | {m['n']}")
    print('\nsaved to', args.out)


if __name__ == '__main__':
    main()
