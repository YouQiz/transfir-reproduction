"""Evaluate every ICEWS05-15 checkpoint under all ranking protocols and aggregate.

Why this exists
---------------
The paper reports ICEWS05-15 emerging MRR = 0.2204 from a single run.  A single
number cannot tell us whether a reproduction gap is a real discrepancy or seed
noise, so we need mean +- sd across seeds, measured under each protocol.

For every seed we pick the *most trained* checkpoint found under ``results/``:
the directory whose ``log.txt`` records the largest number of completed epochs.
Partial runs (interrupted, or still early in early-stopping patience) are
therefore ignored automatically instead of being picked by timestamp.

Usage
-----
    python eval_0515_all_seeds.py                  # eval missing seeds, then aggregate
    python eval_0515_all_seeds.py --aggregate-only # reuse existing eval_0515_seed*.json
    python eval_0515_all_seeds.py --seeds 1 2 42

Each seed writes ``../eval_0515_seed<N>.json`` (same schema as eval_filtered.py);
the aggregate lands in ``../eval_0515_seeds.json``.
"""

import argparse
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent

# ICEWS05-15 released hyper-parameters (from the paper's appendix / released log)
HPARAMS = dict(
    dataset="ICEWS05-15",
    split_ratio=30,
    max_length=10,
    hidden_dim=1024,
    num_layers=3,
    num_code=30,
)

PEER_MRR = 0.2204          # TransFIR, Table 1 of arXiv 2604.10164
PROTOCOLS = ["none", "same", "all", "ts"]
SUBSET = "emerging"        # the subset the paper's headline number refers to

EPOCH_RE = re.compile(r"Epoch: \d+, Train Loss")


def completed_epochs(run_dir: Path) -> int:
    """Number of finished training epochs recorded in a run directory."""
    log = run_dir / "log.txt"
    if not log.exists():
        return -1
    try:
        return len(EPOCH_RE.findall(log.read_text(encoding="utf-8", errors="replace")))
    except OSError:
        return -1


def find_checkpoints(seeds, only_dir=None):
    """seed -> (model_path, embedding_path, run_dir, epochs).

    only_dir restricts the search to run directories whose name contains that
    substring -- needed because the 2026-11-05 runs were trained with PATCH 7
    (learnable decay, 153 params) while the 2026-11-07 reruns are on the released
    architecture (152 params).  Both sets live under results/, so they have to be
    told apart explicitly.
    """
    found = {}
    for model_path in (HERE / "results").glob(f"*{HPARAMS['dataset']}*/model_*_seed_*.pth"):
        if only_dir and only_dir not in model_path.parent.name:
            continue
        m = re.search(r"_seed_(\d+)\.pth$", model_path.name)
        if not m:
            continue
        seed = int(m.group(1))
        if seeds and seed not in seeds:
            continue
        emb = model_path.parent / model_path.name.replace("model_", "embedding_", 1)
        if not emb.exists():
            continue
        epochs = completed_epochs(model_path.parent)
        prev = found.get(seed)
        # more epochs wins; ties broken by modification time
        key = (epochs, model_path.stat().st_mtime)
        if prev is None or key > (prev[3], prev[0].stat().st_mtime):
            found[seed] = (model_path, emb, model_path.parent, epochs)
    return found


def run_eval(seed, model_path, emb_path, suffix=""):
    out = OUT_DIR / f"eval_0515_seed{seed}{suffix}.json"
    cmd = [
        sys.executable, "eval_filtered.py",
        "--dataset", HPARAMS["dataset"],
        "--split_ratio", str(HPARAMS["split_ratio"]),
        "--max_length", str(HPARAMS["max_length"]),
        "--hidden_dim", str(HPARAMS["hidden_dim"]),
        "--num_layers", str(HPARAMS["num_layers"]),
        "--num_code", str(HPARAMS["num_code"]),
        "--seed", str(seed),
        "--ckpt_model", str(model_path),
        "--ckpt_embedding", str(emb_path),
        "--out", str(out),
    ]
    print(f"[eval] seed {seed} -> {out.name}")
    print("       " + " ".join(cmd[1:]))
    res = subprocess.run(cmd, cwd=str(HERE))
    if res.returncode != 0:
        print(f"[eval] seed {seed} FAILED (exit {res.returncode})")
        return None
    return out


def load_metric(seed, suffix=""):
    path = OUT_DIR / f"eval_0515_seed{seed}{suffix}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    row = {}
    for proto in PROTOCOLS:
        block = d.get("protocols", {}).get(proto, {}).get(SUBSET)
        if block:
            row[proto] = block
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="evaluate only these seeds (default: all with a checkpoint); "
                         "aggregation always covers every seed that has a result")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="do not launch new evaluations")
    ap.add_argument("--only-dir", default=None,
                    help="only consider run directories containing this substring")
    ap.add_argument("--suffix", default="",
                    help="suffix for the eval_0515_seed*.json output files")
    args = ap.parse_args()

    ckpts = find_checkpoints(None, only_dir=args.only_dir)   # every seed we have a checkpoint for
    if not ckpts:
        sys.exit("no ICEWS05-15 checkpoints found under results/")
    to_eval = sorted(ckpts) if not args.seeds else [s for s in sorted(ckpts) if s in args.seeds]
    if args.seeds:
        missing = sorted(set(args.seeds) - set(ckpts))
        if missing:
            print(f"[warn] no checkpoint yet for seed(s) {missing}")

    print(f"{'seed':>5} | {'epochs':>6} | eval | run directory")
    print("-" * 88)
    for seed in sorted(ckpts):
        model, emb, run_dir, epochs = ckpts[seed]
        flag = "yes " if seed in to_eval else "skip"
        print(f"{seed:>5} | {epochs:>6} | {flag} | {run_dir.name}")

    if not args.aggregate_only:
        for seed in to_eval:
            model, emb, _, _ = ckpts[seed]
            run_eval(seed, model, emb, suffix=args.suffix)

    rows = {s: r for s in sorted(ckpts) if (r := load_metric(s, suffix=args.suffix))}
    if not rows:
        sys.exit("no evaluation results available")

    print()
    print("ICEWS05-15, emerging-entity subset (n = queries in that subset)")
    print(f"{'protocol':>9} | {'seeds':>5} | {'MRR mean':>9} | {'sd':>7} | "
          f"{'H@1':>7} | {'H@10':>7} | {'n':>5} | per-seed MRR")
    print("-" * 108)
    summary = {"dataset": HPARAMS["dataset"], "subset": SUBSET,
               "paper_mrr": PEER_MRR, "seeds": sorted(rows), "protocols": {}}
    for proto in PROTOCOLS:
        vals = [(s, r[proto]["MRR"]) for s, r in rows.items() if proto in r]
        if not vals:
            continue
        mrr = [v for _, v in vals]
        mean = st.mean(mrr)
        sd = st.stdev(mrr) if len(mrr) > 1 else 0.0
        h1 = st.mean([rows[s][proto]["H@1"] for s, _ in vals])
        h10 = st.mean([rows[s][proto]["H@10"] for s, _ in vals])
        n = rows[vals[0][0]][proto].get("n", "")
        per = "  ".join(f"{s}:{v:.4f}" for s, v in vals)
        print(f"{proto:>9} | {len(vals):>5} | {mean:>9.4f} | {sd:>7.4f} | "
              f"{h1:>7.4f} | {h10:>7.4f} | {n:>5} | {per}")
        summary["protocols"][proto] = {
            "mean_mrr": mean, "sd_mrr": sd, "n_seeds": len(vals),
            "mean_hit1": h1, "mean_hit10": h10,
            "per_seed_mrr": dict(vals),
            "delta_vs_paper": mean - PEER_MRR,
        }

    print()
    print(f"paper (single run)      |     1 | {PEER_MRR:>9.4f} |       - |        - |        - |     - |")
    for proto, s in summary["protocols"].items():
        d = s["delta_vs_paper"]
        sig = "" if s["sd_mrr"] == 0 else f" ({(d / s['sd_mrr']):+.1f} sd)"
        print(f"delta {proto:<17} {d:+.4f}{sig}")

    out = OUT_DIR / f"eval_0515_seeds{args.suffix}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
