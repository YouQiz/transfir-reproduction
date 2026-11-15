"""Evaluate and compare the A/B algorithm-improvement runs on ICEWS14.

Variants
--------
A  TRANSFIR_BIAS_TRAIN=1  train-time logit adjustment against the model's own EMA
                          per-entity score bias (model.py PATCH 11)
B  TRANSFIR_COLD_MASK=1   cold-start simulation: blank the interaction chain of a
                          random 15% of training queries (main.py PATCH 12)
C  baseline               released configuration, 7 runs / 5 seeds

Baselines are read from the existing evaluation files so every number below is
traceable to a JSON on disk:

  seed 42 : eval_ic14_v2_seed42.json, eval_rerun_seed42_rep1.json,
            eval_rerun_seed42_rep2.json          (three runs, seed-mean)
  seed  1 : eval_ic14_v2_seed1.json
  seed  2 : eval_ic14_v2_seed2.json

The seed-42 baseline is the mean of its three runs because a single run at fixed
seed still scatters by 0.0037 (measured run-to-run sd); comparing one A run
against one C run would carry that scatter into the delta.

Usage
-----
    python ab_compare.py                 # eval any finished run, then tabulate
    python ab_compare.py --aggregate-only
"""

import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent

HPARAMS = dict(dataset="ICEWS14", split_ratio=30, max_length=30,
               hidden_dim=768, num_layers=3, num_code=50)

PROTOCOLS = ["none", "same", "all", "ts"]
SUBSET = "emerging"
BIAS_ALPHA = 0.5          # the alpha A was trained with, reused at inference

BASELINE = {
    42: ["eval_ic14_v2_seed42.json", "eval_rerun_seed42_rep1.json",
         "eval_rerun_seed42_rep2.json"],
    1: ["eval_ic14_v2_seed1.json"],
    2: ["eval_ic14_v2_seed2.json"],
    3: ["eval_rerun_seed3.json"],
    4: ["eval_rerun_seed4.json"],
}
# every released-configuration ICEWS14 evaluation on disk -> the seed population.
# Used as an unpaired fallback for runs whose seed has no matched baseline.
POPULATION = ["eval_ic14_v2_seed42.json", "eval_ic14_v2_seed1.json",
              "eval_ic14_v2_seed2.json", "eval_rerun_seed42_rep1.json",
              "eval_rerun_seed42_rep2.json", "eval_rerun_seed3.json",
              "eval_rerun_seed4.json"]
VARIANTS = ("A", "A2", "B", "Btrunc")
# run-to-run sd of the pipeline at a fixed seed -> 95% floor for a paired
# single-vs-single comparison
NOISE_SD = 0.0037


def load_manifest(variant):
    path = OUT_DIR / f"ab_manifest_{variant}.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, list) else [data]


def find_ckpt(run_dir):
    model = sorted((run_dir).glob("model_*.pth"))
    if not model:
        return None, None
    m = model[-1]
    emb = m.parent / m.name.replace("model_", "embedding_", 1)
    return m, (emb if emb.exists() else None)


def run_eval(tag, seed, model, emb):
    out = OUT_DIR / f"eval_ab_{tag}.json"
    cmd = [sys.executable, "eval_filtered.py",
           "--dataset", HPARAMS["dataset"],
           "--split_ratio", str(HPARAMS["split_ratio"]),
           "--max_length", str(HPARAMS["max_length"]),
           "--hidden_dim", str(HPARAMS["hidden_dim"]),
           "--num_layers", str(HPARAMS["num_layers"]),
           "--num_code", str(HPARAMS["num_code"]),
           "--seed", str(seed),
           "--ckpt_model", str(model),
           "--ckpt_embedding", str(emb),
           "--out", str(out),
           "--bias_alpha", str(BIAS_ALPHA),
           "--dump_ranks", str(OUT_DIR / f"ranks_ab_{tag}.npz")]
    print(f"[eval] {tag} -> {out.name}")
    res = subprocess.run(cmd, cwd=str(HERE))
    if res.returncode != 0:
        print(f"[eval] {tag} FAILED (exit {res.returncode})")
        return None
    return out


def proto_block(js, proto):
    return js.get("protocols", {}).get(proto, {}).get(SUBSET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    runs = []                                  # (variant, seed, tag, run_dir)
    for variant in VARIANTS:
        for rec in load_manifest(variant):
            run_dir = HERE / "results" / rec["dir"]
            if rec.get("exit") != 0 or not rec.get("dir"):
                print(f"[skip] {rec['tag']}: exit={rec.get('exit')}")
                continue
            model, emb = find_ckpt(run_dir)
            if model is None or emb is None:
                print(f"[skip] {rec['tag']}: no checkpoint in {run_dir}")
                continue
            runs.append((variant, int(rec["seed"]), rec["tag"], run_dir))

    if not runs:
        sys.exit("no finished A/B run found")

    if not args.aggregate_only:
        for variant, seed, tag, run_dir in runs:
            out = OUT_DIR / f"eval_ab_{tag}.json"
            if out.exists():
                continue
            model, emb = find_ckpt(run_dir)
            run_eval(tag, seed, model, emb)

    # ---- baseline, seed-matched -------------------------------------------
    base = {}
    for seed, files in BASELINE.items():
        vals, alls = [], []
        for f in files:
            p = OUT_DIR / f
            if not p.exists():
                continue
            js = json.loads(p.read_text(encoding="utf-8"))
            b = proto_block(js, "none")
            if b:
                vals.append(b["MRR"])
                alls.append(js["protocols"]["none"]["all"]["MRR"])
        if vals:
            base[seed] = (st.mean(vals), st.mean(alls), len(vals))

    # ---- seed population, for runs with no matched baseline ---------------
    pop_eme, pop_all = [], []
    for f in POPULATION:
        p = OUT_DIR / f
        if not p.exists():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        b = proto_block(js, "none")
        if b:
            pop_eme.append(b["MRR"])
            pop_all.append(js["protocols"]["none"]["all"]["MRR"])
    pop = (st.mean(pop_eme), st.mean(pop_all), len(pop_eme)) if pop_eme else None

    # ---- results ----------------------------------------------------------
    rows = []
    for variant, seed, tag, _run_dir in runs:
        p = OUT_DIR / f"eval_ab_{tag}.json"
        if not p.exists():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        raw = proto_block(js, "none")
        adj = proto_block(js, "none_bias")
        if not raw:
            continue
        rows.append(dict(variant=variant, seed=seed, tag=tag,
                         raw=raw["MRR"], raw_h1=raw["H@1"],
                         adj=(adj["MRR"] if adj else None),
                         all_mrr=js["protocols"]["none"]["all"]["MRR"],
                         same=proto_block(js, "same")["MRR"],
                         n=raw.get("n")))

    print()
    if pop:
        print(f"baseline population (released config, {pop[2]} runs): "
              f"emerging {pop[0]:.4f}, all-query {pop[1]:.4f}")
    print(f"ICEWS14, emerging subset (n = {rows[0]['n']}), protocol = raw ranking")
    print(f"{'run':>14} | {'seed':>4} | {'baseline':>8} | {'raw MRR':>7} | "
          f"{'delta':>7} | {'adj MRR':>7} | {'adj-C':>7} | {'all MRR':>7}")
    print("-" * 92)
    for r in rows:
        b = base.get(r["seed"])
        # a run whose seed has no released-configuration run of its own can only be
        # compared against the population; mark it so it is never read as paired
        paired = b is not None
        if not paired and pop:
            b = pop
        bm = b[0] if b else float("nan")
        ba = b[1] if b else float("nan")
        d = r["raw"] - bm
        da = (r["adj"] - bm) if r["adj"] is not None else float("nan")
        star = "" if paired else "*"
        print(f"{r['tag'] + star:>14} | {r['seed']:>4} | {bm:>8.4f} | {r['raw']:>7.4f} | "
              f"{d:>+7.4f} | {r['adj'] if r['adj'] is not None else float('nan'):>7.4f} | "
              f"{da:>+7.4f} | {r['all_mrr']:>7.4f}")

    print()
    for variant in VARIANTS:
        sel = [r for r in rows if r["variant"] == variant]
        if not sel:
            continue
        d = [r["raw"] - base[r["seed"]][0] for r in sel if r["seed"] in base]
        dall = [r["all_mrr"] - base[r["seed"]][1] for r in sel if r["seed"] in base]
        unpaired = [r["tag"] for r in sel if r["seed"] not in base]
        line = f"{variant} (n={len(d)} paired"
        if unpaired:
            line += f", {len(unpaired)} unpaired: {', '.join(unpaired)}"
        line += ")"
        if d:
            floor = NOISE_SD * (2 ** 0.5) / max(len(d), 1) ** 0.5 * 1.96
            line += (f": raw delta {st.mean(d):+.4f} "
                     f"(sd {st.stdev(d) if len(d) > 1 else 0:.4f}, "
                     f"95% floor +-{floor:.4f})"
                     + (f" | all-query delta {st.mean(dall):+.4f}" if dall else ""))
        if unpaired:
            # report the unpaired runs separately instead of averaging them in
            ups = [r for r in sel if r["seed"] not in base]
            if pop:
                line += (f" | unpaired vs population: raw "
                         f"{st.mean([r['raw'] for r in ups]) - pop[0]:+.4f}, all "
                         f"{st.mean([r['all_mrr'] for r in ups]) - pop[1]:+.4f}")
        print(line)

    out = OUT_DIR / "ab_compare.json"
    out.write_text(json.dumps({"rows": rows,
                               "baseline": {str(k): v for k, v in base.items()},
                               "noise_sd": NOISE_SD}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
