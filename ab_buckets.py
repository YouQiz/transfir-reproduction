"""Frequency-stratified comparison for the A/B runs.

The post-hoc calibration only helped the zero-history bucket (+0.0187) and was
neutral-to-harmful above it, which made it impossible to answer "you just fixed
the subset you report".  A and B are supposed to be different: they change the
model, so the interesting question is whether the gain reaches buckets 1-3 (few
interactions, still cold-ish) instead of only bucket 0.

Buckets are identical to hubness_calib.py / calib3_*.json:
    min(# train+valid interactions of the two endpoints), bucketed as
    0 | 1 | 2-3 | 4-10 | 11-50 | 51+

Inputs are the per-query rank dumps written by
    eval_filtered.py --dump_ranks  (needs prior_min, rank_none, rank_none_bias)
i.e.  ranks_ab_<tag>.npz.  The baseline column is read from calib3_seed<seed>.json
so it stays traceable to the file it came from.

Usage
-----
    python ab_buckets.py                       # all ranks_ab_*.npz found
    python ab_buckets.py --tags vA_seed42 vB_seed42
"""

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent

BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 10, "4-10"),
           (11, 50, "11-50"), (51, 10 ** 9, "51+")]
BASELINE_SEEDS = (42, 1, 2)


def bucket_label(p):
    for lo, hi, name in BUCKETS:
        if lo <= p <= hi:
            return name
    return "51+"


def mrr(ranks):
    return float(np.mean(1.0 / ranks.astype(np.float64))) if len(ranks) else float("nan")


def load_baseline(subset):
    """(bucket -> MRR, ok).

    The emerging subset is entirely bucket 0 (both endpoints unseen => zero prior
    interactions), so calib3_*.json -- which only reports the emerging subset -- can
    serve as the baseline column there.

    For the ALL-query bucket table calib3 is *not* a valid baseline: it would compare
    B over 57,200 queries against a baseline measured on 2,596.  That comparison needs
    per-query rank dumps for the baseline checkpoints (ranks_base_*.npz), produced by
    eval_filtered.py --dump_ranks; without them the baseline column is left NaN.
    """
    per_bucket = {name: [] for _, _, name in BUCKETS}
    if subset == "emerging":
        for seed in BASELINE_SEEDS:
            p = OUT / f"calib3_seed{seed}.json"
            if not p.exists():
                continue
            js = json.loads(p.read_text(encoding="utf-8"))
            for name, blk in js.get("by_prior_interactions", {}).items():
                # hubness_calib.py labels the top bucket "51-+"
                name = "51+" if name == "51-+" else name
                if name in per_bucket:
                    per_bucket[name].append(blk["raw"])
        return ({k: (float(np.mean(v)) if v else float("nan"))
                 for k, v in per_bucket.items()}, True)

    files = sorted(glob.glob(str(OUT / "ranks_base_*.npz")))
    for p in files:
        d = np.load(p)
        prior, rank = d["prior_min"], d["rank_none"]
        for _, _, name in BUCKETS:
            m = bucket_mask(prior, name)
            if m.any():
                per_bucket[name].append(mrr(rank[m]))
    ok = bool(files)
    return ({k: (float(np.mean(v)) if v else float("nan"))
             for k, v in per_bucket.items()}, ok)


def seed_of(tag):
    m = re.search(r"seed(\d+)", tag)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--subset", default="all", choices=["all", "emerging"])
    args = ap.parse_args()

    paths = sorted(glob.glob(str(OUT / "ranks_ab_*.npz")))
    if args.tags:
        paths = [p for p in paths if any(t in Path(p).stem for t in args.tags)]
    if not paths:
        raise SystemExit("no ranks_ab_*.npz found; run eval with --dump_ranks first")

    runs = {}
    for p in paths:
        tag = Path(p).stem.replace("ranks_ab_", "")
        d = np.load(p)
        if "prior_min" not in d:
            print(f"[skip] {tag}: npz has no prior_min (old eval_filtered)")
            continue
        sel = d["emerging_idx"] if args.subset == "emerging" else np.arange(len(d["triples"]))
        runs[tag] = dict(
            prior=d["prior_min"][sel],
            raw=d["rank_none"][sel],
            adj=(d["rank_none_bias"][sel] if "rank_none_bias" in d else None),
        )

    base, base_ok = load_baseline(args.subset)
    names = sorted(runs)
    print(f"ICEWS14, subset = {args.subset}, MRR per frequency bucket "
          f"(min #train+valid interactions of the two endpoints)")
    if not base_ok:
        print("[warn] no ranks_base_*.npz: the baseline column is NaN because the "
              "all-query bucket table cannot be taken from the emerging-subset "
              "calibration files")
    header = f"{'bucket':>7} | {'n':>6} | {'baseline':>8} | " + " | ".join(f"{t:>12}" for t in names)
    print(header)
    print("-" * len(header))
    summary = {}
    for _, _, name in BUCKETS:
        rows = []
        n = None
        for t in names:
            r = runs[t]
            m = bucket_mask(r["prior"], name)
            n = int(m.sum())
            rows.append((m, r))
        line = f"{name:>7} | {n:>6} | {base.get(name, float('nan')):>8.4f} | "
        cells = []
        for m, r in rows:
            v = mrr(r["raw"][m])
            cells.append(f"{v:>12.4f}")
        print(line + " | ".join(cells))
        summary[name] = {"n": n, "baseline": base.get(name),
                         **{t: mrr(runs[t]["raw"][m]) for (m, r), t in zip(rows, names)}}

    # delta table (raw minus baseline)
    print()
    print("delta vs baseline (raw ranking)")
    header = f"{'bucket':>7} | {'n':>6} | " + " | ".join(f"{t:>12}" for t in names)
    print(header)
    print("-" * len(header))
    for _, _, name in BUCKETS:
        b = base.get(name, float("nan"))
        vals = [summary[name][t] - b for t in names]
        print(f"{name:>7} | {summary[name]['n']:>6} | " + " | ".join(f"{v:>+12.4f}" for v in vals))

    out = OUT / "ab_buckets.json"
    out.write_text(json.dumps({"subset": args.subset, "baseline": base,
                               "runs": summary}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


def bucket_mask(prior, name):
    lo, hi, _ = next(b for b in BUCKETS if b[2] == name)
    return (prior >= lo) & (prior <= hi)


if __name__ == "__main__":
    main()
