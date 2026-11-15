"""Add the `repair` block to experiments.json from the artifacts on disk.

Everything the paper's "From Reproduction to Repair" section claims is recomputed here
from the files that produced it, so the number audit can trace each decimal:

    ab_compare.json        per-run raw/all MRR for A, A2, B, Btrunc, ...
    calib_B_seed*.json     B + inference-time calibration (3 seeds)
    calib3_seed*.json      released + calibration (3 seeds)
    ranks_ab_*.npz         per-query ranks, for the frequency-bucket table
    ranks_base_seed42_*.npz

    python add_repair.py        # rewrites the "repair" key, keeps everything else
"""

import json
import statistics as st
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # repro/
REPO = ROOT / "zhaodazhuang2333-TransFIR-0ccc729"

BUCKETS = [("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-10", 4, 10),
           ("11-50", 11, 50), ("51+", 51, 10 ** 9)]
SEEDS = (42, 1, 2)


def mrr(r):
    return float(np.mean(1.0 / r.astype(np.float64)))


def r4(x):
    """4 decimals, so the paper's literal strings match the stored JSON values."""
    return None if x is None else round(float(x), 4)


def main():
    cmp = json.loads((ROOT / "ab_compare.json").read_text(encoding="utf-8"))
    base = {int(k): v for k, v in cmp["baseline"].items()}
    rows = {r["tag"]: r for r in cmp["rows"]}

    # ---- per-variant aggregates ------------------------------------------
    variants = {}
    for tag, r in rows.items():
        variants.setdefault(r["variant"], []).append(r)

    def agg(variant):
        rs = variants.get(variant, [])
        if not rs:
            return None
        paired = [r for r in rs if r["seed"] in base]
        out = {"seeds": sorted(r["seed"] for r in rs), "per_seed": {}}
        for r in rs:
            b = base.get(r["seed"])
            out["per_seed"][str(r["seed"])] = {
                "emerging": r4(r["raw"]),
                "adjusted_emerging": r4(r["adj"]),
                "all_query": r4(r["all_mrr"]),
                "baseline_emerging": (r4(b[0]) if b else None),
                "baseline_all_query": (r4(b[1]) if b else None),
                "delta_emerging": (r4(r["raw"] - b[0]) if b else None),
                "delta_all_query": (r4(r["all_mrr"] - b[1]) if b else None),
            }
        if paired:
            out["mean_emerging"] = r4(st.mean([r["raw"] for r in paired]))
            out["mean_all_query"] = r4(st.mean([r["all_mrr"] for r in paired]))
            d = [r["raw"] - base[r["seed"]][0] for r in paired]
            da = [r["all_mrr"] - base[r["seed"]][1] for r in paired]
            out["mean_delta_emerging"] = r4(st.mean(d))
            out["mean_delta_all_query"] = r4(st.mean(da))
            out["sd_delta_emerging"] = r4(st.stdev(d)) if len(d) > 1 else None
        return out

    repair = {
        "note": (
            "Algorithm-repair attempts on ICEWS14 under the raw (unfiltered) protocol. "
            "A: EMA self-bias in the loss (PATCH 11). A2: fixed training-split prior "
            "(PATCH 11b). B: blank the interaction chain of 15% of training queries "
            "(PATCH 12). Btrunc: same 15%, chain truncated to its most recent "
            "interaction (PATCH 12b), the control for 'B is just dropout'. Calibration "
            "rows fit the per-entity score bias and alpha on the VALIDATION split and "
            "apply them to cold queries only; the test set never enters either."
        ),
        "baseline_3seed": {
            "emerging": st.mean([base[s][0] for s in SEEDS]),
            "all_query": st.mean([base[s][1] for s in SEEDS]),
            "per_seed": {str(s): {"emerging": base[s][0], "all_query": base[s][1],
                                  "n_runs": base[s][2]} for s in SEEDS if s in base},
        },
        "noise": {
            "run_to_run_sd": cmp["noise_sd"],
            "three_vs_three_floor_95": 1.96 * (2 ** 0.5) * cmp["noise_sd"] / (3 ** 0.5),
        },
        "variants": {v: agg(v) for v in ("A", "A2", "B", "Btrunc")},
    }

    # ---- calibration on top of B -----------------------------------------
    calib = {"per_seed": {}}
    for s in SEEDS:
        p = ROOT / f"calib_B_seed{s}.json"
        if not p.exists():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        v = js["variants"]
        calib["per_seed"][str(s)] = {
            "alpha": js["alpha"],
            "raw_emerging": v["raw"]["emerging_raw"]["MRR"],
            "cal_emerging": v["conditional"]["emerging_raw"]["MRR"],
            "raw_all_query": v["raw"]["all_raw"]["MRR"],
            "cal_all_query": v["conditional"]["all_raw"]["MRR"],
            "delta_emerging": v["conditional"]["emerging_raw"]["MRR"] - v["raw"]["emerging_raw"]["MRR"],
        }
    if calib["per_seed"].values():
        calib["mean_raw_emerging"] = st.mean(x["raw_emerging"] for x in calib["per_seed"].values())
        calib["mean_cal_emerging"] = st.mean(x["cal_emerging"] for x in calib["per_seed"].values())
        calib["mean_delta_emerging"] = st.mean(x["delta_emerging"] for x in calib["per_seed"].values())
        calib["mean_raw_all_query"] = st.mean(x["raw_all_query"] for x in calib["per_seed"].values())
        calib["mean_cal_all_query"] = st.mean(x["cal_all_query"] for x in calib["per_seed"].values())
    repair["B_plus_calibration"] = calib
    repair["B_plus_calibration"]["delta_vs_table_baseline"] = r4(
        calib.get("mean_cal_emerging", 0) - repair["baseline_3seed"]["emerging"])
    repair["B_plus_calibration"]["delta_all_vs_table_baseline"] = r4(
        calib.get("mean_cal_all_query", 0) - repair["baseline_3seed"]["all_query"])

    # ---- released + calibration (stage-24 evaluator) ----------------------
    rc = {"per_seed": {}}
    for s in SEEDS:
        p = ROOT / f"calib3_seed{s}.json"
        if not p.exists():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        v = js["variants"]
        rc["per_seed"][str(s)] = {
            "alpha": js["alpha"],
            "raw_emerging": v["raw"]["emerging_raw"]["MRR"],
            "cal_emerging": v["conditional"]["emerging_raw"]["MRR"],
            "raw_all_query": v["raw"]["all_raw"]["MRR"],
            "cal_all_query": v["conditional"]["all_raw"]["MRR"],
        }
    if rc["per_seed"].values():
        for k in ("raw_emerging", "cal_emerging", "raw_all_query", "cal_all_query"):
            rc["mean_" + k] = st.mean(x[k] for x in rc["per_seed"].values())
        rc["mean_delta_emerging"] = rc["mean_cal_emerging"] - rc["mean_raw_emerging"]
    repair["released_plus_calibration"] = rc
    repair["released_plus_calibration"]["delta_vs_table_baseline"] = r4(
        rc.get("mean_cal_emerging", 0) - repair["baseline_3seed"]["emerging"])
    repair["released_plus_calibration"]["delta_all_vs_table_baseline"] = r4(
        rc.get("mean_cal_all_query", 0) - repair["baseline_3seed"]["all_query"])
    # the two evaluators disagree slightly on the raw ranking (tie handling); the paper
    # quotes the size of that offset so the two sets of rows cannot be conflated
    repair["released_plus_calibration"]["raw_reference_offset"] = r4(
        rc.get("mean_raw_emerging", 0) - repair["baseline_3seed"]["emerging"])

    # ---- frequency buckets (full query set) ------------------------------
    bs = [np.load(ROOT / f"ranks_base_seed42_{t}.npz") for t in ("rep1", "rep2")]
    br = [np.load(ROOT / f"ranks_ab_vB_seed{s}.npz") for s in SEEDS]
    buckets = {}
    for name, lo, hi in BUCKETS:
        def sel(d):
            return (d["prior_min"] >= lo) & (d["prior_min"] <= hi)
        m = sel(bs[0])
        base_vals = [mrr(d["rank_none"][sel(d)]) for d in bs]
        b_vals = [mrr(d["rank_none"][sel(d)]) for d in br]
        buckets[name] = {
            "n_queries": int(m.sum()),
            "baseline": r4(st.mean(base_vals)),
            "baseline_run_spread": r4(abs(base_vals[0] - base_vals[1])),
            # |difference| / sqrt(2) estimates the per-run sd of this bucket
            "baseline_run_sd_estimate": r4(abs(base_vals[0] - base_vals[1]) / 2 ** 0.5),
            "B_mean": r4(st.mean(b_vals)),
            "delta": r4(st.mean(b_vals) - st.mean(base_vals)),
        }
    spreads = [v["baseline_run_sd_estimate"] for k, v in buckets.items() if k != "0"]
    repair["buckets_full_query"] = buckets
    repair["buckets_full_query_note"] = {
        "bucket0_run_sd_estimate": buckets["0"]["baseline_run_sd_estimate"],
        "other_buckets_run_sd_min": min(spreads),
        "other_buckets_run_sd_max": max(spreads),
        "only_bucket0_clearly_exceeds_its_own_noise":
            buckets["0"]["delta"] > 2 * buckets["0"]["baseline_run_sd_estimate"],
    }
    repair["buckets_full_query"] = buckets

    path = HERE / "experiments.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["repair"] = repair
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"wrote {path} with a 'repair' block")
    print(f"  baseline 3seed: emerging {repair['baseline_3seed']['emerging']:.4f} "
          f"all {repair['baseline_3seed']['all_query']:.4f}")
    for v, a in repair["variants"].items():
        if a and "mean_delta_emerging" in a:
            print(f"  {v:7s} n={len(a['seeds'])} emerging {a['mean_emerging']:.4f} "
                  f"({a['mean_delta_emerging']:+.4f})  all {a['mean_all_query']:.4f} "
                  f"({a['mean_delta_all_query']:+.4f})")
    if "mean_cal_emerging" in calib:
        print(f"  B+cal          emerging {calib['mean_cal_emerging']:.4f} "
              f"(cal step {calib['mean_delta_emerging']:+.4f})  all {calib['mean_cal_all_query']:.4f}")
    if "mean_cal_emerging" in rc:
        print(f"  released+cal   emerging {rc['mean_cal_emerging']:.4f} "
              f"(cal step {rc['mean_delta_emerging']:+.4f})  all {rc['mean_cal_all_query']:.4f}")


if __name__ == "__main__":
    main()
