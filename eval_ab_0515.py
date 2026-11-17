"""Evaluate the B (cold-blanking) runs on ICEWS05-15 and compare them with the
released baseline, seed by seed.

Why this exists
---------------
The seed-42 transfer result (emerging +0.0042, all-query +0.0193) is a single
point.  A single run cannot separate a real effect from seed scatter on this
dataset, so this script evaluates whatever the manifest lists and prints a paired
per-seed table, then the mean delta with its spread.

Baselines come from ``../eval_0515_seed<N>_released.json`` -- the released
architecture reruns (emerging 0.2125 / 0.2199 / 0.2193 for seeds 42 / 1 / 2,
mean 0.2172, which is the number quoted in the paper).  Do **not** pair against
``eval_0515_seed<N>.json``: those are the earlier PATCH-7 (learnable decay)
checkpoints, a different model.

Usage
-----
    python eval_ab_0515.py --dry-run          # show what would be evaluated
    python eval_ab_0515.py                    # eval missing seeds, then tabulate
    python eval_ab_0515.py --aggregate-only   # reuse existing eval files
"""

import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent

# ICEWS05-15 released hyper-parameters
HP = dict(dataset="ICEWS05-15", split_ratio=30, max_length=10,
          hidden_dim=1024, num_layers=3, num_code=30)

VARIANT = "B"
SUBSET = "emerging"
PROTOS = ["none", "same", "all", "ts"]

# Measured floors from the ICEWS14 study, reused here as reference scales only.
FLOOR_1V1 = 0.0103     # paired single-vs-single, 95%
FLOOR_3V3 = 0.0059     # paired 3-seed-vs-3-seed, 95%
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def load_manifest():
    path = OUT / f"ab_manifest_0515_{VARIANT}.json"
    if not path.exists():
        sys.exit(f"no manifest at {path}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, list) else [data]


def find_ckpt(run_dir):
    model = sorted(run_dir.glob("model_*.pth"))
    if not model:
        return None, None
    m = model[-1]
    emb = m.parent / m.name.replace("model_", "embedding_", 1)
    return m, (emb if emb.exists() else None)


def eval_path(seed):
    return OUT / f"eval_ab_0515_{VARIANT}_seed{seed}.json"


def run_eval(seed, model, emb):
    out = eval_path(seed)
    cmd = [sys.executable, "eval_filtered.py",
           "--dataset", HP["dataset"],
           "--split_ratio", str(HP["split_ratio"]),
           "--max_length", str(HP["max_length"]),
           "--hidden_dim", str(HP["hidden_dim"]),
           "--num_layers", str(HP["num_layers"]),
           "--num_code", str(HP["num_code"]),
           "--seed", str(seed),
           "--ckpt_model", str(model),
           "--ckpt_embedding", str(emb),
           "--out", str(out),
           "--dump_ranks", str(OUT / f"ranks_ab_0515_{VARIANT}_seed{seed}.npz")]
    print(f"[eval] seed {seed} -> {out.name}")
    print("       " + " ".join(cmd[1:]))
    res = subprocess.run(cmd, cwd=str(HERE))
    if res.returncode != 0:
        print(f"[eval] seed {seed} FAILED (exit {res.returncode})")
        return None
    return out


def block(js, proto):
    return js.get("protocols", {}).get(proto, {}).get(SUBSET)


def baseline(seed):
    """Released-configuration baseline for this seed, or None."""
    p = OUT / f"eval_0515_seed{seed}_released.json"
    if not p.exists():
        return None
    js = json.loads(p.read_text(encoding="utf-8"))
    b = block(js, "none")
    if not b:
        return None
    return dict(emerging=b["MRR"], all=js["protocols"]["none"]["all"]["MRR"],
                h1=b["H@1"], h10=b["H@10"], n=b.get("n"))


def fmt(x, nd=4):
    return "  -   " if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    args = ap.parse_args()

    ckpts = {}
    for rec in load_manifest():
        seed = int(rec["seed"])
        if args.seeds and seed not in args.seeds:
            continue
        if rec.get("exit") != 0 or not rec.get("dir"):
            print(f"[skip] {rec['tag']}: exit={rec.get('exit')} dir={rec.get('dir')}")
            continue
        run_dir = HERE / "results" / rec["dir"]
        model, emb = find_ckpt(run_dir)
        if model is None or emb is None:
            print(f"[skip] {rec['tag']}: no checkpoint in {run_dir}")
            continue
        ckpts[seed] = dict(tag=rec["tag"], model=model, emb=emb,
                           dir=rec["dir"], minutes=rec.get("minutes"))

    if not ckpts:
        sys.exit("no finished IC05-15 B run found")

    print(f"{'seed':>5} | {'min':>6} | {'eval':>8} | run directory")
    print("-" * 96)
    for seed in sorted(ckpts):
        c = ckpts[seed]
        have = "cached" if eval_path(seed).exists() else ("dry" if args.dry_run else "run")
        mins = f"{c['minutes']:.0f}" if c.get("minutes") else "-"
        print(f"{seed:>5} | {mins:>6} | {have:>8} | {c['dir']}")

    if not args.aggregate_only:
        for seed in sorted(ckpts):
            if eval_path(seed).exists():
                continue
            if args.dry_run:
                print(f"[dry] would evaluate seed {seed}: {ckpts[seed]['model'].name}")
                continue
            run_eval(seed, ckpts[seed]["model"], ckpts[seed]["emb"])

    rows = []
    for seed in sorted(ckpts):
        p = eval_path(seed)
        b = baseline(seed)
        if not p.exists() or b is None:
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        raw = block(js, "none")
        if not raw:
            continue
        rows.append(dict(seed=seed, tag=ckpts[seed]["tag"],
                         emerging=raw["MRR"], all=js["protocols"]["none"]["all"]["MRR"],
                         h1=raw["H@1"], h10=raw["H@10"], n=raw.get("n"),
                         base_emerging=b["emerging"], base_all=b["all"]))

    if not rows:
        sys.exit("no evaluation results available")

    print()
    print(f"ICEWS05-15  emerging subset (n = {rows[0]['n']})   protocol = raw ranking")
    print(f"{'seed':>5} | {'base eme':>8} | {'B eme':>8} | {'d eme':>7} | "
          f"{'base all':>8} | {'B all':>8} | {'d all':>7}")
    print("-" * 76)
    d_eme = [r["emerging"] - r["base_emerging"] for r in rows]
    d_all = [r["all"] - r["base_all"] for r in rows]
    for r in rows:
        print(f"{r['seed']:>5} | {r['base_emerging']:>8.4f} | {r['emerging']:>8.4f} | "
              f"{r['emerging'] - r['base_emerging']:>+7.4f} | "
              f"{r['base_all']:>8.4f} | {r['all']:>8.4f} | "
              f"{r['all'] - r['base_all']:>+7.4f}")

    n = len(rows)
    m_eme, m_all = st.mean(d_eme), st.mean(d_all)
    sd_eme = st.stdev(d_eme) if n > 1 else 0.0
    sd_all = st.stdev(d_all) if n > 1 else 0.0
    half = T975.get(n - 1, 1.96) * sd_eme / (n ** 0.5) if n > 1 else float("nan")

    print("-" * 76)
    print(f"{'mean':>5} | {st.mean([r['base_emerging'] for r in rows]):>8.4f} | "
          f"{st.mean([r['emerging'] for r in rows]):>8.4f} | {m_eme:>+7.4f} | "
          f"{st.mean([r['base_all'] for r in rows]):>8.4f} | "
          f"{st.mean([r['all'] for r in rows]):>8.4f} | {m_all:>+7.4f}")
    print(f"\nemerging delta {m_eme:+.4f}  (sd {sd_eme:.4f} over {n} seed{'s' if n > 1 else ''}, "
          f"95% CI +-{half:.4f})" if n > 1 else
          f"\nemerging delta {m_eme:+.4f}  (single seed, 1v1 floor +-{FLOOR_1V1:.4f})")
    print(f"all-query delta {m_all:+.4f}  (sd {sd_all:.4f} over {n} seed{'s' if n > 1 else ''})")
    if n > 1:
        print(f"reference floors: 3v3 +-{FLOOR_3V3:.4f}, 1v1 +-{FLOOR_1V1:.4f}")
        print(f"verdict emerging: "
              f"{'clears the 3v3 floor' if abs(m_eme) > FLOOR_3V3 else 'inside the 3v3 floor'}"
              f"; {'CI excludes 0' if abs(m_eme) > half else 'CI includes 0'}")
        print(f"verdict all-query: "
              f"{'clears the 3v3 floor' if abs(m_all) > FLOOR_3V3 else 'inside the 3v3 floor'}")

    if args.dry_run:
        print("\n[dry] no summary written")
        return

    out = OUT / f"eval_ab_0515_{VARIANT}_summary.json"
    out.write_text(json.dumps(dict(
        dataset=HP["dataset"], variant=VARIANT, subset=SUBSET, protocol="none",
        seeds=[r["seed"] for r in rows],
        per_seed=rows,
        delta_emerging=m_eme, sd_emerging=sd_eme, ci95_emerging=half,
        delta_all=m_all, sd_all=sd_all,
        floors=dict(one_vs_one=FLOOR_1V1, three_vs_three=FLOOR_3V3),
    ), indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
