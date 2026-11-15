"""Apply the F6 calibration to the B checkpoints: training-time + inference-time.

B changes the model (+0.0224 all-query over 3 seeds, +0.0090 emerging) and the F6
calibration removes a residual per-entity score bias at inference with zero cost on
warm queries.  They are orthogonal, so the combination is the interesting method:

    train  : blank the interaction chain of 15% of queries (PATCH 12)
    infer  : subtract alpha * centred validation bias on cold queries only

alpha and the bias are fitted on the validation split by hubness_calib.py; the test
set never enters either.

    python calib_on_b.py
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent

HPARAMS = dict(dataset="ICEWS14", split_ratio=30, max_length=30,
               hidden_dim=768, num_layers=3, num_code=50)
SEEDS = (42, 1, 2)


def main():
    manifest = json.loads((OUT / "ab_manifest_B.json").read_text(encoding="utf-8-sig"))
    if isinstance(manifest, dict):
        manifest = [manifest]
    by_seed = {int(r["seed"]): r for r in manifest}

    for seed in SEEDS:
        rec = by_seed.get(seed)
        if rec is None:
            print(f"[skip] seed {seed}: not in manifest")
            continue
        run_dir = HERE / "results" / rec["dir"]
        models = sorted(run_dir.glob("model_*.pth"))
        if not models:
            print(f"[skip] seed {seed}: no checkpoint")
            continue
        model = models[-1]
        emb = model.parent / model.name.replace("model_", "embedding_", 1)
        out = OUT / f"calib_B_seed{seed}.json"
        cmd = [sys.executable, "hubness_calib.py",
               "--dataset", HPARAMS["dataset"],
               "--split_ratio", str(HPARAMS["split_ratio"]),
               "--max_length", str(HPARAMS["max_length"]),
               "--hidden_dim", str(HPARAMS["hidden_dim"]),
               "--num_layers", str(HPARAMS["num_layers"]),
               "--num_code", str(HPARAMS["num_code"]),
               "--seed", str(seed),
               "--ckpt_model", str(model),
               "--ckpt_embedding", str(emb),
               "--out", str(out)]
        print(f"[calib] B seed {seed} -> {out.name}")
        r = subprocess.run(cmd, cwd=str(HERE))
        if r.returncode != 0:
            print(f"[calib] seed {seed} FAILED")

    rows = []
    for seed in SEEDS:
        p = OUT / f"calib_B_seed{seed}.json"
        if not p.exists():
            continue
        js = json.loads(p.read_text(encoding="utf-8"))
        v = js["variants"]
        rows.append((seed, js["alpha"],
                     v["raw"]["emerging_raw"]["MRR"], v["raw"]["all_raw"]["MRR"],
                     v["conditional"]["emerging_raw"]["MRR"],
                     v["conditional"]["all_raw"]["MRR"]))
    if not rows:
        return
    print()
    print(f"{'seed':>5} | {'alpha':>5} | {'B raw eme':>9} | {'B+cal eme':>9} | "
          f"{'delta':>7} | {'B raw all':>9} | {'B+cal all':>9}")
    print("-" * 74)
    for seed, a, re_, ra, ce, ca in rows:
        print(f"{seed:>5} | {a:>5} | {re_:>9.4f} | {ce:>9.4f} | {ce - re_:>+7.4f} | "
              f"{ra:>9.4f} | {ca:>9.4f}")
    n = len(rows)
    em = sum(r[4] - r[2] for r in rows) / n
    print(f"\nmean emerging gain from calibration on top of B: {em:+.4f}")
    print(f"mean all-query: B {sum(r[3] for r in rows)/n:.4f} -> "
          f"B+cal {sum(r[5] for r in rows)/n:.4f}")


if __name__ == "__main__":
    main()
