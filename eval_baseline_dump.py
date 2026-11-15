"""Dump per-query ranks + frequency buckets for the BASELINE checkpoints.

Needed only by ab_buckets.py --subset all: the all-query bucket table must compare
B against a baseline measured on the same 57,200 queries, and the calibration files
(calib3_*.json) only contain the emerging subset.

The two seed-42 released-configuration reruns are used, because that is the same
pair the seed-42 baseline MRR in ab_compare.py averages.

    python eval_baseline_dump.py            # writes ../ranks_base_seed42_rep{1,2}.npz
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent

HPARAMS = dict(dataset="ICEWS14", split_ratio=30, max_length=30,
               hidden_dim=768, num_layers=3, num_code=50)

TAGS = ("seed42_rep1", "seed42_rep2")


def main():
    manifest = json.loads((OUT / "ice14_rerun_manifest.json").read_text(encoding="utf-8-sig"))
    by_tag = {r["tag"]: r for r in manifest}
    for tag in TAGS:
        rec = by_tag.get(tag)
        if rec is None:
            print(f"[skip] {tag}: not in manifest")
            continue
        run_dir = HERE / "results" / rec["dir"]
        models = sorted(run_dir.glob("model_*.pth"))
        if not models:
            print(f"[skip] {tag}: no checkpoint")
            continue
        model = models[-1]
        emb = model.parent / model.name.replace("model_", "embedding_", 1)
        dump = OUT / f"ranks_base_{tag}.npz"
        cmd = [sys.executable, "eval_filtered.py",
               "--dataset", HPARAMS["dataset"],
               "--split_ratio", str(HPARAMS["split_ratio"]),
               "--max_length", str(HPARAMS["max_length"]),
               "--hidden_dim", str(HPARAMS["hidden_dim"]),
               "--num_layers", str(HPARAMS["num_layers"]),
               "--num_code", str(HPARAMS["num_code"]),
               "--seed", str(rec["seed"]),
               "--ckpt_model", str(model),
               "--ckpt_embedding", str(emb),
               "--out", str(OUT / f"eval_base_{tag}.json"),
               "--dump_ranks", str(dump)]
        print(f"[eval] {tag} -> {dump.name}")
        if subprocess.run(cmd, cwd=str(HERE)).returncode != 0:
            print(f"[eval] {tag} FAILED")


if __name__ == "__main__":
    main()
