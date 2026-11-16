"""Name-blind ablation on the released configuration (three checkpoints).

The premise of the "the model only needs names to be meaningful" reading is testable
directly: zero the frozen BERT entity table (`--ablate text`) and see how much MRR
survives.  Earlier runs of this existed but on a pre-fix checkpoint, so the numbers were
not citable.  Here it is re-run on three released-configuration checkpoints, with
per-query ranks and tie counts dumped so both ranking conventions can be computed.

  text  x 3 seeds   the measurement we want to cite
  chain x 1 seed    sanity: the interaction chain is the main channel
  both  x 1 seed    degenerate control -- with everything zeroed every candidate ties,
                    which exposes how much the optimistic tie convention inflates MRR

    python ablate_released.py
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent

RUNS = [
    ("s42rep1", 42, "2026-11-07_01-20-48_ICEWS14_s30_L30_d768_l3_c50", ("text", "chain", "both")),
    ("s3", 3, "2026-11-07_04-04-52_ICEWS14_s30_L30_d768_l3_c50", ("text",)),
    ("s4", 4, "2026-11-07_05-20-02_ICEWS14_s30_L30_d768_l3_c50", ("text",)),
]
HP = dict(dataset="ICEWS14", split_ratio=30, max_length=30,
          hidden_dim=768, num_layers=3, num_code=50)


def main():
    results = {}
    for tag, seed, run_dir, modes in RUNS:
        d = HERE / "results" / run_dir
        models = sorted(d.glob("model_*.pth"))
        if not models:
            print(f"[skip] {tag}: no checkpoint")
            continue
        model = models[-1]
        emb = model.parent / model.name.replace("model_", "embedding_", 1)
        for mode in modes:
            out = OUT / f"eval_abl_{tag}_{mode}.json"
            dump = OUT / f"ranks_abl_{tag}_{mode}.npz"
            cmd = [sys.executable, "eval_filtered.py",
                   "--dataset", HP["dataset"], "--split_ratio", str(HP["split_ratio"]),
                   "--max_length", str(HP["max_length"]), "--hidden_dim", str(HP["hidden_dim"]),
                   "--num_layers", str(HP["num_layers"]), "--num_code", str(HP["num_code"]),
                   "--seed", str(seed),
                   "--ckpt_model", str(model), "--ckpt_embedding", str(emb),
                   "--out", str(out), "--dump_ranks", str(dump),
                   "--ablate", mode]
            print(f"[eval] {tag} ablate={mode} -> {out.name}", flush=True)
            if subprocess.run(cmd, cwd=str(HERE)).returncode != 0:
                print(f"[eval] {tag}/{mode} FAILED")
                continue
            js = json.loads(out.read_text(encoding="utf-8"))
            results[f"{tag}_{mode}"] = {
                "emerging": js["protocols"]["none"]["emerging"]["MRR"],
                "all": js["protocols"]["none"]["all"]["MRR"],
                "ties": js.get("ties"),
            }
    (OUT / "ablate_released.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nwrote", OUT / "ablate_released.json")


if __name__ == "__main__":
    main()
