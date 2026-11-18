"""What range can the released pipeline actually produce on ICEWS14?

F1 currently ends with "we cannot say why".  trajectory_all.json holds per-epoch
(valid, test) emerging MRR for six released-configuration runs, all under the raw
protocol, so it bounds the reachable set:

    best-valid selection : the number main.py would report (valid = full valid MRR,
                           which is *not* exactly main.py's emerging-valid rule)
    oracle               : max test MRR over epochs, i.e. an upper bound for any
                           epoch-selection rule

Usage: python f1_reachable.py      -> ../f1_reachable.json
"""

import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = 0.1687          # TransFIR, Table 1 (raw protocol, emerging subset)
OURS_7RUN = (0.1594, 0.0034, 7)


def main():
    runs = json.loads((ROOT / "trajectory_all.json").read_text(encoding="utf-8"))
    sel = [r["test_at_best_valid"] for r in runs]
    orc = [r["oracle_test"] for r in runs]

    out = {
        "note": ("Reachable range of the released configuration on ICEWS14, raw protocol, "
                 "from the per-epoch trajectories of six runs. 'selected' is the test MRR at "
                 "the epoch with the best full-validation MRR; 'oracle' is the best test MRR "
                 "over all epochs, an upper bound for any epoch-selection rule."),
        "n_runs": len(runs),
        "paper": PAPER,
        "seven_run_mean": {"mrr": OURS_7RUN[0], "sd": OURS_7RUN[1], "n": OURS_7RUN[2]},
        "selected": {
            "min": round(min(sel), 4), "max": round(max(sel), 4),
            "mean": round(st.mean(sel), 4), "sd": round(st.stdev(sel), 4),
            "paper_minus_mean_sd": round((PAPER - st.mean(sel)) / st.stdev(sel), 1),
            "gap_over_range": round((OURS_7RUN[0] - PAPER) / (max(sel) - min(sel)), 3),
        },
        "oracle": {
            "min": round(min(orc), 4), "max": round(max(orc), 4),
            "mean": round(st.mean(orc), 4), "sd": round(st.stdev(orc), 4),
            "paper_minus_mean_sd": round((PAPER - st.mean(orc)) / st.stdev(orc), 1),
            "runs_reaching_paper": sum(1 for x in orc if x >= PAPER),
        },
        "per_run": [{"selected": r["test_at_best_valid"], "oracle": r["oracle_test"],
                     "valid_at_best": r["valid_at_best_valid"],
                     "cost_of_selection": r["cost_of_selection"]} for r in runs],
    }
    p = ROOT / "f1_reachable.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"runs: {out['n_runs']}   paper: {PAPER}")
    print(f"selected : {out['selected']['min']:.4f} - {out['selected']['max']:.4f} "
          f"(mean {out['selected']['mean']:.4f}, sd {out['selected']['sd']:.4f})")
    print(f"oracle   : {out['oracle']['min']:.4f} - {out['oracle']['max']:.4f} "
          f"(mean {out['oracle']['mean']:.4f}, sd {out['oracle']['sd']:.4f})")
    print(f"paper is {out['oracle']['paper_minus_mean_sd']} sd above the oracle mean; "
          f"{out['oracle']['runs_reaching_paper']} of {out['n_runs']} runs reach it")
    print(f"7-run gap / observed span = {out['selected']['gap_over_range']}")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
