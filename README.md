# Reproducing TransFIR: an unexplained 4% gap and the cost of evaluation protocol choices

[![DOI](https://img.shields.io/badge/citation-CITATION.cff-blue)](CITATION.cff)

Reproduction artifact for **TransFIR** — *Inductive Reasoning for Temporal Knowledge Graphs with
Emerging Entities* (ICLR 2026, arXiv:2604.10164), repository
[`zhaodazhuang2333/TransFIR`](https://github.com/zhaodazhuang2333/TransFIR) @ `0ccc729`.

Canonical copy: <https://github.com/YouQiz/transfir-reproduction> (version 0.4.0).

This artifact contains (i) a filtered evaluator for TransFIR, (ii) the minimal patches required to
reproduce the published number, (iii) per-query ranks, slice analysis, (iv) four training-time repair
variants with the control that withdrew one of our own claims, and (v) the paper draft written from
these results.

---

## Headline result

Emerging-entity MRR, 5:2:3 split, one evaluator, every run we have:

| Dataset | paper (Table 1) | released code (raw) | full-graph filtered | runs |
|---|---|---|---|---|
| ICEWS14 | 0.1687 | **0.1594 ± 0.0034** | 0.1651 ± 0.0038 | 7 (5 seeds) |
| ICEWS05-15 | 0.2204 | **0.2172 ± 0.0041** | 0.2302 ± 0.0043 | 3 seeds |

On ICEWS14 the released code lands 0.0093 (2.7 sd, 5.5%) below the paper; on ICEWS05-15 it lands
within 0.8 sd. The two datasets are **not reconciled by any protocol**: full-graph filtering closes
ICEWS14 to within 1.0 sd but overshoots ICEWS05-15 by 0.0098.

The pipeline is **not bit-reproducible at a fixed seed**. Three runs of seed 42 give 0.1635, 0.1616 and
0.1564 (sd 0.0037); four *different* seeds, one run each, spread just as widely (0.0035); all seven
runs give 0.0034. The two components are the same size, so a single run carries about ±0.004 whatever
seed it uses. An earlier three-seed estimate of 0.1626 ± 0.0023 was a draw from the upper part of that
distribution — which is why this artifact reports seven runs.

That measurement also sets the noise floor for any intervention: one run against one run needs about
0.009 to be convincing at 95%, three against three about 0.008, five against five about 0.005.

A third party reusing the same backbone reports **0.1763** on ICEWS14 (AdaTKG, arXiv 2605.07121),
4.5% above the original paper and five standard deviations above our mean, while agreeing with us to
0.0005 on ICEWS05-15. Three published numbers for one configuration span 0.159 to 0.176. We rule out
the split, the model, the ranking function and the hyperparameters; we cannot explain it.

The released code contains a complete `get_rank_filter` implementation that is **never called**;
`main.py` uses `get_rank`, i.e. unfiltered ranking. A reader reproducing from scratch therefore sees a
shortfall on the headline metric and may wrongly attribute it to their environment.

![reproduction](paper/fig1_reproduction.png)

---

## One confirmed defect and one unexplained gap

**D1 — evaluation is unfiltered.** `utils.get_rank_filter` is dead code. Even if wired in it
filters only within the current batch (not the whole graph) and costs O(num_entities) Python
iterations per query. This artifact ships a correct implementation (`eval_filtered.py`) that
reports three protocols: `none` (released), `same` (same-timestep filter), `all` (full-graph
filter).

**D2 — four attributes are never trained and never saved.** In `model.py`:

```python
self.relation_embedding = nn.Parameter(torch.Tensor(num_rel, relation_dim)).to(device)
```

`nn.Parameter(...).to(device)` returns a plain `Tensor`, so the attribute is excluded from
`model.parameters()` and from `state_dict()`. It is never optimised, never saved, and standalone
evaluation silently uses a different xavier initialisation, so a checkpoint cannot reproduce its own
reported metrics unless the evaluator reconstructs the same RNG stream
(`set_random_seed(seed) → get_init_embedding → MyModel`).

**Fixing D2 does not help accuracy — we measured it.** With the four attributes registered
(`TRANSFIR_REGISTER=1`, 152 → 156 state-dict keys) all three seeds get slightly worse
(0.1635 → 0.1533, 0.1598 → 0.1583, 0.1630 → 0.1607; mean −0.0047). The defect costs
*reproducibility*, not performance, and it is inherited verbatim by AdaTKG (its `model.py` lines
711/712/713/720, used at line 808). Report it as an integrity bug, not as a performance bug.

Both are documented with evidence in `paper/draft.md` §3.

---

## Layout

```
release/
├── eval_filtered.py        # 3 ranking protocols + inference-time ablation + rank dump
├── slice_analysis.py       # MRR by entity/relation frequency, recency, emerging status
├── collect_results.py      # turns results/*.json into experiments.json (single source of truth)
├── audit_numbers.py        # checks every decimal in the paper against experiments.json
├── experiments.json        # every number used in the paper
├── results/                # raw per-run evaluation outputs
├── audit/                  # static audit of 26 released TKG codebases
├── figures/make_figures.py # regenerates the three paper figures from experiments.json
├── patches/transfir_fixes.patch
├── paper/                  # main.tex + draft.md + figures (PNG for preview, PDF for LaTeX)
├── LICENSE                 # MIT (scripts only; base repo retains its own terms)
└── CITATION.cff
```

### Protocol audit

`audit/scan2.py` downloads 26 open-source TKG reasoning repositories and scans them for
filtered-ranking idioms and tie handling. Result: **20/26 filter, but only 2/26 handle ties
explicitly**, and several ship filter helpers that are never called (TransFIR) or incorrect
(RE-GCN/CEN). Per-repository classification in `audit/audit_results.json`.

### Building the paper

`paper/main.tex` is the submittable source (article class, `booktabs` tables,
`\includegraphics` on the PDF figures). Build it with:

```bash
cd paper && pdflatex main.tex && pdflatex main.tex     # or: latexmk -pdf main.tex
```

or upload the `paper/` folder to Overleaf. `python paper/check_tex.py` runs static checks
(environment balance, dangling refs, missing graphics, unescaped characters in `\code{}`).

> The PDF has **not** been compiled in this environment: no TeX distribution is installed and the
> Tectonic bundle mirror is unreachable from here. Static checks pass; a first compile may still
> surface cosmetic overfull boxes.

### Number audit

`python audit_numbers.py` cross-checks the manuscript against the data:

```
numbers in paper: 87
traceable to experiments.json: 58
whitelisted constants: 29      # paper-reported values and derived differences
UNMATCHED: 0
```

Run it after any edit to the draft.

---

## Quickstart

### 1. Environment

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

`torch >= 2.7` with CUDA 12.8 is required for Blackwell (sm_120) GPUs.

### 2. Base repository

```bash
git clone https://github.com/zhaodazhuang2333/TransFIR
cd TransFIR && git checkout 0ccc729
git apply ../release/patches/transfir_fixes.patch      # D1/D2-related training fixes
cp ../release/eval_filtered.py ../release/slice_analysis.py .
```

### 3. Data and text embeddings (datasets ship with the repository)

```bash
python data_process.py --dataset ICEWS14 --T 14
python word_embedding.py --dataset ICEWS14 --bert_model_path bert-base-uncased
```

### 4. Train (RTX 5060 Laptop, 8 GB: ~2.5 min/epoch, peak 4.1 GB)

```bash
python main.py --dataset ICEWS14 --max_length 30 --num_layers 3 \
               --hidden_dim 768 --num_code 50 --epochs 200 --seed 42 --split_ratio 30
```

### 5. Filtered evaluation (no retraining)

```bash
python eval_filtered.py --seed 42 --split_ratio 30 \
    --ckpt_model  results/<run>/model_ICEWS14_s30_L30_d768_l3_c50_seed_42.pth \
    --ckpt_embedding results/<run>/embedding_ICEWS14_s30_L30_d768_l3_c50_seed_42.pth \
    --out out.json --dump_ranks ranks.npz
```

`--ablate {chain,text,both}` performs inference-time modality ablation.

### 6. Slice analysis and figures

```bash
python slice_analysis.py --npz ranks.npz --out slice.json
python collect_results.py                # results/*.json -> experiments.json
python figures/make_figures.py           # -> paper/fig{1,2,3}_*.{png,pdf}
```

---

## Reproducing each table

| Table | Command |
|---|---|
| §3 headline (7 + 3 runs, 3 protocols) | `eval_filtered.py` on every checkpoint; `paper_tables.py` for the table |
| §3 protocol breakdown | seed 42, protocols `none` / `same` / `all` |
| §4 temporal splits | `--split_ratio {10,30,50,70}` then `eval_filtered.py` |
| §5 slices | `eval_filtered.py --dump_ranks` then `slice_analysis.py` |
| §3 F5 negative result | apply `time_decay_gamma` patch (see draft §3 F5) and retrain |

---

## Patch contents

`patches/transfir_fixes.patch` (verified to apply cleanly to `0ccc729`):

| # | File | Change | Changes numbers? |
|---|---|---|---|
| 1 | `model.py` | comment out `torch.autograd.set_detect_anomaly(True)` | no (3–5× speedup) |
| 2 | `model.py` | `not_query_entity` python loop → boolean mask | no (equivalent set difference) |
| 3 | `main.py` | shorten result directory names | no (Windows MAX_PATH) |
| 4 | `main.py` | dump `metrics.json` at end of run | no |
| 5 | `model.py` | gate `VectorQuantizerEMA` update on `self.training` | no (class is unused) |
| 6 | `eval_filtered.py` | reconstruct RNG stream before model init | **yes** (D2) |
| 7 | `model.py`, `main.py` | optional staleness decay (`time_decay_gamma`) | yes — the negative result |

Patches 1–2 reduce epoch time from 579 s to ~120 s on ICEWS14.

---

## Caveats

- ICEWS14 (seven runs) and ICEWS05-15 (three seeds) are reproduced. ICEWS18 was measured at 7,882 / 8,151 MiB
  peak VRAM and ~25 min per epoch, which is impractical here.
- Temporal-split and ablation experiments use a single seed; the two dataset reproductions and the
  protocol comparison use three.
- Published baselines (RE-GCN, TiPNN) could not be re-run: both require DGL, and DGL's graphbolt
  binary is compiled per PyTorch version (up to ~2.3), while sm_120 requires PyTorch ≥ 2.7.
- The emerging-entity count in Table 23 (1,301) cannot be regenerated by any split configuration we
  tried (1,040 / 1,839); the definition appears under-specified.

---

## Attribution

The base repository is by the TransFIR authors. This artifact adds the filtered evaluator, the
slice analysis, the patches, and the analysis. Please cite the original paper if you use the model;
cite this artifact only for the reproduction findings.

## License

Scripts in this artifact: MIT. The base repository retains its own license (none declared upstream).




## Repairing the model, not just measuring it

The paper now also asks whether the emerging-entity error can be reduced by changing the model. Three
attempts, all on ICEWS14 under the raw protocol, all released as patches:

| variant | change | emerging | all-query (57,200) | verdict |
|---|---|---|---|---|
| A | per-entity EMA bias subtracted inside the loss | 0.0922 | 0.2981 | diverges: a lagged self-reference is positive feedback |
| A2 | fixed training-split prior on the logits | 0.1759 | 0.3179 | dominated by applying the correction only to cold queries at inference |
| B | blank the interaction chain of 15% of training queries | 0.1701 | 0.3627 | +0.0224 over 3 seeds on the full ranking |
| Btrunc | same 15%, chain cut to its most recent interaction | 0.1673 | 0.3559 | the control: recovers most of B |
| B + calibration | B, then the validation-fitted bias correction on cold queries | **0.1846** | **0.3634** | best on both axes |

Released configuration for reference: 0.1611 emerging, 0.3403 all-query (three seeds).

The honest scope of the claim. The full-ranking gain is solid (four times the three-versus-three
noise floor, every seed positive); the emerging gain is +0.0090, only 1.5 times that floor. The
truncation control, run at three seeds, gains +0.0062 on emerging and +0.0156 on the full ranking:
the difference from blanking (+0.0028 and +0.0068) is inside the noise, and truncation is the
*more consistent* arm across seeds. So the mechanism is a training-time reduction of chain
information, not the cold-start simulation we originally proposed — that reading is withdrawn in the
paper. Full-query MRR moves up in all six frequency buckets, but only the zero-history bucket clears
bucket-level noise.

**It does not transfer to ICEWS05-15.** Three paired seeds on the dataset where the reproduction
succeeds put both axes inside the same floor: emerging +0.0030 (sd 0.0013, paired t = 4.0, p ≈ 0.06)
and full ranking +0.0082 (sd 0.0098, 95% interval ±0.024). The earlier single-seed reading of +0.0193
on the full ranking was one seed whose released baseline was the lowest of the three (0.4395 against
0.4798 and 0.4692), and B's own three full-ranking scores spread over 0.022 — more than the effect.
The repair is therefore reported as an ICEWS14 result, and that single-seed claim is withdrawn.

**The inference-time correction does transfer.** On the released checkpoint the conditional
calibration selects α = 0.25 at all three ICEWS05-15 seeds and gains +0.0083 / +0.0089 / +0.0101
emerging MRR (mean +0.0091, seed sd 0.0009) for +0.0001 on the full ranking. On top of B it selects
0.00 / 0.25 / 0.50 and gains 0.0000 / +0.0073 / +0.0070 — so the α = 0.00 we reported from seed 42
was a property of that seed, not of the retrained model. Within one evaluator the four options read
0.2172 released, 0.2201 B, 0.2249 B+calibration, 0.2263 released+calibration: the two corrected
models are inside noise of each other. On this dataset the free correction matches or beats
everything we trained, and retraining does not add on top of it.

Scripts: `run_ab.ps1` (variants A/A2/B/Btrunc), `ab_compare.py` (evaluation + paired table),
`ab_buckets.py` (frequency stratification), `calib_on_b.py` (calibration on top of B),
`eval_baseline_dump.py`, `eval_ab_0515.py` (the paired ICEWS05-15 transfer table),
`run_calib_0515.ps1` / `run_calib_0515_b.ps1` (the three-seed calibration runs),
`release/add_repair.py` (regenerates the `repair` block of
`experiments.json`). Patches 11, 11b, 12, 12b in `patches/transfir_fixes.patch`.

## Running the analysis scripts

The scripts here resolve paths relative to the directory they live in: they read the
run directories under `../results/` of the development tree and write one level up
(`OUT_DIR = HERE.parent`). `results/` in this folder is the **frozen output** of those
runs, not a directory the scripts write into.

A fresh clone therefore cannot re-execute them end to end: the 169 MB checkpoints and
the per-run directories are deliberately not distributed. To re-run anything, apply
`patches/transfir_fixes.patch` to the released TransFIR repository (commit `0ccc729`),
retrain, and point the scripts at `results/`.

`results/ranks_*.npz` are the per-query rank dumps (`--dump_ranks`), with the fields
`rank_none`, `rank_none_bias`, `prior_min`, `emerging_idx` — every table in the paper
can be recomputed from them without a GPU.
