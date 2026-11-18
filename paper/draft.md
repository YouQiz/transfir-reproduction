# Three Numbers for One Model: Reproducing TransFIR and the Protocol Dependence of a TKG Benchmark

> Junrong Chen · Fuzhou University · 102500333@fzu.edu.cn · November 2026

## Abstract

We reproduce TransFIR (ICLR 2026), an inductive reasoning framework for temporal knowledge graphs
with emerging entities, and the result is less about the method than about the measurement.

Under the protocol the authors confirm they used — raw, unfiltered ranking — we train the released
code on its own hyperparameters: seven runs on ICEWS14 and three on ICEWS05-15. On ICEWS14 the
emerging-entity MRR is 0.1594 ± 0.0034 against the reported 0.1687, a 5.5%
shortfall at 2.7 sample standard deviations. On ICEWS05-15 it is 0.2172 ± 0.0041
against 0.2204, within 0.8 standard deviations: there the reproduction succeeds.

The pipeline is not bit-reproducible even at a fixed seed. Three runs of seed 42 give 0.1635,
0.1616 and 0.1564 (sd 0.0037), and four *different* seeds, one run each, spread just as
widely (sd 0.0035), so the two components are the same size and neither can be averaged away: a
single run carries about ± 0.004. Our own earlier three-seed
estimate (0.1626) was an optimistic draw from that distribution, which is why we now report seven
runs.

No evaluation protocol reconciles the two datasets. Time-aware filtering and full-graph filtering move
ICEWS14 up to 0.1619 and 0.1651, but the same full-graph filter overshoots ICEWS05-15 by 0.0098.
A third party, AdaTKG (KDD Workshop 2026), reports the identical TransFIR backbone at 0.1763
on ICEWS14 — 4.5% above the original paper and 4.6 run-to-run standard deviations above our mean — while
agreeing with us to 0.0005 on ICEWS05-15. Three published numbers for one configuration therefore
span 0.159 to 0.176. We rule out the split (both use the same 5:2:3 re-partition, 28,600 versus
28,793 test quadruples), the model, the ranking function and the hyperparameters, and are left
without a single explanation.

Two interventions, both natural, are reported as negative results. A learnable staleness decay on the
interaction-chain attention moves the emerging metric by +0.0014 on ICEWS05-15 (paired, three seeds,
t ≈ 0.5); the mechanism can only fire where evidence is old, and 92.8% of ICEWS14 test
queries have a gap of at most 30 days. Registering the four model attributes that the released code
silently drops — a defect that AdaTKG inherits verbatim — restores checkpoint fidelity but moves the
metric down by 0.0047 on average (all three seeds, below our significance threshold).

We further report that the released code and Table 23 count emerging entities under different
definitions, that the model-selection criterion is sound (validation ranks epochs almost perfectly,
ρ ≥ 0.92, and costs at most 0.0009 against an oracle), and that a static audit of 26 released
TKG codebases finds filtered evaluation to be the norm (20/26) but explicit tie handling almost absent
(2/26). We release the evaluator, the patches, and all per-query ranks.

Finally we try to repair rather than only measure. Training on the model's own per-entity score bias
diverges (emerging MRR 0.0922), and a fixed-prior variant helps the subset while costing 0.0287
on warm queries: moving a correction into training does not automatically beat applying it only where
it is needed. What does work is a parameter-free change to the data pipeline — blanking the
interaction chain of 15% of training queries — which raises the *full* ICEWS14 ranking from
0.3403 to 0.3627 (+0.0224, three seeds) and the emerging subset by a marginal +0.0090;
combined with inference-time calibration it reaches 0.1846 emerging and
0.3634 overall. A truncation control that removes chain information *without*
reproducing the test-time input distribution recovers most of both gains (+0.0062 and +0.0156),
so we report the effect as a training-time information-reduction regulariser rather than as the
cold-start simulation we initially proposed. On ICEWS05-15 it does not reproduce: paired over three
seeds the emerging subset moves by +0.0030 and the full ranking by +0.0082, both inside the floor
we pre-registered, so we withdraw an earlier single-seed claim that the full-ranking gain transfers
and report the repair as an ICEWS14 result. The inference-time correction, in contrast, does transfer:
on ICEWS05-15 it selects the same strength at all three seeds and ends at or above the retrained model
for +0.0001 on the full ranking. Probing the mechanism further
turned up two genuine defects — the pseudo-type codebook collapses onto a single codeword
(0.9951 of entities, perplexity 1.0437) and the drift MLP is indexed with codeword ids into the
entity table — and repairing both makes the model *worse* (-0.0229 emerging, -0.0208 full
ranking): the collapse was load-bearing.

## Introduction

Temporal knowledge graph (TKG) reasoning is usually evaluated by ranking the true tail against all
entities. Two conventions coexist: *raw* (unfiltered) ranking, and *filtered* ranking, in
which other known-true tails for the same `(subject, relation)` pair are removed first. The
two diverge sharply when a query admits many valid answers, yet the choice is seldom stated when a
paper builds on prior code — which is precisely where the convention is inherited silently.

We set out to reproduce TransFIR on ICEWS14 from the authors' release. The pipeline runs out of the
box, but our first three-seed run produced MRR 0.1626, about 0.6 points below the reported
0.1687. Rather than attribute the gap to environment noise, we traced it end to end.

The trace changed the question twice. First, we measured the variance we had been assuming away:
repeating seed 42 three times gives 0.1635, 0.1616 and 0.1564, so a single run carries about
±0.004 and our own first estimate was a lucky draw. Extending to seven runs moved the mean down,
not up: 0.1594 ± 0.0034, a 5.5% shortfall. Second, a third party published a number for the
same backbone. AdaTKG [lee2026adatkg] reuses TransFIR's encoder, codebook and decoder unchanged
and reports 0.1763 on the same benchmark — 4.5% *above* the original paper and 4.6
run-to-run standard deviations above our mean — while agreeing with us to 0.0005 on ICEWS05-15. The object of
study is therefore not a gap between us and the paper, but a spread of 0.017 among three published
executions of one configuration.

This note documents (i) that spread and the measurement that makes it interpretable, (ii) the pipeline
differences we can rule out and the one we cannot, (iii) two interventions that do not work, reported
as negative results, (iv) a defect in the released code that a downstream paper inherits verbatim, and
(v) a static audit of 26 released TKG codebases.

**Scope.** 
This is a reproducibility study of one method on two datasets. We do not claim that other TKG papers
share these defects. We do claim that the measurement issue is easy to miss, that the verification
protocol generalises, and that the defect is of a kind an automated check would catch in one line.

## Related Work

**Temporal knowledge graph reasoning.** 
TKGs are usually represented as timestamped quadruples (s,r,o,t) and predicted by one of three
families: recurrent or graph-convolutional encoders that evolve entity states over time
[jin2020re; li2021regcn; li2022cen]; path- and rule-based methods that exploit temporal motifs
[han2020xerte; liu2022tlogic]; and, more recently, generative models that verbalise temporal
context. TransFIR sits in the first family but targets a different regime: entities absent from
training, rather than unseen facts about known entities.

**Inductive reasoning over emerging entities.** 
Classical knowledge graph embedding assigns a vector per entity and therefore cannot score an entity
never observed during training. The inductive line replaces identity embeddings with structural or
relational representations: NBFNet [zhu2021nbfnet] generalises path formulations, InGram
[lee2023ingram] learns over relation graphs, and ULTRA [galkin2024ultra] pre-trains a
transferable relation-graph model; TiPNN [dong2024tipnn] brings the idea to the temporal setting
through temporal paths. TransFIR adds a codebook mapping entities to pseudo-types, together with a
textual prior, explicitly to counter representation collapse for unseen entities. One follow-up keeps
that backbone unchanged: AdaTKG [lee2026adatkg] adds a per-entity memory updated by a learnable
EMA governed by a single shared scalar, and reports the unmodified backbone as its Base. It is the
only published work we are aware of that both builds on TransFIR and reports that backbone alongside
its own model, which is what makes it the third data point in F1.

**Evaluation protocols.** 
Filtered ranking was introduced with TransE [bordes2013transe] and became the de facto standard
after ConvE [dettmers2018conve]. It is not a detail: Sun et al. [sun2020reevaluation] and
Akrami et al. [akrami2020realistic] both show that ranking conventions and scoring variants can
change comparative conclusions in KGE evaluation. In TKG work the convention is frequently inherited from released code rather than stated.
Gastinger et al. [gastinger2023comparing] make the complementary observation at the harness
level: re-running seven forecasting methods in a unified environment does not reproduce their
original numbers. We work one level lower — at the level of the released code.

**Reproducibility studies.** 
Raff [raff2019step] quantifies how often published ML results reproduce and which paper features
predict it; the NeurIPS reproducibility programme [pineau2021improving] and the ML
Reproducibility Challenge established the practice of publishing reproduction reports. Our study
follows this line for a single recent method, with the addition that we trace the failure to specific
lines of released code rather than to hyperparameter search.

## Experimental Setup

**Target.** 
TransFIR [zhao2026transfir], Inductive Reasoning for Temporal Knowledge Graphs with
Emerging Entities, ICLR 2026 (arXiv:2604.10164). Code: `zhaodazhuang2333/TransFIR`, commit
`0ccc729`.

**Data.** 
ICEWS14, shipped with the repository: 7,128 entities, 230 relations, 365 timesteps, 90,730
triples, matching Table 23 of the paper exactly. Split: 5:2:3 chronological
(`–split\_ratio 30`), as stated in the paper.

**Hyperparameters.** 
`hidden\_dim` 768, `num\_layers` 3, `num\_code` 50, `max\_length` 30,
learning rate 10^-4, batch = half a timestep; up to 200 epochs, patience 10, model selected by
emerging-entity MRR on the validation split.

**Metric.** 
The paper's Table 1 caption reads "Performance comparison of inductive reasoning on emerging
entities", so the correct comparison target is the code's `Emerging\_MRR`, not the all-entity
MRR. Confusing the two early in our work produced the false impression that the reproduction already
exceeded the paper.

**Environment.** 
RTX 5060 Laptop (8\,GB, sm\_120), Windows, Python 3.11, PyTorch 2.11.0+cu128, torch-geometric 2.8.1.
The repository's declared dependencies (torch 2.1, torch-sparse 0.6.18, pyg-lib 0.3.1) are
unnecessary: the code only uses pure-Python PyG layers.

## Findings

### F1. One configuration, three published numbers

`utils.py` contains two ranking functions:

```python
def get_rank(score, label):            # line 102 -- called by main.py
def get_rank_filter(score, triples):   # line 109 -- never called
```

The training loop uses `get\_rank`, i.e. **raw (unfiltered) ranking**. The authors confirm
that Table 1 was produced the same way, so this is not a paper/code discrepancy — it is the protocol
under which the number must be reproduced. We train the released code with the authors' per-dataset
hyperparameters (README): seven runs on ICEWS14 (five seeds, seed 42 repeated three times) and three
runs on ICEWS05-15.

![Emerging-entity MRR for every run under the three protocols, both datasets. Points are individual runs, horizontal bars the protocol mean, the dashed line the value reported by the original paper and the dotted line AdaTKG's Base. On ICEWS14 the three protocols separate cleanly and none reaches the AdaTKG value; on ICEWS05-15 every run sits at or above the paper's line.](figures/fig1_reproduction.png)

*Emerging-entity MRR for every run under the three protocols, both datasets. Points are individual runs, horizontal bars the protocol mean, the dashed line the value reported by the original paper and the dotted line AdaTKG's Base. On ICEWS14 the three protocols separate cleanly and none reaches the AdaTKG value; on ICEWS05-15 every run sits at or above the paper's line.*

| dataset | run | raw (released) | same-timestamp | full-graph |
|---|---|---|---|---|
| ICEWS14 | seed 42, first | 0.1635 | 0.1661 | 0.1700 |
|  | seed 42, repeat 1 | 0.1616 | 0.1635 | 0.1672 |
|  | seed 42, repeat 2 | 0.1564 | 0.1592 | 0.1621 |
|  | seed 1 | 0.1598 | 0.1624 | 0.1647 |
|  | seed 2 | 0.1630 | 0.1652 | 0.1691 |
|  | seed 3 | 0.1565 | 0.1592 | 0.1621 |
|  | seed 4 | 0.1553 | 0.1574 | 0.1603 |
| ICEWS05-15 | seed 42 | 0.2125 | 0.2155 | 0.2253 |
|  | seed 1 | 0.2199 | 0.2230 | 0.2334 |
|  | seed 2 | 0.2193 | 0.2218 | 0.2320 |

*Emerging-entity MRR, every run, under the three ranking protocols. All numbers come from the
same evaluator and the same checkpoints; the released protocol is the first numeric column.*

<a id="tab:runs"></a>

|  | ICEWS14 (7 runs) | ICEWS05-15 (3 runs) |
|---|---|---|
| protocol | mean ± sd | paper | Δ | mean ± sd | paper | Δ |
| raw (released) | 0.1594 ± 0.0034 | 0.1687 | -0.0093 (2.7σ) | 0.2172 ± 0.0041 | 0.2204 | -0.0032 (0.8σ) |
| same-timestamp | 0.1619 ± 0.0033 | 0.1687 | -0.0068 (2.1σ) | 0.2201 ± 0.0041 | 0.2204 | -0.0003 (0.1σ) |
| full-graph | 0.1651 ± 0.0038 | 0.1687 | -0.0036 (1.0σ) | 0.2302 ± 0.0043 | 0.2204 | +0.0098 (2.3σ) |

*Protocol summary. A protocol that brings one dataset within one standard deviation of the
reported value pushes the other out of it: full-graph filtering closes ICEWS14 to 1.0σ and
overshoots ICEWS05-15 by 2.3σ.*

<a id="tab:protocols"></a>

**The pipeline is not bit-reproducible, and that changes what a single number means.**
Figure fig:repro plots all ten runs; the rest of this subsection is the numbers behind it. Three runs
of seed 42 on identical code and hyperparameters give 0.1635, 0.1616 and 0.1564, a standard
deviation of 0.0037. Four *different* seeds, one run each, spread just as widely
(0.0035), and all seven runs together give 0.0034. The two components are therefore the same size:
there is no "seed effect" that averaging over seeds would remove, and a single run carries roughly
±0.004 whatever seed it uses. Our own first estimate, 0.1626 ± 0.0023 from three seeds, was a
draw from the upper part of that distribution: adding two seeds and two repeats moved the mean
*down* to 0.1594 and the shortfall *up* from 4% to 5.5%. Neither direction was
knowable from three runs.

The same measurement sets the noise floor for any intervention. Comparing one run against one run needs
a difference of about 0.009 to be convincing at 95%; three runs against three needs about
0.008; five against five about 0.005. Both interventions we report later sit below their
thresholds, which is why we report them as negative rather than as small effects.

**A third party reports the same backbone 4.5% above the paper.** AdaTKG
[lee2026adatkg] adds a per-entity memory to TransFIR and, in the same paper, reports the
unmodified TransFIR backbone as its Base. Its code is a fork of the released repository: the encoder,
codebook and decoder are unchanged, including the parameter-registration defect of
Section sec:f2, and — despite the paper's text saying "filtered ranking" — it calls
`utils.get\_rank`, exactly as we do. Its split is the same 5:2:3 re-partition (28,793 test
quadruples against our 28,600). The numbers:

| source | ICEWS14 | ICEWS05-15 | notes |
|---|---|---|---|
| TransFIR paper (Table 1) | 0.1687 | 0.2204 | single run, protocol unstated |
| our reproduction (this work) | 0.1594 ± 0.0034 | 0.2172 ± 0.0041 | 7 and 3 runs, raw |
| AdaTKG Base [lee2026adatkg] | 0.1763 | 0.2177 | third party, raw, same split |
| spread | 0.0169 | 0.0032 |  |
| in units of our run-to-run sd | 4.6× | 0.8× |  |

*Three published executions of one configuration. On ICEWS05-15 they agree; on ICEWS14 they
span 4.6 run-to-run standard deviations.*

<a id="tab:threeway"></a>

On ICEWS05-15 the three numbers agree to 0.0032, less than one standard deviation of our own runs:
our reproduction and AdaTKG's Base land within 0.0005 of each other, and both sit 0.003 below the
paper. On ICEWS14
they do not: AdaTKG is 4.5% *above* the paper and we are 5.5% below it. Whatever explains
ICEWS14 has to explain a disagreement whose sign differs on either side of the original number.

**What we can and cannot say.** We can say that under the stated protocol a faithful reproduction
of the released code does not reach the reported number, that the shortfall is 2.7 standard
deviations of the pipeline's own run-to-run noise, and that it is specific to ICEWS14: on ICEWS05-15
the same code is within one standard deviation and two independent groups agree. We cannot say why.
Every explanation we could construct is eliminated in Table tab:eliminated, including the two
that would have been most convenient — a filtering convention, which would reconcile the paper but
not our measurements, and the parameter-registration defect, whose fix moves the number the wrong way.

We therefore report the shortfall as a measured property of the released pipeline rather than as a
defect, and we report the spread between three published numbers as the more interesting fact: on
ICEWS14, one configuration, evaluated by three groups, produced 0.159, 0.169 and 0.176.

### F2. Four parameters are never trained and never saved

```python
self.relation_embedding = nn.Parameter(torch.Tensor(num_rel, relation_dim)).to(device)
self.empty_embedding    = nn.Parameter(torch.Tensor(1, entity_dim)).to(device)
self.cls_embedding      = nn.Parameter(torch.Tensor(4, entity_dim)).to(device)
self.filling_embedding  = nn.Parameter(torch.Tensor(1, entity_dim)).to(device)
```

`nn.Parameter(...).to(device)` returns a **plain `Tensor`**, not a `Parameter`:

```
type(relation_embedding) : Tensor
is Parameter             : False
in parameters()          : False
state_dict keys for embeddings : []
```

Consequences: (i) they are invisible to the optimiser and never trained; (ii) they are absent from
`state\_dict()` and therefore never saved; (iii) at evaluation they hold freshly
xavier-initialised values that depend on the RNG state. A standalone re-evaluation therefore does not
reproduce the training-time numbers of the same checkpoint.

**How we found it.** 
Same query, same checkpoint, training-time versus standalone scores: $|Δ score| =
7.02, correlation 0.60$ — yet the interaction-chain features were *identical*
(|Δ| = 0.0) and so were the inputs. A per-tensor checksum comparison isolated the
discrepancy to `model.relation\_embedding` (7.05 vs. -44.39); inspecting `state\_dict`
keys then revealed that the attribute had never been registered.

**Fix.** 
Rebuild the model with the same RNG stream used in training (`set\_random\_seed(seed)` →
`get\_init\_embedding` → `MyModel`), or, better, construct the four tensors directly on
the device so that they become real `Parameter`s. The second option adds four keys to
`state\_dict()` (152 → 156) and makes the decoder's relation embedding trainable.

**The fix does not buy accuracy, and we report that as a negative result.** 
We trained three seeds with the four parameters registered, everything else unchanged. Measured on the
checkpoints themselves, all three move down:

| seed | released (raw) | registered (raw) | Δ |
|---|---|---|---|
| 42 | 0.1635 | 0.1533 | -0.0102 |
| 1 | 0.1598 | 0.1583 | -0.0015 |
| 2 | 0.1630 | 0.1607 | -0.0023 |
| mean | 0.1621 | 0.1574 | -0.0047 |

*Registering the four dropped parameters. Checkpoint evaluation, identical protocol; the
training-time numbers agree to within 0.0006.*

<a id="tab:register"></a>

So the defect is real but it is not a performance defect. Freezing the decoder's relation matrix at a
random draw is not measurably harmful here, and training it is not measurably helpful: the mean change
is -0.0047, all three seeds point the same way, and the magnitude sits below the paired threshold we
derive in F1, so we do not claim a significant loss either. What the fix buys is the property the
defect destroys — a checkpoint that reproduces its own numbers — and even that difference is small
in our runs (≤ 0.0006), because the decoder turns out to be insensitive to the exact matrix it is
given. We therefore recommend the fix for integrity, not for accuracy, and we report the accuracy
change because the alternative — recommending a "fix" that silently moves the headline number —
is the more common failure mode.

**The defect propagates.** AdaTKG [lee2026adatkg], which builds on this repository, keeps
the four lines verbatim (`model.py` 711, 712, 713, 720) and calls the orphan matrix in its decoder
(line 808). Any work that copies the released model inherits a decoder input that is neither trained
nor saved, and any work that copies the released training loop inherits a checkpoint that cannot be
fully restored. This is a one-line check: every name returned by
`named\_parameters()` must also be a key of `state\_dict()`. It was missed by
every party involved, including us for the first two weeks.

### F3. Validation tracks test in ranking but not in level

Every run shows a systematic gap between the validation score used for model selection and the test
score at that same checkpoint (both computed with the training-time ranker, so the protocol is held
fixed): validation sits about 0.02 higher, i.e. more than 10% relative.

A natural reading is that selection is unstable. **It is not.** Because the training loop
evaluates test whenever validation improves, each log yields one (valid, test) pair per improving
epoch (14 to 23 pairs). Across those pairs the two metrics are almost perfectly rank-correlated, and
selecting by validation costs almost nothing relative to an oracle that sees test:

| seed | pairs | best-valid epoch | valid there | test there | ρ(valid, test) | oracle test | cost |
|---|---|---|---|---|---|---|---|
| 1 | 18 | 29 | 0.1863 | 0.1606 | 0.986 | 0.1613 | +0.0007 |
| 2 | 16 | 31 | 0.1833 | 0.1635 | 0.991 | 0.1635 | +0.0000 |
| 3 | 16 | 30 | 0.1756 | 0.1566 | 1.000 | 0.1566 | +0.0000 |
| 4 | 23 | 33 | 0.1835 | 0.1555 | 0.995 | 0.1564 | +0.0009 |
| 42 (first) | 23 | 30 | 0.1811 | 0.1634 | 0.984 | 0.1637 | +0.0003 |
| 42 (repeat 1) | 14 | 23 | 0.1795 | 0.1609 | 0.978 | 0.1612 | +0.0003 |
| 42 (repeat 2) | 22 | 44 | 0.1875 | 0.1558 | 0.924 | 0.1565 | +0.0007 |

*Rank correlation between validation and test across improving epochs, and the cost of
selecting by validation instead of by an oracle with test access, for all seven released-protocol runs.*

**The gap is a level shift, not a ranking failure.** The test set contains a harder mix of
emerging entities, so its absolute values sit about 0.02 lower, but the ordering of epochs is
preserved (ρ ≥ 0.92 in every run) and early stopping on validation is sound: the worst cost of
selection in seven runs is 0.0009. The practical implication concerns *reporting* rather than
selection — validation values must not be quoted as estimates of test performance, and a paper
reporting its validation score would overstate the result by roughly 0.02. We record this because
our own first reading of the gap was wrong, and the correction is cheap to make if one has the
per-epoch log.

One consequence matters for the rest of this paper: the spread between our runs is *not* a
selection artefact. The best test score any run ever observed (the oracle column) is 0.1637, still
0.005 below the reported 0.1687 and 0.013 below AdaTKG's 0.1763. No re-selection of epochs,
with or without test access, reaches those numbers.

### F4. Table 23 and the code use different emerging-entity definitions

Table 23 reports 1,301 emerging entities for ICEWS14. An earlier reading of ours treated this as
unreproducible; it is not. Both counts become reproducible once the definition is pinned down as
*test entities that never appear in the training split*:

| dataset | Table 23 | ours (test - train) | ours (test - train) |
|---|---|---|---|
| ICEWS14 | 1,301 | 1,307 | 1,040 |
| ICEWS05-15 | 1,954 | 1,955 | 1,593 |

*Emerging-entity counts under the table's definition and the code's.*

The table's definition is therefore recoverable, and the residual of 6 and 1 entities is consistent
with a boundary detail in the split implementation.

The released code, however, builds its emerging index from the train-and-validation "known" set,
i.e. entities unseen in training *and* validation. Its
scored subset is correspondingly smaller: 2,596 test triples on ICEWS14 and 4,000 on ICEWS05-15,
against 4,832 when we use the train-only definition on ICEWS05-15.

The ambiguity is not that the number cannot be produced but that the table and the code count
different things, and the code evaluates on the stricter of the two. A reader comparing against
Table 1 inherits whichever definition their own pipeline happens to implement, and the two subsets
differ by roughly 20% of the scored queries.

### F5. A recency prior is neutral, and we can say exactly why

An error-slice analysis (Section sec:slices) shows that MRR decays monotonically with the age of
an entity's last interaction, so a natural intervention is to decay attention over stale interactions.
We added a learnable scalar on the chain-attention logits, `att\_logits -= gamma * dt/365`, with
`gamma` initialised at 0.5 and learned end to end.

**It does nothing, and the reason is geometric.** The decay term is bounded by
γ · Δ t / 365; it can only matter when the elapsed time is a substantial fraction of a
year. The two benchmarks are an order of magnitude apart on exactly that quantity:

| dataset | time span | test queries | median gap | 90th pct. gap | share of queries with gap >90 days |
|---|---|---|---|---|---|
| ICEWS14 | 365 days | 7,371 | 19 days | 50 days | 4.6% |
| ICEWS05-15 | 4,017 days | 46,159 | 197 days | 353 days | 78.0% |

*Staleness of the evidence behind each test query: the gap in days between the query and the
head entity's last appearance in train or validation.*

<a id="tab:staleness"></a>

At the 90th percentile the penalty is 0.33 × 50/365 ≈ 0.045 logits on ICEWS14 — below the
spread of the attention logits themselves — and 0.38 × 353/365 ≈ 0.37 on ICEWS05-15.
(The learned γ is 0.326 on ICEWS14, one run, and 0.382 ± 0.051 across the three ICEWS05-15
runs; we use those values, not the 0.5 initialisation, because the initialisation is not what the
model settles on.)
The measured effect follows:

| dataset | released | with decay | Δ |
|---|---|---|---|
| ICEWS14, seed 42 (one run) | 0.1635 | 0.1671 | +0.0036 |
| ICEWS05-15, three seeds, paired | 0.2172 ± 0.0041 | 0.2186 ± 0.0023 | +0.0014 |
| ICEWS05-15, per-seed deltas | — | — | +0.0062, +0.0010, -0.0031 |

*Staleness-decay intervention, emerging-entity MRR under the released protocol. The
ICEWS05-15 difference has a standard error of about 0.0027 (t ≈ 0.5).*

<a id="tab:decay"></a>

The ICEWS14 number is the one that misled us. A single run gaining +0.0036 looks like a real effect
until one measures that the run-to-run standard deviation is 0.0037; the paired three-seed
comparison on ICEWS05-15, where the mechanism actually has room to act, gives +0.0014 with a standard
error of 0.0027. There is no evidence that the recency prior helps, and there is also no
longer a basis for the stronger claim we made earlier — that the mechanism is false. What the data
supports is narrower: a monotone prior over staleness is worth about one standard deviation of the
pipeline's own noise on a dataset where 78% of queries are stale, and worth nothing measurable on a
dataset where 93% of queries are recent.

The practical lesson is about experiment placement. Our first version of this section tested the
intervention on ICEWS14 only, observed the null, and concluded that staleness is a descriptive
correlate rather than a causal handle. The null was correct; the conclusion was not, because the
dataset could not have shown an effect either way.

## From Reproduction to Repair

The reproduction is only half the job. The emerging-entity subset is where the model is weakest
(0.1611 against 0.3403 on the full ranking), and it is exactly the subset whose definition
(F4) and protocol (F1) are least stable. We therefore asked whether the error can be reduced by
changing the model rather than by changing the reporting.

Two observations frame the attempt. First, a query-independent per-entity score bias accounts for
a large part of the gap: subtracting α· z(s_e), where s_e is the mean score
of entity e as a candidate on the *validation* split, lifts emerging MRR from 0.1629 to
0.1816 on three seeds (+0.0187, five times the pipeline's run-to-run noise) — with the
correction fitted and α chosen on validation only, and with the test set never touched.
But that gain lands entirely in the zero-history bucket and costs nothing on warm queries, so it
cannot rebut the objection that we repaired the subset we report. Second, and less obvious:
every training query's head entity has a non-empty interaction chain, while every emerging
query's chain is empty. The model is never trained on the input distribution it is tested on.

### What does not work

**Training on the model's own bias diverges.** The obvious way to move the correction into
training is to estimate s_e online, by an exponential moving average of the model's logits,
and subtract it before the softmax (β=0.05, stop-gradient, α=0.5). This is a lagged
self-reference: raising s_e gains 1 immediately while the penalty grows only by
αβ=0.025. The centred bias standard deviation grew monotonically from 1.13 to 3.10
over 49 epochs, and raw emerging MRR collapsed to 0.0922 against a 0.1605 baseline.
Removing the learned bias at inference restores 0.1674, so the representation survived and only
the calibration term failed. Any *lagged* constraint on the per-entity mean score
forms a positive-feedback loop; this is worth stating because the construction looks obviously
correct on paper.

**A fixed prior helps the subset and taxes everything else.** Replacing the moving estimate
with a constant — the training-split tail frequency, standardised, added to every candidate logit
with =0.5 — is stable by construction, and it does lift emerging MRR to 0.1759
(+0.0154). It also *costs* 0.0287 on the full query set, because the prior is applied to
every query and the model must spend capacity cancelling it. Applying the correction only to cold
queries at inference, as in the calibration above, achieves +0.0187 on the subset at a cost of
+0.0009 overall. Moving a correction into training does not automatically beat applying
it where it is needed; a training-time fix is only interesting if it changes what the model
represents, not where it puts a constant.

### What does work: reduce chain information during training

The one-line change that survives is to blank the entire interaction chain of a random 15% of
training queries. The blanked chain follows the same code path that a zero-history entity takes at
test time, so the model must predict from the frozen text embedding, the relation and the codebook
prior alone; validation and test chains are untouched. This is not a new architecture, and it uses
no extra parameters.

Table tab:repair collects every variant. The blanking change improves the *full*
57,200-query ranking by +0.0224 over three seeds (every seed positive, four times the
three-versus-three noise floor of ±0.0059), and the emerging subset by +0.0090 — which is
only 1.5 times that floor, and which we therefore report as marginal. Combining it with the
inference-time calibration gives the best result on both axes: 0.1846 on emerging
(+0.0235) and 0.3634 overall (+0.0231). The calibration step is not free-riding on a tuned
hyper-parameter: on all three seeds the validation split independently selects α=0.25
against the 0.5 it selects for the released model, i.e. training has already absorbed part of the
bias that the correction was removing.

Table tab:repair collects every variant. The blanking change improves the *full*
57,200-query ranking by +0.0224 over three seeds (every seed positive, four times the
three-versus-three noise floor of ±0.0059), and the emerging subset by +0.0090 — which is
only 1.5 times that floor, and which we therefore report as marginal. Combining it with the
inference-time calibration gives the best result on both axes: 0.1846 on emerging
(+0.0235) and 0.3634 overall (+0.0231). The calibration step is not free-riding on a tuned
hyper-parameter: on all three seeds the validation split independently selects α=0.25
against the 0.5 it selects for the released model, i.e. training has already absorbed part of the
bias that the correction was removing.

| variant | training change | seeds | emerging | Δ | all-query | Δ |
|---|---|---|---|---|---|---|
| released | — | 3 | 0.1611 | — | 0.3403 | — |
| A | EMA self-bias | 1 | 0.0922 | -0.0683 | 0.2981 | -0.0484 |
| A2 | fixed prior | 1 | 0.1759 | +0.0154 | 0.3179 | -0.0287 |
| B | blank 15% chains | 3 | 0.1701 | +0.0090 | 0.3627 | +0.0224 |
| Btrunc | truncate to 1 hop | 3 | 0.1673 | +0.0062 | 0.3559 | +0.0156 |
| F | revive + indexing fix | 3 | 0.1382 | -0.0229 | 0.3195 | -0.0208 |
| Frev | revive only | 3 | 0.1353 | -0.0259 | 0.3171 | -0.0232 |
| released + calib.^ | — | 3 | 0.1816 | +0.0205 | 0.3411 | +0.0009 |
| B + calib.^ | blank + calibration | 3 | **0.1846** | +0.0235 | **0.3634** | +0.0231 |

*Repair attempts on ICEWS14, raw (unfiltered) ranking, seed-matched baselines. Single-seed
rows are seed 42 against its own three-run baseline; three-seed rows average seeds 42,1,2. B and
Btrunc differ by less than the three-seed noise floor on both axes (Section sec:repair), so
the ordering between them should not be read as a result; F and Frev likewise, whose per-seed
difference changes sign.
^ two calibration rows are measured by the calibration evaluator, whose raw reference is
0.1629 rather than 0.1611 (a 0.0018 code-path difference in tie handling); their Δ is
taken against the released row of this table, and the calibration step's *own* effect is
+0.0187 on the released model and +0.0149 on B. Calibration fits the per-entity bias and
α on the validation split and is applied to cold queries only.*

<a id="tab:repair"></a>

### The control that disciplines the claim

Blanked chains are a form of dropout, so "B is just regularisation" is an equally plausible
reading. We therefore ran the natural control: the same 15% of queries, with the chain truncated
to its single most recent interaction instead of emptied. Information is reduced either way; only
the blanking arm reproduces the test-time input distribution. Over three seeds truncation gains
+0.0062 on emerging and +0.0156 on the full ranking, against blanking's +0.0090 and +0.0224.

That control largely explains away the mechanism we had in mind. The difference between
emptying and truncating is not significant on either axis (+0.0028 on emerging, +0.0068
overall, both far inside the ±0.0059 three-seed floor), and on the emerging axis truncation is in
fact the more *stable* arm (sd 0.0012 against 0.0068 across seeds; the per-seed deltas of
the two arms overlap on both axes).
Most of the benefit is therefore bought by reducing chain information during training, not by
reproducing the test-time input distribution: we have to withdraw the cold-start reading. We keep
blanking as the reported variant only because it is the larger point estimate on both axes.

We then probed the mechanism instead of guessing at it, and the probe rejected our own
explanation. Instrumenting the forward pass records three quantities that would all have to move
for the codebook story to hold: the perplexity of the codeword distribution over entities, the number
of distinct codewords the query entities land on, and the ratio of the drift correction's norm to the
static embedding it is added to. Across the released model, B and Btrunc, query-level codeword
perplexity goes 4.5672 → 3.5908 → 4.8087, distinct query types per timestep
16.3333 → 14.8333 → 16.6667, and the drift-to-static ratio 1.2314 → 1.2715 → 1.2469:
B makes the codebook work *less*, not more, and the other two quantities do not move. Whatever
blanking does, it does not do it through the codebook.

Two ablations on the same checkpoint say where the signal does live, and the answer is uncomfortable
for the paper's premise. Zeroing the frozen entity table — the only route by which an entity's
*name* enters the model — costs 0.0612 all-query MRR under the optimistic ranking convention
and 0.0960 under the pessimistic one, so the text channel is a real contributor. But it changes the
emerging subset by +0.0027: the name channel is worth nothing on exactly the queries this
paper is about. For an entity that never appeared in training its text embedding is an untrained
BERT vector of its surface form, and the encoder has learned not to rely on it; the interaction chain
is what carries the signal there, and zeroing that costs 0.2439. We report this as a measurement,
not as a criticism: it does mean that any repair aimed at the emerging regime should target the chain
and the codebook, not the name embedding.

The probe did surface something we were not looking for. The codebook is *degenerate* on
ICEWS14: 0.9951 of the 7,128 entities quantise to a single codeword, the distribution's
perplexity is 1.0437, and only 17 of the 50 codewords receive any entity at all. This is the
textbook dead-code collapse, and training does not repair it: the model uses a plain
nearest-neighbour codebook with no EMA update and no restart, although the same file defines an
unused EMA variant. Two consequences follow, and we state them as defects of the released
implementation rather than as performance claims. The "pseudo-type" input of the drift MLP is a
constant. And a separate indexing defect feeds that MLP the wrong quantity:
`static\_entity\_embedding[pseudo\_onto\_idx]` uses codeword ids (0–49) to index the
7,128-row *entity* table, so the MLP is conditioned on the embedding of entity number k, not
on the prototype of type k.

**We then repaired both defects and retrained, and the model got worse.** Dead-code revival plus
the codeword-as-prototype fix, both behind flags with everything else unchanged, lowers emerging MRR
from 0.1611 to 0.1382 (-0.0229 over three seeds, 3.9 times the three-versus-three floor) and
the full ranking from 0.3403 to 0.3195 (-0.0208). The repair works mechanically — codeword
perplexity rises from 1.0437 to between 18.31 and 25.87 with all 50 codewords alive — so this
is not a failed implementation but a real regression.

The most likely reading is that the collapse was *load-bearing*. The drift vector is a mean over
the query embeddings assigned to a codeword, so its estimate improves with the number of queries per
codeword. Collapsing everything onto one codeword maximises that sample and turns the drift into a
single low-variance shared term; 50 live codewords divide the same queries by 50 and replace one
stable shared shift with 50 noisy ones. On this reading the "pseudo-type" machinery is not a type
model at all but a low-rank bias the model happens to need — which is exactly the picture the
calibration result above paints, where a per-entity constant offset alone is worth +0.0187 on the
emerging subset. We report this as the third negative result of the paper, and as a warning: a defect
that is visible in the code is not automatically a defect that costs accuracy.

We first attributed the damage to the indexing fix, on one seed, and three seeds do not support it.
Revival alone (Frev) gives 0.1353 on emerging (-0.0259 against the matched baselines, sd 0.0154)
and 0.3171 on the full ranking (-0.0232); adding the indexing fix gives 0.1382 (-0.0229, sd
0.0033). The per-seed difference between the two arms is +0.0077, +0.0049 and -0.0213: it
changes sign, and its mean, +0.0029 with sd 0.0160, is a fifth of its own spread. What survives is
weaker but still worth stating: *both* repairs cost accuracy, revival included, so the regression
is not an artefact of the one change that looks semantically wrong.

The reason a repair hurts is, we think, that the collapse was load-bearing, and this part of the
reading does not depend on the withdrawn split (Section above): the drift vector is a mean over the
queries assigned to a codeword, so 50 live codewords divide the same queries into 50 noisy estimates
where one collapsed codeword gives a single stable shared shift. The sharper hypothesis we offered
with the single-seed split — that the defect doubles as a 50-row per-type embedding table — rested
entirely on that split and is dropped.

| prior interactions | queries | released | B (3 seeds) | Δ |
|---|---|---|---|---|
| 0 | 4,134 | 0.1804 | 0.1906 | +0.0102 |
| 1 | 1,830 | 0.1967 | 0.2086 | +0.0120 |
| 2–3 | 3,290 | 0.2038 | 0.2095 | +0.0057 |
| 4–10 | 5,598 | 0.2454 | 0.2574 | +0.0120 |
| 11–50 | 13,522 | 0.3077 | 0.3242 | +0.0165 |
| ≥ 51 | 28,826 | 0.4343 | 0.4532 | +0.0188 |

*Full-query MRR by frequency bucket (`min` of the endpoints' train+valid interaction
counts). All six buckets move in the same direction, but only the zero-history bucket clearly exceeds
bucket-level run-to-run noise (0.0029; the other buckets carry 0.007–0.016). The claim we make is
"no bucket regresses", not "every bucket improves significantly".*

<a id="tab:buckets"></a>

### Does it transfer?

ICEWS05-15 is the dataset on which the reproduction succeeds, so it is the honest place to ask
whether any of the repair survives a change of dataset. Table tab:transfer answers with three
paired seeds, and the single-seed reading we reported first does not survive them. B moves the full
ranking by +0.0193 at seed 42 but by +0.0008 and +0.0045 at seeds 1 and 2 — a paired mean of
+0.0082 with a 95% interval of ±0.024.

|  | released (U) | B | Δ (paired) |
|---|---|---|---|
| seed 42 | 0.2125 / 0.4395 | 0.2167 / 0.4588 | +0.0042 / +0.0193 |
| seed 1 | 0.2199 / 0.4798 | 0.2214 / 0.4807 | +0.0015 / +0.0008 |
| seed 2 | 0.2193 / 0.4692 | 0.2224 / 0.4737 | +0.0031 / +0.0045 |
| mean | 0.2172 / 0.4628 | 0.2202 / 0.4710 | +0.0030 / +0.0082 |

*ICEWS05-15, three paired seeds. Each entry is emerging MRR / full-ranking MRR. Both axes
  stay inside the 0.0059 floor we pre-registered for a three-versus-three comparison: emerging at
  +0.0030, the full ranking at +0.0082 with a seed standard deviation of 0.0098. Seed 42 also
  carries the lowest released full-ranking baseline of the three, and B's own three full-ranking
  scores spread over 0.022, more than the effect being measured.*

<a id="tab:transfer"></a>

Why the effect collapses is visible in the same table. Seed 42 carries the *lowest* released
full-ranking baseline of the three (0.4395 against 0.4798 and 0.4692), and B's own three
full-ranking scores spread over 0.022 — more than the effect we are trying to measure. Pairing by
seed is the only comparison that removes this, and paired, the full-ranking gain is not
distinguishable from zero.

The emerging subset is the one place where at least the sign is stable: +0.0042, +0.0015,
+0.0031, mean +0.0030 with a seed standard deviation of 0.0013 (paired t = 4.0 on two degrees
of freedom, p ≈ 0.06). That is below the 0.0059 floor, so we do not claim it either. What we
can say is that on this dataset the emerging effect, if real, is at most a third of the +0.0090 we
measure on ICEWS14.

**The repair is an ICEWS14 result.** It clears neither axis on the second dataset by our own
floor, and the single-seed claim that the full-ranking gain transfers is withdrawn here rather than
quietly dropped.

The free correction, by contrast, does transfer, and it is where these numbers end up. On the released
checkpoint it selects α=0.25 independently at all three seeds and buys +0.0083, +0.0089 and
+0.0101 emerging MRR (mean +0.0091, seed sd 0.0009) for +0.0001 on the full ranking. On top of
B it selects 0.00, 0.25 and 0.50 and buys 0.0000, +0.0073 and +0.0070: the retrained model
has *not* absorbed what the correction removes, so the α=0.00 we first read at seed 42 was a
property of that seed, not of B. Within the calibration evaluator the four options read 0.2172
released, 0.2201 B, 0.2249 B+calibration and 0.2263 released+calibration, and the two
corrected models are inside noise of each other (+0.0051, -0.0005, -0.0004 per seed; mean
+0.0014).These four absolutes come from the calibration driver's ranker, whose raw
reference differs from the main evaluator by up to 0.0005 through tie handling; every delta is taken
within one evaluator.

That ordering is the sharpest thing this section has to say, and it cuts against the repair:
on the dataset where our reproduction succeeds, a free validation-fitted correction on the
released checkpoint matches or beats everything we trained, and retraining does not add on top of it.

### What this establishes

The repair that works is small, parameter-free and lives in the data pipeline rather than in the
loss. Its honest summary is narrower than the numbers first suggest. It makes the model better at
ranking *everything* by about 0.022 MRR and it improves the emerging subset by about 0.009;
the emerging gain is marginal at three seeds; and the truncation control shows that the operative
mechanism is a reduction of chain information during training, not the reproduction of the test-time
input distribution we originally hypothesised. Two things nonetheless survive on ICEWS14. First, the
improvement is not confined to the subset we report — the full ranking moves by four times its
noise floor, in every seed, in every frequency bucket — which is precisely what the
subset-targeted calibration could not deliver. Second, the two changes compose: bolting the
inference-time correction onto the retrained model reaches 0.1846 on emerging and 0.3634
overall, against 0.1611 and 0.3403 for the released configuration we reproduce — and
0.1687, the single number the paper reports on the emerging subset under the raw protocol.

Both of those statements are about ICEWS14. On ICEWS05-15 the same change clears neither axis
(Table tab:transfer), so what we claim is a dataset-local improvement with a measured
mechanism, not a generally transferable one. The distance between those two readings is the most
useful thing this section reports — made sharper by the fact that the inference-time half of the
composition *does* transfer, where the trained half does not.

We state the negative half as prominently as the positive one. A mechanically motivated story
("train on the distribution you are tested on") was measured, controlled, and then withdrawn: the
control reproduces most of the effect with a change that has no such interpretation. The remaining
+0.0028 / +0.0068 difference between emptying and truncating is not resolvable at three seeds,
and we would need either far more seeds or a mechanism probe (for example instrumenting codebook
usage and the drift term) to call it either way.

Three further claims were withdrawn in the same way, and they are worth listing because each was
written from a single seed and each had a plausible mechanism story: the transfer of the repair to
ICEWS05-15, the reading that the retrained model had already absorbed the bias the calibration
removes, and the attribution of the codebook regression to the indexing fix. In every case two more
seeds changed the answer, and in one case they reversed the sign. The pattern is the same one F1
reports at the level of published numbers: on this pipeline a single run is not evidence.

## Robustness across Temporal Splits

Following Appendix F.4 of the paper we vary the test horizon over \10, 30, 50, 70\% of the
timeline, re-partitioning chronologically at each ratio (single seed, filtered):

| test horizon | test triples | emerging triples | MRR | H@10 |
|---|---|---|---|---|
| 10% | 17,092 | 682 | 0.1730 | 0.3431 |
| 30% | 57,200 | 2,596 | 0.1700 | 0.3401 |
| 50% | 92,034 | 4,720 | 0.1715 | 0.3316 |
| 70% | 128,710 | 7,514 | **0.1521** | **0.2988** |

*Emerging-subset performance as the test horizon grows.*

![Emerging-subset MRR and H@10 as the test horizon grows. Numbers under each tick are the counts of emerging test triples.](figures/fig3_splits.png)

*Emerging-subset MRR and H@10 as the test horizon grows. Numbers under each tick are the counts of emerging test triples.*

MRR is flat from 10% to 50% and drops sharply at 70%; H@10 declines monotonically. This is
consistent with the paper's qualitative claim that performance degrades as the test horizon expands.
With one seed and σ ≈ 0.003, the 30%–50% difference (0.0015) is not meaningful; the
robust signals are the 70% drop and the monotonicity of H@10.

## Error-Slice Analysis

Seed 42, split 30, filtered, 57,200 test queries, overall MRR 0.3952.

| tail-entity frequency in train | n | MRR |
|---|---|---|
| 0 (unseen) | 3,217 | 0.1720 |
| 1 | 1,339 | 0.1435 |
| 2–5 | 3,370 | 0.1597 |
| 6–20 | 6,609 | 0.2058 |
| 20+ | 42,665 | 0.4679 |

*MRR by tail-entity frequency.*

![MRR by slice (seed 42, split 30, filtered); the highlighted bar in each panel is the weakest bucket. The tail-frequency panel motivates the "single interaction" hypothesis, which the controls below then weaken.](figures/fig2_slices.png)

*MRR by slice (seed 42, split 30, filtered); the highlighted bar in each panel is the weakest bucket. The tail-frequency panel motivates the "single interaction" hypothesis, which the controls below then weaken.*

The raw pattern ("seen once" worse than "never seen") is **partly an artifact**, and we
report the correction because it illustrates a reusable pitfall:
- Interaction chains are built from train+valid+test, so 31.6% of the `freq=0` queries
have validation-period history and score 0.2202, while truly-unseen ones score 0.1498.
- Restricting to truly unseen queries on both sides narrows the gap to 0.1498 vs. 0.1312.
- Staleness is a confound: frequency and recency co-vary.

Two methodological lessons: slice analyses need explicit confounding controls, and ranking must
handle ties explicitly. A degenerate model (both modalities zeroed) scored MRR 0.52 under
count-based ranking and 0.05 under argsort-based ranking — a 10× discrepancy on the same
model.

## Protocol Audit of Released Code

The defects in Section 4 raise an obvious question: is TransFIR atypical? We audited the released code
of 26 open-source temporal KG reasoning repositories — method releases spanning 2018–2026,
downloaded at their default branch and scanned statically, with no training.

**Method.** 
For each repository we look for the vocabulary any filtered implementation must contain
(`all\_ans`, `filtered` / `filter\_score` / `filters`, or a large negative
sentinel such as `-1e9`), and separately for explicit tie handling (`optimistic` /
`pessimistic`, the OGB convention). We then read the ranking routine of every repository that
matched, to confirm the classification.

| Signal | Repositories |
|---|---|
| Evidence of filtered evaluation | **20 / 26** |
| Explicit tie handling | **2 / 26** (TGB, STKET) |
| No filtering code found | 6 / 26 |

*Static audit of 26 released TKG codebases.*

**Filtering is the norm, not the exception.** Despite the method-level discrepancies reported
in earlier work, the large majority of these codebases do implement filtered evaluation. The
remaining problems are not about *whether* to filter but about *how* — and about what
else the code does.

**Four defect classes we did confirm.** 
- **Filter implemented but never called** (TransFIR). A complete `get\_rank\_filter`
exists, and the training loop calls `get\_rank` instead, so the paper's protocol and the
code's protocol differ.
- **Dead or incorrect helpers.** RE-GCN and CEN ship `sort\_and\_rank\_filter`, which
suppresses other true tails by setting their score to **0** rather than a large negative.
With log-probability scores this would rank filtered answers first — worse than not filtering
at all. It is not on the active path (`filter\_score`, using `-1e7`, is), but it is
the helper a reader is most likely to copy.
- **No tie handling** (24 / 26). Only TGB and STKET average optimistic and pessimistic
ranks. On a healthy model this is immaterial — we measured 0.0002 tied candidates per query
on our own baseline, under which both conventions give 0.3380 — but it becomes decisive the
moment a candidate representation stops discriminating, which is precisely what an ablation
does. Zeroing the frozen entity table leaves a mean of 2503.0227 candidates tied with the true
answer on 0.3596 of queries, and zeroing both channels moves all-query MRR from 0.0528
(pessimistic) to 0.1915 (optimistic) while making the emerging subset look *better* than
the intact model (0.2505 against 0.1611). Ablations in this family should be reported under
the pessimistic convention, and nothing in these codebases rules that regime out.
- **Checkpoint does not reproduce its own numbers** (TransFIR, Section 4, F2). Not strictly
a protocol issue, but the same family: the released artifact cannot regenerate the published
table.

**Caveats.** 
Absence of filtering code is not proof of raw evaluation; six repositories may filter in a utility we
did not match or delegate to a shared library. Our counts are therefore a lower bound on filtered
adoption and an upper bound on the defect rate. The per-repository classification ships with the
artifact so a reader can check our reading.

## Verification Protocol

Reproduction claims are only as good as the chain of checks behind them. We used four:
- **Data.** Entity/relation/timestep/triple counts against Table 23 — exact match.
- **Pipeline.** One epoch completes and emits all metrics.
- **Evaluator.** Independent re-evaluation of a saved checkpoint reproduces the
training-time log. On a one-epoch control run (chosen because its numbers are otherwise
unmemorable, so an accidental match is implausible):
center
tabularlcc
metric & standalone & training log \\
all MRR & 0.1710 & 0.1706 \\
unknown MRR & 0.1188 & 0.1189 \\
emerging MRR & 0.0977 & 0.0978 \\
tabular
center
Residuals are below 0.0005 and come from GPU reduction nondeterminism.
- **Protocol.** The filtered-minus-unfiltered difference is stable across runs (+0.005 to
+0.006), which is what lets us treat a protocol choice as a *bounded* explanation: it can
move a number by about half a point, and therefore cannot account for the 0.017 spread of
F1 on its own.

Step 3 is the one that caught F2. We recommend it as a default: a checkpoint must be able to
reproduce its own reported numbers from a fresh process.

## Recommendations

**For authors releasing TKG code.** 
- State the evaluation protocol explicitly (filtered/unfiltered), and assert it in a test.
- Build the tensor on the device first, then wrap it: `torch.empty(..., device=device)`
inside `nn.Parameter(...)`. Never call `.to()` on a `Parameter`.
- Ship a `check\_eval.py` that loads the released checkpoint and reproduces the table row.

**For reproducers.** 
- Compare against the *subset* the paper evaluates on, not the aggregate metric.
- Repeat one seed at least twice before quoting any variance. On this pipeline the fixed-seed
spread is as large as the across-seed spread, so three seeds are not three independent samples of
the same quantity — and a two-run comparison needs a difference of about 0.009 to mean
anything (F1).
- Verify the checkpoint reproduces its own numbers before trusting any new experiment.
- When a downstream paper reuses your code, your defects travel with it: the four unregistered
parameters of F2 are now in a second public repository.
- When a slice analysis suggests a fix, check first that the mechanism can fire on the dataset you
are testing it on. A monotone prior over staleness was never going to move a benchmark whose
median query is 19 days old (F5).

## Limitations

- One method. ICEWS14 carries the unexplained shortfall and gets seven runs; ICEWS05-15 is
reported with three and does not show it (Section 4, F1). ICEWS18 was excluded because it peaked
at 7,882 of 8,151 MiB and needed about 25 min per epoch, which is not viable on the
available hardware.
- The repair is established on one dataset. On ICEWS05-15 three paired seeds put both axes inside
the floor we pre-registered (Table tab:transfer), so the improvement is reported as
dataset-local; whether it appears on a third dataset is untested. The calibration half of the
composition does transfer, which is the opposite result and is reported as such.
- The AdaTKG comparison is with a number published by a third party, not with a run we performed.
We can audit their code and their reported configuration, and we did, but we cannot audit their
training logs, which they do not release. This is why F1 ends without an explanation rather than
with one.
- Single-seed runs for the split-ratio, slice and ablation experiments. The reproductions, the
protocol comparison and the F2 intervention use three or more runs; the ICEWS14 decay probe in F5
is a single run and is labelled as such in its table.
- The negative results in F2 and F5 concern specific interventions; other uses of parameter
registration or temporal structure may still help.
- We could not re-run published baselines: RE-GCN and TiPNN depend on DGL, and DGL's graphbolt
binary is compiled per PyTorch version (up to about 2.3), while sm\_120 requires PyTorch
≥ 2.7. This blocked any multi-method comparison.

## Artifacts

Everything needed to regenerate every number and figure in this paper:

center
tabularll
Artifact & File \\
Filtered evaluator (3 protocols, ablation, rank dump) & `eval\_filtered.py` \\
Builds every table in F1 from the raw outputs & `paper\_tables.py` \\
Per-epoch (valid, test) trajectories, F3 & `trajectory.py` \\
Staleness distribution behind F5 & `gap\_stats.py` \\
Evaluation driver for the secondary dataset & `eval\_0515\_all\_seeds.py` \\
Paired transfer table, Table tab:transfer & `eval\_ab\_0515.py` \\
Slice analysis & `slice\_analysis.py` \\
Builds `experiments.json` from raw outputs & `collect\_results.py` \\
Every number used in this paper & `experiments.json` \\
Number audit against the manuscript & `audit\_numbers.py` \\
Renders this  source to the Markdown twin & `tex2md.py` \\
Regenerates Figures fig:repro–fig:splits & `figures/make\_figures.py` \\
Minimal patches to the released code & `patches/transfir\_fixes.patch` \\
Raw per-run evaluation outputs & `results/` \\
tabular
center

## References

**[akrami2020realistic]** 
F. Akrami, M. S. Saeef, Q. Zhang, W. Hu, and C. Li.  Realistic re-evaluation of knowledge graph completion methods: An experimental study.  In *SIGMOD*, 2020.

**[bordes2013transe]** 
A. Bordes, N. Usunier, A. Garc\'ia-Dur\'an, J. Weston, and O. Yakhnenko.  Translating embeddings for modeling multi-relational data.  In *NeurIPS*, 2013.

**[dettmers2018conve]** 
T. Dettmers, P. Minervini, P. Stenetorp, and S. Riedel.  Convolutional 2D knowledge graph embeddings.  In *AAAI*, 2018.

**[dong2024tipnn]** 
H. Dong, P. Wang, M. Xiao, Z. Ning, P. Wang, and Y. Zhou.  Temporal inductive path neural network for temporal knowledge graph reasoning.  *Artificial Intelligence*, 2024.

**[galkin2024ultra]** 
M. Galkin, X. Yuan, H. Mostafa, J. Tang, and Z. Zhu.  Towards foundation models for knowledge graph reasoning.  In *ICLR*, 2024.

**[gastinger2023comparing]** 
J. Gastinger, T. Sztyler, L. Sharma, A. Schuelke, and H. Stuckenschmidt.  Comparing apples and oranges? On the evaluation of methods for temporal knowledge graph
forecasting.  In *ECML PKDD*, 2023.

**[han2020xerte]** 
Z. Han, P. Chen, Y. Ma, and V. Tresp.  Explainable subgraph reasoning for forecasting on temporal knowledge graphs.  In *ICLR*, 2020.

**[jin2020re]** 
W. Jin, M. Qu, X. Jin, and X. Ren.  Recurrent event network: Autoregressive structure inference over temporal knowledge graphs.  In *EMNLP*, 2020.

**[lee2023ingram]** 
J. Lee, C. Chung, and J. J. Whang.  InGram: Inductive knowledge graph embedding via relation graphs.  In *ICML*, 2023.

**[lee2026adatkg]** 
S. Lee, J. Seo, J. Lee, S. Yoo, M. Kim, T. Y. Lim, D. Kang, H. Choi, S. Lee, and W. Ahn.  AdaTKG: Adaptive memory for temporal knowledge graph reasoning.  In *KDD Workshop on Frontiers in Graph Machine Learning for the Large Model Era*, 2026.  Oral presentation. arXiv:2605.07121.

**[li2021regcn]** 
Z. Li, X. Jin, W. Li, S. Guan, J. Guo, H. Shen, Y. Wang, and X. Cheng.  Temporal knowledge graph reasoning based on evolutional representation learning.  In *SIGIR*, 2021.

**[li2022cen]** 
Z. Li, S. Guan, X. Jin, W. Peng, Y. Lyu, Y. Zhu, L. Bai, W. Li, J. Guo, and X. Cheng.  Complex evolutional pattern learning for temporal knowledge graph reasoning.  In *ACL*, 2022.

**[liu2022tlogic]** 
Y. Liu, Y. Ma, M. Hildebrandt, M. Joblin, and V. Tresp.  TLogic: Temporal logical rules for explainable link forecasting on temporal knowledge graphs.  In *AAAI*, 2022.

**[pineau2021improving]** 
J. Pineau, P. Vincent-Lamarre, K. Sinha, V. Larivi\`ere, A. Beygelzimer, F. d'Alch\'e-Buc, E. Fox,
and H. Larochelle.  Improving reproducibility in machine learning research (a report from the NeurIPS 2019
reproducibility program).  *JMLR*, 2021.

**[raff2019step]** 
E. Raff.  A step toward quantifying independently reproducible machine learning research.  In *NeurIPS*, 2019.

**[sun2020reevaluation]** 
Z. Sun, S. Vashishth, S. Sanyal, P. Talukdar, and Y. Yang.  A re-evaluation of knowledge graph completion methods.  In *ACL*, 2020.

**[zhao2026transfir]** 
Z. Zhao, Y. He, L. Wu, G. Tang, B. Lu, X. Gan, L. Fu, X. Wang, and C. Zhou.  Inductive reasoning for temporal knowledge graphs with emerging entities.  In *ICLR*, 2026. arXiv:2604.10164.

**[zhu2021nbfnet]** 
Z. Zhu, Z. Zhang, L.-P. Xhonneux, and J. Tang.  Neural Bellman-Ford networks: A general graph neural network framework for link prediction.  In *NeurIPS*, 2021.

## Per-seed metrics

Emerging-entity subset. U = released (raw) protocol, F = full-graph filtering. ICEWS14 has $n =
2,596 queries, ICEWS05-15 n = 4,000$.

| run | MRR | H@1 | H@3 | H@10 |
|---|---|---|---|---|
| μlticolumn5l*ICEWS14, released (U)* |
| 42 (first) | 0.1635 | 0.0809 | 0.1926 | 0.3324 |
| 42 (repeat 1) | 0.1616 | 0.0824 | 0.1930 | 0.3170 |
| 42 (repeat 2) | 0.1564 | 0.0797 | 0.1764 | 0.3136 |
| 1 | 0.1598 | 0.0809 | 0.1938 | 0.3128 |
| 2 | 0.1630 | 0.0851 | 0.1918 | 0.3124 |
| 3 | 0.1565 | 0.0817 | 0.1810 | 0.2989 |
| 4 | 0.1553 | 0.0782 | 0.1834 | 0.3012 |
| mean | 0.1594 ± 0.0034 | 0.0813 | 0.1874 | 0.3126 |
| μlticolumn5l*ICEWS14, full-graph (F)* |
| 42 (first) | 0.1700 | 0.0874 | 0.1976 | 0.3401 |
| 42 (repeat 1) | 0.1672 | 0.0871 | 0.1988 | 0.3232 |
| 42 (repeat 2) | 0.1621 | 0.0855 | 0.1826 | 0.3220 |
| 1 | 0.1647 | 0.0851 | 0.1965 | 0.3213 |
| 2 | 0.1691 | 0.0909 | 0.1980 | 0.3205 |
| 3 | 0.1621 | 0.0871 | 0.1895 | 0.3047 |
| 4 | 0.1603 | 0.0824 | 0.1895 | 0.3082 |
| mean | 0.1651 ± 0.0038 | 0.0865 | 0.1932 | 0.3200 |
| TransFIR paper | 0.1687 | — | 0.1935 | 0.3246 |
| AdaTKG Base [lee2026adatkg] | 0.1763 | — | 0.2096 | 0.3413 |

*ICEWS14, every run, both protocols.*

| run | MRR | H@1 | H@3 | H@10 |
|---|---|---|---|---|
| μlticolumn5l*ICEWS05-15, released (U)* |
| 42 | 0.2125 | 0.1297 | 0.2548 | 0.3688 |
| 1 | 0.2199 | 0.1350 | 0.2598 | 0.3787 |
| 2 | 0.2193 | 0.1355 | 0.2585 | 0.3787 |
| mean | 0.2172 ± 0.0041 | 0.1334 | 0.2577 | 0.3754 |
| μlticolumn5l*ICEWS05-15, full-graph (F)* |
| 42 | 0.2253 | 0.1458 | 0.2668 | 0.3720 |
| 1 | 0.2334 | 0.1507 | 0.2707 | 0.3860 |
| 2 | 0.2320 | 0.1510 | 0.2705 | 0.3840 |
| mean | 0.2302 ± 0.0043 | 0.1492 | 0.2693 | 0.3807 |
| TransFIR paper | 0.2204 | — | 0.2617 | 0.3827 |
| AdaTKG Base [lee2026adatkg] | 0.2177 | — | 0.2530 | 0.3708 |

*ICEWS05-15, every run, both protocols.*

## Reproduction timeline

For readers who want to gauge the effort: environment setup and the first successful run took roughly
four hours; the gap diagnosis (D2 in particular) took about two hours of targeted bisection with
per-tensor checksums; the full three-seed reproduction and the split/ablation experiments ran
overnight. Two system-level issues cost additional wall-clock time and are worth flagging: the
laptop suspended mid-run twice (adding about 3.7 hours), and ICEWS18 exceeded 96% of the 8\,GB
frame buffer, which we treat as an environmental rather than a methodological limit.

## Audited repositories

Static scan of 26 released TKG codebases. `–" means we found no filtering code in the
source; it is not proof of raw evaluation.

