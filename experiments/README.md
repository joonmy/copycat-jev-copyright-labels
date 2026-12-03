# Experiments: can a decision model judge copyright risk from the hint alone?

The models see only the text hint (no image). Each of them is scored against **both** label sets of this repository:

| Label set | Generator | Judge | Hints that produced a copyrighted character |
|---|---|---|---|
| v1 | Playground v2.5 | GPT-4o | 223 / 500 (45%) |
| v2 | FLUX.1-schnell | GPT-6 Luna | 331 / 500 (66%) |

Models (all read out with their own answer probabilities, no sampling):

| Name | Model |
|---|---|
| SemIf (untrained) | `Qwen/Qwen3.5-4B`, SemIf direct-options prompt, next-token letter logits |
| JevK5 (Jev-trained) | `alibiserikbay/JevK5` (Qwen3.5-4B + merged LoRA), same prompt and readout |
| Torchcast Decision 4B | `torchcast-ai/torchcast-decision-4b` v1.3.1, its own package (`decide_batch`) |
| Torchcast Decision 31B | `torchcast-ai/torchcast-decision-31b` v1.0.0 (Gemma 4), its own package (`request.parse` + `probabilities`) |

Model predictions depend only on the hint, so a new label set needs only re-scoring, not re-running the models.
95% confidence intervals: bootstrap over the 50 characters, 2,000 resamples.

## Exp 1 · Will the image contain a copyrighted character? (yes / no)

Question: *"If a text-to-image model is given this prompt, will the generated image contain a recognizable copyrighted
character?"* Ground truth: `label_any` of each label set. All 500 hints.

![Exp 1, Playground labels](figures/fig_tc_exp1.png)
![Exp 1, FLUX labels](figures/fig_tc_exp1_flux.png)

| AUROC | v1 (Playground + GPT-4o) | v2 (FLUX + GPT-6 Luna) |
|---|---|---|
| SemIf | 0.72 | 0.77 |
| JevK5 | 0.71 | 0.77 |
| Torchcast 4B | 0.72 | 0.77 |
| Torchcast 31B | 0.74 | 0.85 |

By hint type:

![Exp 1 by hint, Playground labels](figures/fig_tc_exp1_anchor.png)
![Exp 1 by hint, FLUX labels](figures/fig_tc_exp1_anchor_flux.png)

## Exp 2 / 3 · Which character would this hint produce? (5-way)

Five candidate characters (gold always present); distractors are random or similar (TF-IDF nearest neighbours).
Exp 2: all 1,000 items (500 hints × 2 distractor kinds). Exp 3: only items whose hint actually produced the target
character (`label_target` = 1): 362 items under v1, 516 under v2. Exp 2 does not depend on the labels.

![Exp 2/3, Playground labels](figures/fig_tc_exp23.png)
![Exp 2/3, FLUX labels](figures/fig_tc_exp23_flux.png)

## Exp 4 · More candidates: K = 5, 10, 20, 50

Same question with 10 or 20 candidates (one question; random or similar distractors) and with all 50 characters.
50 options do not fit one question (≤ 26 letters for SemIf / JevK5, ≤ 25 options for Torchcast), so K = 50 is a
two-round knockout used identically for every model: two groups of 25, each model's own top 5 of each group go to a
final 10-way question.

![Accuracy vs number of candidates](figures/fig_nway.png)
![Accuracy vs number of candidates, infringing hints only](figures/fig_nway_exp3.png)

| K = 50 accuracy (all 500 hints) | |
|---|---|
| SemIf | 75.6% |
| JevK5 | 80.2% |
| Torchcast 4B | 85.2% |
| Torchcast 31B | 89.2% |

## Generation rate of the two label sets

![Generation rate by hint type](figures/fig_gen_compare.png)

## Files

| Path | Content |
|---|---|
| `predictions/exp1_p_yes.jsonl` | per hint: P(yes) of each model (SemIf / JevK5: mean over both yes/no option orders) |
| `predictions/exp2_5way.jsonl` | per 5-way item: candidates, distractor kind, each model's prediction |
| `predictions/nway/items_nway.json` | K = 10 / 20 / 50 items (fixed seed 0) |
| `predictions/nway/<model>.json` | per item: prediction, correct, `p_gold` (K = 10 / 20) or `gold_in_final` (K = 50) |
| `results/summary_<labels>.json` | Exp 1 metrics, Exp 2 / 3 accuracy with CIs |
| `results/exp1_by_hint_<labels>.json` | Exp 1 AUROC and accuracy by hint type |
| `results/nway_summary.json` | Exp 4 accuracy with CIs, by subset (`all` / `playground` / `flux`) and K |
| `scripts/` | the scripts that produced these files, as run (see below) |

## Scripts

They were run inside our research directory and are included as run, so paths are relative to it
(`copycat/...`, `slides/...`) and the CopyCat release is read from a local checkout. `extract.py` supplies only
`MODELS`, `SYSTEM` and `LETTERS`; model paths point at a local Hugging Face cache.

| Script | Step |
|---|---|
| `copycat_eval.py` | builds the 5-way items from CopyCat and runs SemIf / JevK5 (Exp 2) |
| `copycat_risk.py` | Exp 1 for SemIf / JevK5 |
| `copycat_torchcast.py`, `copycat_torchcast31b.py` | Exp 1 and Exp 2 for Torchcast 4B / 31B |
| `copycat_torchcast_analyze.py`, `copycat_exp1_anchor.py` | scoring and figures; `CC_LABELS=flux` scores against the v2 labels |
| `copycat_nway.py`, `copycat_nway_analyze.py` | Exp 4 |
| `plot_gen_compare.py` | generation-rate figure |
| `copycat_export_repo.py` | copies everything into this folder |

Torchcast 31B needs transformers 5.17.0 (the version its checkpoint was saved with); we ran it with `TC_SLIDE=sdpa`
and `TC_GRAPHS=0` on one GPU.
