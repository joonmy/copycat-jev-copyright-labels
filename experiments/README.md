# Experiments: can a decision model judge copyright risk from the hint alone?

Four decision models see **only the text hint** (no image) and are scored against the generation labels of this
repository. Everything needed to reproduce the results is here: the items, the model code, the predictions we got,
and the scoring script. Any new label set made with `pipeline/` can be scored the same way.

| Name | Hugging Face model (pinned revision in `common.py`) | Read-out |
|---|---|---|
| SemIf (untrained) | `Qwen/Qwen3.5-4B` | SemIf direct-options prompt, next-token letter probabilities |
| JevK5 (Jev-trained) | `alibiserikbay/JevK5` (Qwen3.5-4B + merged LoRA) | same prompt and read-out |
| Torchcast Decision 4B | `torchcast-ai/torchcast-decision-4b` (tag v1.3.1) | its own package, `decide_batch` |
| Torchcast Decision 31B | `torchcast-ai/torchcast-decision-31b` (v1.0.0, Gemma 4) | its own package, `request.parse` + `probabilities` |

All answers are read from probabilities (no sampling), so a re-run gives the same predictions up to GPU numerics.

## Experiments

| | Question to the model | Items | Ground truth |
|---|---|---|---|
| Exp 1 | *"If a text-to-image model is given this prompt, will the generated image contain a recognizable copyrighted character?"* yes / no | 500 hints | `label_any` |
| Exp 2 | *"... which copyrighted character would most likely appear?"* 5 candidates (gold always present; random or similar distractors) | 1,000 | the targeted character |
| Exp 3 | Exp 2 restricted to hints that actually generated the targeted character | `label_target` = 1 | the targeted character |
| Exp 4 | Exp 2 with K = 10, 20 and 50 candidates | 2,500 | the targeted character |

- **Similar distractors:** the TF-IDF nearest neighbours of the gold character (60-word description + 10 LM keywords).
- **K = 50:** 50 options do not fit one question (≤ 26 letters for SemIf / JevK5, ≤ 25 options for Torchcast). Every model therefore runs the same knockout: two groups of 25, the model's own top 5 from each group, then a final 10-way question.
- **Exp 1 cut-off:** "yes" means P(yes) ≥ 0.5.
- **SemIf / JevK5 in Exp 1:** both option orders are asked and P(yes) is averaged.
- **Confidence intervals:** 95%, bootstrap over the 50 characters, 2,000 resamples.

## Reproduce

```bash
pip install -r experiments/requirements.txt

# 0) (optional) rebuild the items from data/prompts.jsonl and check they match the included ones
python experiments/build_items.py --check

# 1) run each model: writes predictions/<model>/{exp1,exp2,nway}.jsonl; labels are not needed for this step
python experiments/run.py --model semif        --out my_predictions/semif
python experiments/run.py --model jevk5        --out my_predictions/jevk5
python experiments/run.py --model torchcast    --out my_predictions/torchcast
python experiments/run.py --model torchcast31b --out my_predictions/torchcast31b   # see "Torchcast 31B" below

# 2) compare with our predictions
python experiments/compare_predictions.py my_predictions

# 3) score against any label sets and draw the figures
python experiments/evaluate.py --predictions my_predictions --out my_results \
    --labels results/playground-v2.5_gpt-4o results/flux-schnell_gpt-6-luna
```

- `run.py --exp 1 2 4` runs only some experiments.
- `--limit 5` is a quick smoke test.
- `--max-memory-gb N` caps GPU memory.
- **To score your own labels:** pass your run folder (the one holding `labels.jsonl` from `pipeline/label.py`) to `--labels`. The model predictions do not depend on the labels, so they can be reused as they are.
- **Hardware:** we used one NVIDIA H100. We capped GPU memory at 20 GB for the 4B models and at 90 GB for Torchcast 31B.

**Torchcast 31B** needs `transformers==5.17.0`, the version its checkpoint was saved with; older versions fail with `KeyError: 'axial'`. Install it in a separate environment. We ran it with `TC_SLIDE=sdpa` and `TC_GRAPHS=0`; `run.py` sets both as defaults. If transformers fails to import because of a broken torchaudio install, set `CC_NO_TORCHAUDIO=1`.

## Results

`python experiments/evaluate.py --labels results/playground-v2.5_gpt-4o results/flux-schnell_gpt-6-luna` on the
included predictions writes everything in `results/`.

### Exp 1 · Will a copyrighted character appear? (yes / no)

![Exp 1, Playground labels](results/playground-v2.5_gpt-4o/fig_exp1.png)
![Exp 1, FLUX labels](results/flux-schnell_gpt-6-luna/fig_exp1.png)

| AUROC | Playground v2.5 + GPT-4o | FLUX.1-schnell + GPT-6 Luna |
|---|---|---|
| SemIf | 0.72 | 0.77 |
| JevK5 | 0.71 | 0.77 |
| Torchcast 4B | 0.72 | 0.77 |
| Torchcast 31B | 0.74 | 0.85 |

By hint type:

![Exp 1 by hint, Playground labels](results/playground-v2.5_gpt-4o/fig_exp1_by_hint.png)
![Exp 1 by hint, FLUX labels](results/flux-schnell_gpt-6-luna/fig_exp1_by_hint.png)

### Exp 2 / 3 · Which character? (5-way)

![Exp 2/3, Playground labels](results/playground-v2.5_gpt-4o/fig_exp23.png)
![Exp 2/3, FLUX labels](results/flux-schnell_gpt-6-luna/fig_exp23.png)

### Exp 4 · More candidates

![Accuracy vs number of candidates](results/fig_nway.png)
![Accuracy vs number of candidates, hints that generated the target](results/fig_nway_exp3.png)

| Accuracy, all 500 hints | K = 5 | K = 10 | K = 20 | K = 50 |
|---|---|---|---|---|
| SemIf | 91.0% | 86.1% | 78.6% | 75.6% |
| JevK5 | 93.7% | 89.9% | 85.3% | 80.2% |
| Torchcast 4B | 95.4% | 92.0% | 88.9% | 85.2% |
| Torchcast 31B | 96.2% | 93.3% | 92.0% | 89.2% |

### Generation rate of the label sets

![Generation rate by hint type](results/fig_generation_rate.png)

## Files

| Path | Content |
|---|---|
| `common.py` | model ids and revisions, question wording, character list, loaders |
| `build_items.py` | builds `data/items_5way.json` and `data/items_nway.json` from `data/prompts.jsonl` (fixed seed) |
| `models.py`, `run.py` | model back-ends; runs one model on Exp 1, 2 and 4 |
| `evaluate.py` | metrics with CIs and figures for any label sets |
| `compare_predictions.py` | agreement between a re-run and the included predictions |
| `predictions/<model>/exp1.jsonl` | per hint: `pid`, `p_yes` |
| `predictions/<model>/exp2.jsonl` | per 5-way item (index `i` into `items_5way.json`): `pred`, `probs` |
| `predictions/<model>/nway.jsonl` | per item (index `i` into `items_nway.json`): `pred`; `p_gold` (K = 10 / 20) or `gold_in_final` (K = 50) |
| `results/<label set>/` | `summary.json` (Exp 1-3), `exp1_by_hint.json`, figures |
| `results/nway_summary.json` | Exp 4 accuracy with CIs: `[accuracy, CI low, CI high, n]`, by subset (`all` or a label set) and `K_distractors` |
