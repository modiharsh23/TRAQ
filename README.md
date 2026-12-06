# TRAQ — Trustworthy Retrieval-Augmented QA

TRAQ wraps a retriever + LLM in **conformal prediction**. Instead of one answer it returns a
*set* of answers that contains a correct one with probability ≥ 1 − α. The error budget α is
split (Bonferroni) between the retriever and the generator, and an optional **PAC** correction
(`calibration/pac.py`) makes the guarantee hold with probability ≥ 1 − δ over the calibration set.

This is a clean rebuild of the original TRAQ code (Phase 1 of `../plan.md`).

## Quickstart

```bash
pip install -e ".[dev,plot]"        # core + tests
traq evaluate --task fixture --alpha 0.2 --seed 15
```

`--task fixture` uses a tiny synthetic dataset with a mock retriever and mock LLM, so it needs
no data, GPU or API key. It collects the data on first use, then calibrates and evaluates
five methods: **vanilla** (top-1, uncalibrated), **bonf**, **traq** (tuned split), and the PAC
variants **pac_bonf**, **pac_traq**. Works from any directory.

### Real data (NQ / TriviaQA / SQuAD)

```bash
pip install -e ".[retrieval,openai]"          # or .[llama] for open models
cp .env.example .env                           # add OPENAI_API_KEY
python scripts/download_data.py --task nq      # DPR dev set, sha256-pinned in data/checksums.json

# 1. build a FAISS index (embeds passages with DPR; use a GPU for anything big)
traq build-index --task nq --from-dpr --limit 500      # laptop-scale: passages from 500 dev questions
#   or your own corpus:  traq build-index --task nq --passages my_passages.jsonl   # {"id","text"} per line (or DPR .tsv)

# 2. collect: retrieve, sample answers per passage, cluster -> data/collected/nq__<model>.jsonl
traq collect  --task nq --model gpt-3.5 --limit 500 --set generation.backend=openai
# 3. calibrate + evaluate, then plot
traq evaluate --task nq --model gpt-3.5 --alpha 0.2 --seed 15
traq plot     --task nq --model gpt-3.5
```

`--from-dpr` pools the positive/negative passages shipped in the DPR dev file, so it is a small corpus
and absolute retrieval numbers will not match the paper's (which used the 21M-passage Wikipedia dump). Use
`--passages` with the full Wikipedia TSV (`psgs_w100.tsv`) to match it; that needs a GPU and several hours.
Cost warning: `collect` makes (questions x top_k) LLM calls with `n_samples` samples each; try `--limit 20` first.
To use the paper's already-collected data instead, convert it: `traq convert-legacy --task nq --model chatgpt --src <collected_data>`.

## Layout

```
configs/default.yaml        all knobs; override with --set key=value (dotted for nested)
src/traq/
  types.py                  RetrievalResult, GenerationResult, CalibrationExample, ...
  paths.py                  PROJECT_ROOT (override: TRAQ_HOME); no relative paths
  device.py                 device from config / TRAQ_DEVICE (no hard-coded GPU ids)
  data/                     DPR/BioASQ loaders, JSONL io (one file per task+model), fixture
  retrieval/                Retriever interface; FAISS+DPR (+ index builder); in-memory test retriever
  generation/               LLMBackend interface; OpenAI, HF/Llama-2, mock
  calibration/              pac.py, conformal.py (threshold), bonferroni.py (split search)
  evaluation/               matching (rouge), metrics, runner (all methods), plot
  collect.py                retrieve -> sample answers per passage -> cluster -> JSONL
  cli.py                    traq collect | calibrate | evaluate | plot
scripts/download_data.py    download + checksum verification
tests/                      PAC bound, calibration, io, end-to-end smoke
```

## How it works

1. **collect** — retrieve top-k passages; sample `n` answers per passage; cluster near-duplicate
   answers (rouge-1 F1 > 0.7); store cluster probabilities (= sample share) per passage. Like the
   original, it also samples `n` answers with the top retrieved *gold* passage as context; the
   probability of the best correct cluster there is the question's **generation score**
   (`gold_true_score`). Questions whose gold passage was not retrieved, or whose gold-context answers
   are all wrong, are dropped (`collect.drop_infeasible`), so the guarantee is *conditional on
   feasible questions*, as in the paper.
2. **calibrate** — shuffle with `--seed`, split 30 % / 30 % / 40 %. On split 1 compute two
   thresholds: retrieval score of the gold passage, and the generation score above,
   each at quantile α_r, α_g (α_r + α_g = α). TRAQ picks the split weight that minimises set size
   on split 2. With PAC, each α is replaced by the largest empirical error allowed by the
   binomial bound at confidence δ/2.
3. **evaluate** — on the test split, the answer set is every cluster with probability ≥ the generation
   threshold from every passage scoring ≥ the retrieval threshold. Reports coverage and mean set size.

If the PAC bound is infeasible for a component (calibration set too small for that α, δ), the
component's threshold falls back to "accept everything", which is safe but gives large sets;
`<method>_feasible` in the results flags it.

## Differences from the original code

- One `LLMBackend` interface instead of three copy-pasted scripts; one JSONL per (task, model)
  instead of ~20 pickles; typed dataclasses instead of a 21-tuple.
- PAC bound uses `scipy.stats.binom` instead of a hand-rolled torch log-factorial sum and bisection. The
  original has a bug: `log_n_choose_k(n, 0)` returns `tensor(1)` instead of log 1 = 0, inflating the k = 0 term
  by e, which makes it slightly over-conservative for tiny k. We verified the original equals the
  "correct bound + that bug" on 280 (eps, delta, n) cases and equals ours at the operating points used on NQ
  (n = 301, eps = alpha/2); they differ only for very small n·eps (k ≤ 1), where ours is the exact bound.
- One correctness rule everywhere: rouge-1 F1 ≥ `match_threshold` (0.3), which is what the original collection
  scripts used (`processing_answers(..., threshold=0.3)`). `calib_match_threshold` exists only for experiments.
- Converting the paper's pickles regroups each passage's answers by cluster, so the within-passage answer
  order that the order-dependent keyword clustering sees can differ slightly. Effect on mean set size ≈ 0.6 %,
  none on coverage (checked against the original `evaluate` on identical thresholds).
- Weight search defaults to a deterministic grid; `weight_search=gp` uses scikit-optimize like the original.
- Data without a stored gold-context score (e.g. a custom `collect --set collect.gold_context=false`) falls back to the
  max probability of a correct cluster among the retrieved passages, which is more lenient than the paper's definition.

## Status / expected results

- ✅ Unit tests for the PAC bound and calibration, end-to-end smoke test (fixture, mock LLM, ~20 s),
  coverage-guarantee test over 10 seeds on a 400-question fixture.
- ✅ **Reproduces the paper's NQ/ChatGPT results.** Run on the paper's collected data (1004 questions; `traq
  convert-legacy --task nq --model chatgpt --src <collected_data>`, which also reads each question's stored
  gold-context score). 5 seeds per alpha, test n ≈ 402; mean coverage / mean set size; paper numbers from
  `collected_results/chatgpt_results.txt`. No run fell below 1−α for any method.

  | alpha | method | paper | ours |
  |---|---|---|---|
  | 0.1 | Bonf / PAC-TRAQ | 0.947 / 9.3 · 0.964 / 10.9 | 0.947 / 12.2 · 0.975 / 11.9 |
  | 0.2 | Bonf / PAC-TRAQ | 0.873 / 5.7 · 0.925 / 6.7 | 0.883 / 6.4 · 0.924 / 6.5 |
  | 0.3 | Bonf / PAC-TRAQ | 0.814 / 4.3 · 0.868 / 4.9 | 0.816 / 4.4 · 0.871 / 5.3 |
  | 0.4 | Bonf / PAC-TRAQ | 0.776 / 3.6 · 0.801 / 4.0 | 0.770 / 3.6 · 0.809 / 4.1 |
  | 0.5 | Bonf / PAC-TRAQ | 0.733 / 3.2 · 0.762 / 3.4 | 0.702 / 3.0 · 0.755 / 3.5 |

  Coverage is within ≈ 0.01 of the paper for α ≤ 0.4 (≈ 0.03 for non-PAC Bonf at α = 0.5); set sizes are within
  ≈ 10 % for α ≥ 0.2. Larger gaps at α = 0.1 (e.g. PAC-Bonf 21.4 vs 12.3) are not explained; the original's exact
  seeds are unknown, and the paper's per-seed spread is large there. Vanilla top-1 coverage 0.68 vs 0.70.
- ✅ Verified against the original code, run side by side on the real data: `compute_threshold` identical; keyword
  clustering identical on 144 real answer sets; `evaluate` coverage identical at the thresholds tried.
- ✅ Other collected variants convert: ChatGPT NQ / TriviaQA / SQuAD (TriviaQA and SQuAD need
  `--gold-from <biencoder-<task>-dev.json>` since gold answers are not stored), few-shot variants, and open-source
  (Llama-2) data via `--prefix opensource`. BioASQ is **not** supported by the converter (different stored layout).
- ⚠️ Not ported from the original: the NLI (DeBERTa) semantic clustering and few-shot prompt variants of
  `traq_chatgpt_semantic.py`; the "uncertain" (`*_unc`) analysis; Llama-2 / DPR / confidence-predictor fine-tuning
  (`run/llama2_ft`, `run/dpr_ft`, `run/conf_pred_ft`) -- these are Phase 2 items.
- ⚠️ `traq build-index`, `FaissDenseRetriever`, `OpenAIBackend` and `HFBackend` are written against the library APIs but have
  not been run (no network/GPU in the build environment).

## Development

```bash
pre-commit install
ruff check . && ruff format --check . && pytest
```
CI (`.github/workflows/ci.yml`) runs the same on every push.
