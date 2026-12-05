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
   answers (rouge-1 F1 > 0.7); store cluster probabilities (= sample share) per passage.
2. **calibrate** — shuffle with `--seed`, split 30 % / 30 % / 40 %. On split 1 compute two
   thresholds: retrieval score of the gold passage, and probability of the matching answer cluster,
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
- PAC bound uses `scipy.stats.binom` (the original used a hand-rolled torch log-factorial sum and a
  bisection that could stop early). It is tested against brute force.
- The correctness threshold (rouge-1 ≥ `match_threshold`, default 0.3) is the same for calibration and
  evaluation by default; the original appears to have used a stricter value when calibrating
  (see `calib_match_threshold`).
- Weight search defaults to a deterministic grid; `weight_search=gp` uses scikit-optimize like the original.
- A question with no gold-answer generation gets generation true score 0 (the original crashed on `np.max([])`).

## Status / expected results

- ✅ Unit tests for the PAC bound and calibration, end-to-end smoke test (fixture, mock LLM, ~20 s),
  coverage-guarantee test over 10 seeds on a 400-question fixture.
- ✅ Ran on the paper's collected ChatGPT/NQ data (1004 questions; converted with
  `traq convert-legacy --task nq --model chatgpt --src <collected_data>`; unpickling is restricted to numpy types).
  5 seeds per alpha, test n≈402, mean coverage / mean set size, `(vN)` = runs out of 5 below 1−α:

  | alpha | paper Bonf | ours Bonf (same match thr) | ours Bonf (calib 0.5) | paper PAC-TRAQ | ours PAC-TRAQ (same) | ours PAC-TRAQ (calib 0.5) |
  |---|---|---|---|---|---|---|
  | 0.1 | 0.947 / 9.3 | 0.909 / 6.4 | 0.954 / 21.8 | 0.964 / 10.9 | 0.932 / 6.8 (v0) | 0.954 / 19.8 (v0) |
  | 0.2 | 0.873 / 5.7 | 0.825 / 4.4 | 0.909 / 10.0 | 0.925 / 6.7 | 0.843 / 4.8 (v0) | 0.953 / 9.1 (v0) |
  | 0.3 | 0.814 / 4.3 | 0.737 / 3.3 | 0.850 / 6.1 | 0.868 / 4.9 | 0.751 / 3.6 (v2) | 0.914 / 6.1 (v0) |
  | 0.4 | 0.776 / 3.6 | 0.664 / 2.6 | 0.805 / 4.5 | 0.801 / 4.0 | 0.678 / 2.8 (v1) | 0.844 / 4.8 (v0) |
  | 0.5 | 0.733 / 3.2 | 0.590 / 2.0 | 0.742 / 3.5 | 0.762 / 3.4 | 0.596 / 2.3 (v0) | 0.769 / 3.8 (v0) |

  Paper numbers are from `collected_results/chatgpt_results.txt` (5 seeds). Vanilla top-1 coverage is 0.68–0.70 in both.
- ⚠️ **Not an exact reproduction.** Coverage ≥ 1−α is met on average everywhere and the PAC variants are the most
  conservative, as in the paper, but set sizes differ. The original calibrated "correct" answers with a different
  (stricter) matching rule than it evaluated with; I could not recover it exactly. Using one rule everywhere
  (`calib_match_threshold=null`) gives smaller sets but PAC-TRAQ undershoots 1−α in 3 of 25 runs (alpha 0.3/0.4);
  `calib_match_threshold=0.5` never undershoots but sets are ~1.5–2× the paper's at small alpha. Resolving this needs the
  original collection script's exact scoring threshold, so the plan's "matching the original results" exit criterion is
  still open.
  **Decision:** the default is one rule everywhere (`match_threshold=0.3`), because the original `run/collect`
  scripts were not available to recover the stricter calibration rule. Known consequence: PAC-TRAQ can undershoot
  1−α in individual runs at larger alpha. Set `calib_match_threshold=0.5` for the conservative behavior.
- ⚠️ `traq build-index`, `FaissDenseRetriever`, `OpenAIBackend` and `HFBackend` are written against the library APIs but have
  not been run (no network/GPU in the build environment).

## Development

```bash
pre-commit install
ruff check . && ruff format --check . && pytest
```
CI (`.github/workflows/ci.yml`) runs the same on every push.
