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
# build a FAISS index once (FaissDenseRetriever.build), then:
traq collect  --task nq --model gpt-3.5 --set generation.backend=openai \
              --set retrieval.index_path=data/index/wiki
traq evaluate --task nq --model gpt-3.5 --alpha 0.2 --seed 15
traq plot     --task nq --model gpt-3.5
```

## Layout

```
configs/default.yaml        all knobs; override with --set key=value (dotted for nested)
src/traq/
  types.py                  RetrievalResult, GenerationResult, CalibrationExample, ...
  paths.py                  PROJECT_ROOT (override: TRAQ_HOME); no relative paths
  device.py                 device from config / TRAQ_DEVICE (no hard-coded GPU ids)
  data/                     DPR/BioASQ loaders, JSONL io (one file per task+model), fixture
  retrieval/                Retriever interface; FAISS+DPR; in-memory test retriever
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
  evaluation; the original used 0.5 when building true scores and 0.3 when evaluating.
- Weight search defaults to a deterministic grid; `weight_search=gp` uses scikit-optimize like the original.
- A question with no gold-answer generation gets generation true score 0 (the original crashed on `np.max([])`).

## Status / expected results

- ✅ Unit tests for the PAC bound and calibration, end-to-end smoke test (fixture, mock LLM, ~20 s),
  coverage-guarantee test over 10 seeds on a 400-question fixture.
- ⚠️ **Not yet done:** reproducing the paper's NQ/TriviaQA numbers. That needs the DPR index, an LLM
  (API key or GPU) and the original collected data; the original Google Drive archive was not
  available when this was written. Once collected, the expected check is empirical coverage ≥ 1 − α
  on the held-out split, as in the paper. Fill in the numbers here when you have run it.
- ⚠️ `FaissDenseRetriever`, `OpenAIBackend` and `HFBackend` are written against the library APIs but have
  not been run (no network/GPU in the build environment).

## Development

```bash
pre-commit install
ruff check . && ruff format --check . && pytest
```
CI (`.github/workflows/ci.yml`) runs the same on every push.
