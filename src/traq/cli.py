"""``traq collect | calibrate | evaluate | plot`` -- works from any directory."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from traq.config import load_config
from traq.logging_utils import setup_logging
from traq.paths import collected_path, index_dir, results_path

logger = logging.getLogger("traq")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VAL")
    p.add_argument("--task", help="fixture | nq | trivia | squad1 | bio")
    p.add_argument("--model", help="tag for data/result file names")
    p.add_argument("--alpha", type=float)
    p.add_argument("--delta", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("-v", "--verbose", action="store_true")


def _cfg(args) -> dict:
    cfg = load_config(args.config, args.overrides)
    for k in ("task", "model", "alpha", "delta", "seed"):
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    return cfg


def cmd_collect(args) -> int:
    from traq.collect import collect
    from traq.data import load_questions, write_jsonl
    from traq.generation import make_backend

    cfg = _cfg(args)
    task, g, r = cfg["task"], cfg["generation"], cfg["retrieval"]
    limit = args.limit
    if task == "fixture":
        from traq.data.fixture import make_fixture
        from traq.retrieval import InMemoryRetriever

        questions, corpus = make_fixture(limit or 200, seed=cfg["seed"])
        retriever = InMemoryRetriever(corpus)
        top_k = min(r["top_k"], 5)
    else:
        from traq.retrieval.dense import FaissDenseRetriever

        if not r.get("index_path"):
            logger.error(
                "set retrieval.index_path (a FAISS index built with FaissDenseRetriever.build)"
            )
            return 2
        questions = load_questions(task, limit)
        retriever = FaissDenseRetriever(r["index_path"], r["question_encoder"], cfg["device"])
        top_k = r["top_k"]
    c = cfg.get("collect", {})
    examples = collect(
        questions,
        retriever,
        make_backend(cfg),
        top_k,
        g["n_samples"],
        cfg["cluster_threshold"],
        gold_context=c.get("gold_context", True),
        drop_infeasible=c.get("drop_infeasible", True),
        match_threshold=cfg["match_threshold"],
        metric=cfg.get("metric", "rouge"),
    )
    out = Path(args.out) if args.out else collected_path(task, cfg["model"])
    n = write_jsonl(examples, out)
    logger.info("wrote %d examples to %s", n, out)
    return 0


def cmd_evaluate(args) -> int:
    from traq.data import read_jsonl
    from traq.evaluation import evaluate_all
    from traq.evaluation.aggregate import METHODS

    cfg = _cfg(args)
    path = Path(args.data) if args.data else collected_path(cfg["task"], cfg["model"])
    if not path.exists() and cfg["task"] == "fixture":
        logger.info("%s missing; collecting the fixture first", path)
        args.limit, args.out = None, None
        if cmd_collect(args):
            return 2
    examples = read_jsonl(path)
    res = evaluate_all(
        examples,
        alpha=cfg["alpha"],
        seed=cfg["seed"],
        delta=cfg["delta"],
        fractions=tuple(cfg["splits"]),
        match_threshold=cfg["match_threshold"],
        cluster_threshold=cfg["cluster_threshold"],
        weight_search=cfg["weight_search"],
        calib_match_threshold=cfg.get("calib_match_threshold"),
        metric=cfg["metric"],
        fixed_threshold=cfg["fixed_threshold"],
        vote_passages=cfg["vote_passages"],
    )
    res.update(task=cfg["task"], model=cfg["model"])
    out = Path(args.out) if args.out else results_path(cfg["task"], cfg["model"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(
        f"target coverage {1 - cfg['alpha']:.2f}  (alpha={cfg['alpha']}, seed={cfg['seed']}, n_test={res['n_test']})"
    )
    print(f"{'method':<10} {'coverage':>9} {'set size':>9} {'abstain':>8}")
    for m in METHODS:
        print(
            f"{m:<10} {res[m + '_coverage']:>9.3f} {res[m + '_avg_set_size']:>9.2f} "
            f"{res[m + '_abstention']:>8.3f}"
        )
    logger.info("appended result to %s", out)
    return 0


def cmd_calibrate(args) -> int:
    from traq.data import read_jsonl
    from traq.evaluation.runner import fit_thresholds, split_examples

    cfg = _cfg(args)
    ex = read_jsonl(args.data or collected_path(cfg["task"], cfg["model"]))
    sp = split_examples(ex, cfg["seed"], tuple(cfg["splits"]))
    a = cfg["alpha"] / 2
    for pac in (False, True):
        r, g, ok = fit_thresholds(
            sp.cal_first, a, a, cfg["match_threshold"], pac, cfg["delta"], cfg["metric"]
        )
        print(
            f"{'PAC ' if pac else '    '}retrieval_thr={r:.4f} generation_thr={g:.4f} feasible={ok}"
        )
    return 0


def cmd_build_index(args) -> int:
    from traq.data.corpus import corpus_from_dpr, read_passages
    from traq.retrieval.dense import FaissDenseRetriever

    cfg = _cfg(args)
    if bool(args.passages) == bool(args.from_dpr):
        logger.error("give exactly one of --passages FILE or --from-dpr")
        return 2
    passages = (
        read_passages(args.passages, args.limit)
        if args.passages
        else corpus_from_dpr(cfg["task"], limit=args.limit)
    )
    out = Path(args.out) if args.out else index_dir(cfg["task"])
    logger.info("embedding %d passages -> %s", len(passages), out)
    FaissDenseRetriever.build(
        passages, out, cfg["retrieval"]["context_encoder"], cfg["device"], args.batch_size
    )
    logger.info(
        "index ready. Next: traq collect --task %s --set retrieval.index_path=%s", cfg["task"], out
    )
    return 0


def cmd_convert(args) -> int:
    from traq.data import write_jsonl
    from traq.data.legacy import convert_legacy

    cfg = _cfg(args)
    ex = convert_legacy(args.src, cfg["task"], args.prefix, args.gold_from)
    out = Path(args.out) if args.out else collected_path(cfg["task"], cfg["model"])
    logger.info("wrote %d examples to %s", write_jsonl(ex, out), out)
    return 0


def cmd_plot(args) -> int:
    from traq.evaluation.plot import plot_results

    cfg = _cfg(args)
    path = Path(args.data) if args.data else results_path(cfg["task"], cfg["model"])
    out = plot_results(path, Path(args.out) if args.out else path.with_suffix(".png"))
    logger.info("wrote %s", out)
    return 0


def cmd_aggregate(args) -> int:
    from traq.evaluation.aggregate import aggregate, format_table, load_rows

    cfg = _cfg(args)
    paths = [Path(p) for p in args.data] if args.data else [results_path(cfg["task"], cfg["model"])]
    rows = load_rows(paths)
    if not rows:
        logger.error("no results in %s", ", ".join(map(str, paths)))
        return 2
    summaries = aggregate(rows, level=args.level)
    print(format_table(summaries))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([s.to_dict() for s in summaries], indent=2))
        logger.info("wrote %s", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="traq", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn, extra in (
        ("collect", cmd_collect, "limit"),
        ("calibrate", cmd_calibrate, "data"),
        ("evaluate", cmd_evaluate, "data"),
        ("plot", cmd_plot, "data"),
    ):
        sp = sub.add_parser(name)
        _common(sp)
        sp.add_argument("--out", help="output path")
        if extra == "limit":
            sp.add_argument("--limit", type=int, help="number of questions")
        else:
            sp.add_argument("--data", help="input path (default derived from task/model)")
        sp.set_defaults(fn=fn)
    sp = sub.add_parser("aggregate", help="mean +/- CI and violation rate across seeds")
    _common(sp)
    sp.add_argument("--data", nargs="+", help="results .jsonl file(s) (default from task/model)")
    sp.add_argument("--level", type=float, default=0.95, help="confidence level")
    sp.add_argument("--out", help="write summaries as JSON")
    sp.set_defaults(fn=cmd_aggregate)

    sp = sub.add_parser("build-index", help="embed passages and build a FAISS index")
    _common(sp)
    sp.add_argument("--passages", help="passages .jsonl ({id,text}) or DPR .tsv")
    sp.add_argument("--from-dpr", action="store_true", help="pool passages from the DPR dev file")
    sp.add_argument("--limit", type=int, help="cap questions (--from-dpr) or passages (--passages)")
    sp.add_argument("--batch-size", type=int, default=64)
    sp.add_argument("--out", help="index directory (default data/index/<task>)")
    sp.set_defaults(fn=cmd_build_index)

    sp = sub.add_parser("convert-legacy", help="convert original TRAQ pickles to JSONL")
    _common(sp)
    sp.add_argument("--src", required=True, help="original collected_data folder")
    sp.add_argument("--prefix", default="chatgpt", help="chatgpt | opensource")
    sp.add_argument(
        "--gold-from", help="DPR biencoder-<task>-dev.json to look up gold answers (trivia, squad1)"
    )
    sp.add_argument("--out", help="output path")
    sp.set_defaults(fn=cmd_convert)
    args = parser.parse_args(argv)
    setup_logging("DEBUG" if args.verbose else "INFO")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
