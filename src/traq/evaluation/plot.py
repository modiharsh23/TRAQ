from __future__ import annotations

from pathlib import Path

from traq.evaluation.aggregate import METHODS, aggregate, load_rows


def plot_results(results: Path, out: Path) -> Path:
    """Coverage, set size and violation rate vs alpha, with 95% intervals across seeds."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = aggregate(load_rows([results]))
    # one panel set per config would be unreadable; plot the config with the most runs
    cfgs: dict[tuple, int] = {}
    for s in summaries:
        cfgs[tuple(s.config.items())] = cfgs.get(tuple(s.config.items()), 0) + s.n_seeds
    best = max(cfgs, key=cfgs.get)  # type: ignore[arg-type]
    summaries = [s for s in summaries if tuple(s.config.items()) == best]

    alphas = sorted({s.alpha for s in summaries})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = (
        ("cov", "coverage", "cov_lo", "cov_hi"),
        ("size", "avg answer-set size", "size_lo", "size_hi"),
        ("violation_rate", "violation rate (coverage < 1-alpha)", "viol_lo", "viol_hi"),
    )
    for m in METHODS:
        ss = sorted((s for s in summaries if s.method == m), key=lambda s: s.alpha)
        if not ss:
            continue
        xs = [s.alpha for s in ss]
        for ax, (key, label, lo, hi) in zip(axes, panels):
            mean_attr = key if key == "violation_rate" else f"{key}_mean"
            ys = [getattr(s, mean_attr) for s in ss]
            err = [
                [max(0.0, y - getattr(s, lo)) for y, s in zip(ys, ss)],
                [max(0.0, getattr(s, hi) - y) for y, s in zip(ys, ss)],
            ]
            ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3, label=m)
            ax.set(xlabel="alpha", ylabel=label)
    axes[0].plot(alphas, [1 - a for a in alphas], "k--", label="target 1-alpha")
    axes[2].set_ylim(-0.02, 1.02)
    n = max(s.n_seeds for s in summaries)
    fig.suptitle(f"{n} seeds per point, 95% intervals", fontsize=10)
    axes[0].legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out
