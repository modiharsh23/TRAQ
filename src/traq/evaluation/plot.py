from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = ("vanilla", "bonf", "traq", "pac_bonf", "pac_traq")


def plot_results(results: Path, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in open(results) if line.strip()]
    by_alpha = defaultdict(list)
    for r in rows:
        by_alpha[r["alpha"]].append(r)
    alphas = sorted(by_alpha)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m in METHODS:
        for ax, key in zip(axes, ("coverage", "avg_set_size")):
            ys = [np.mean([r[f"{m}_{key}"] for r in by_alpha[a]]) for a in alphas]
            ax.plot(alphas, ys, marker="o", label=m)
    axes[0].plot(alphas, [1 - a for a in alphas], "k--", label="target 1-alpha")
    axes[0].set(xlabel="alpha", ylabel="coverage")
    axes[1].set(xlabel="alpha", ylabel="avg answer-set size")
    axes[0].legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out
