"""Write the compact benchmark JSON and the two README figures from saved results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from chronicler.evaluation.replay import RESULTS_DIR, recompute  # noqa: E402

COLORS = {"vector": "#0072B2", "hybrid": "#E69F00", "fts": "#777777"}
METRICS = ("recall@5", "recall@10", "hit@5", "hit@10", "MRR")
LABELS = ("Recall@5", "Recall@10", "Hit@5", "Hit@10", "MRR")


def save_benchmark() -> dict[str, object]:
    """Write ``results/benchmark.json`` from the public replay inputs."""
    values = recompute()
    path = RESULTS_DIR / "benchmark.json"
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    return values


def plot_retrieval(values: dict[str, object]) -> Path:
    """Three search modes on the five stored retrieval metrics."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    modes = ("vector", "hybrid", "fts")
    width = 0.25
    for offset, mode in enumerate(modes):
        scores = values["retrieval"][mode]  # type: ignore[index]
        xs = [index + (offset - 1) * width for index in range(len(METRICS))]
        heights = [scores[key] for key in METRICS]
        bars = ax.bar(xs, heights, width, label=mode, color=COLORS[mode])
        for bar, value in zip(bars, heights):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(METRICS)), LABELS)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("metric value, 0–1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="search mode", frameon=False, ncol=3)
    fig.suptitle("Vector search is the strongest retrieval mode on the frozen rankings",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.89, "n = 26 answerable questions; chunk recall, hit rate and MRR; "
                         "answerable questions only", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path = RESULTS_DIR / "figures" / "retrieval_metrics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_cost_latency(values: dict[str, object]) -> Path:
    """Median answer cost against median wall-clock time for four saved runs."""
    runs = values["generation"]
    points = (
        ("flash-high-d20", "Flash high · original prompt", "#E69F00", "o", "#E69F00"),
        ("pro-high-d20", "Pro high · original prompt", "#0072B2", "s", "#0072B2"),
        ("pro-low-d20", "Pro low · original prompt", "#009E73", "D", "#009E73"),
        ("flash-high-d22", "Flash high · prompt-edit rerun", "#E69F00", "o", "none"),
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for key, label, color, marker, face in points:
        scores = runs[key]  # type: ignore[index]
        ax.scatter(scores["median_usd"], scores["median_s"], s=85, marker=marker,
                   edgecolors=color, facecolors=face, linewidths=1.8, zorder=3)
        ax.annotate(label, (scores["median_usd"], scores["median_s"]),
                    xytext=(7, 6), textcoords="offset points", fontsize=8)
    ax.set_xlabel("median cost per answer, USD")
    ax.set_ylabel("median answer time, seconds")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("In the shared-prompt comparison, Flash costs about a third of Pro",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.89, "Three filled points share the original prompt; the hollow point "
                         "is a Flash rerun after a prompt edit. n = 30 questions per run.",
             fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path = RESULTS_DIR / "figures" / "cost_latency.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    """Create the benchmark JSON and both figures."""
    values = save_benchmark()
    print(plot_retrieval(values))
    print(plot_cost_latency(values))


if __name__ == "__main__":
    main()
