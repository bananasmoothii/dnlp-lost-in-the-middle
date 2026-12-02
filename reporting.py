"""Save raw results and plot accuracy by target position."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def accuracy_by_position(results: list[dict]) -> tuple[list[float], list[float]]:
    buckets = defaultdict(list)
    for r in results:
        buckets[r["rel_position"]].append(r["correct"])
    xs = sorted(buckets)
    return xs, [sum(buckets[x]) / len(buckets[x]) for x in xs]


def plot(curves: dict[str, list[dict]], title: str = ""):
    """One line per entry of {label: results}, to compare runs."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, results in curves.items():
        ax.plot(*accuracy_by_position(results), marker="o", label=label)
    ax.set(xlabel="Relative position of the target (0 = first, 1 = last)",
           ylabel="Accuracy", ylim=(0, 1.02), title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def save(results: list[dict], path: str | Path, **config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config": config, "results": results}, indent=1), encoding="utf-8")
