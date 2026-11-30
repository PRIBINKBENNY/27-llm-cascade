"""Figures:  python -m cascade.viz"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import ROOT

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def frontier(out="frontier.png", extra=None):
    S = json.loads((ROOT / "docs" / "static.json").read_text())
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for k, v in S["static"].items():
        ax.scatter(v["cost_per_1k"], 100 * v["hallucination"], s=90, color="#264653", zorder=3)
        ax.annotate(k, (v["cost_per_1k"], 100 * v["hallucination"]), xytext=(7, 3), textcoords="offset points", fontsize=9)
    o = S["oracle"]
    ax.scatter(o["cost_per_1k"], 100 * o["hallucination"], marker="*", s=260, color="#e9c46a", edgecolor="#333", zorder=4)
    ax.annotate("oracle router\n(cheapest model that's right)", (o["cost_per_1k"], 100 * o["hallucination"]), xytext=(8, -4),
                textcoords="offset points", fontsize=9)
    if extra:
        extra(ax)
    ax.set(xscale="log", xlabel="cost per 1,000 prompts (USD, mid-2023 list prices, log scale)",
           ylabel="answers with a hallucination (%)", ylim=(-2, 62))
    ax.set_title("RAGTruth: 450 prompts, each answered by all six models", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / out, dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    frontier()
