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


def cascades(out="cascades.png"):
    f = ROOT / "docs" / "cascades.json"
    if not f.exists():
        return
    C = json.loads(f.read_text())
    cols = {"Llama-2-7B → GPT-3.5": "#2a9d8f", "Llama-2-70B → GPT-3.5": "#8e7dbe", "GPT-3.5 → GPT-4": "#e76f51",
            "Llama-2-7B → GPT-3.5 → GPT-4": "#f4a261"}

    def extra(ax):
        for name, pts in C["chains"].items():
            ax.plot([p["test"]["cost_per_1k"] for p in pts], [100 * p["test"]["hallucination"] for p in pts], "-", lw=2,
                    color=cols[name], label=f"cascade {name} (lexical-risk threshold)")
        r = C["random"]["Llama-2-7B → GPT-3.5"]
        ax.plot([p["cost_per_1k"] for p in r], [100 * p["hallucination"] for p in r], ":", lw=2, color="#2a9d8f",
                label="Llama-2-7B → GPT-3.5, escalating at random")
        ax.legend(frameon=False, fontsize=8, loc="upper right")

    frontier(out, extra)


if __name__ == "__main__":
    frontier()
    cascades()
