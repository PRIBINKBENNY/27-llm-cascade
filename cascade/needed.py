"""v0.3: how good must the detector be?  python -m cascade.needed  ->  docs/needed.json

We replace the real detector with synthetic ones of controlled quality: score = d * hallucinated + N(0, 1), which has
AUROC = Phi(d / sqrt(2)). For each target AUROC, sweep the escalation threshold and ask: can any cascade match GPT-3.5's
hallucination rate (10.2%) for less money, or beat it at the same price?

The noise is drawn per (prompt, model) with a fixed seed and averaged over 20 draws.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .data import ROOT
from .policies import cascade, evaluate, static
from .table import build

CHAINS = {"Llama-2-7B → GPT-3.5": ["llama-2-7b-chat", "gpt-3.5-turbo-0613"],
          "Llama-2-70B → GPT-3.5": ["llama-2-70b-chat", "gpt-3.5-turbo-0613"],
          "Llama-2-7B → Llama-2-70B → GPT-3.5": ["llama-2-7b-chat", "llama-2-70b-chat", "gpt-3.5-turbo-0613"]}
AUROCS = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]


def d_for(auc: float) -> float:
    """Inverse of AUROC = Phi(d / sqrt 2)."""
    from statistics import NormalDist

    return math.sqrt(2) * NormalDist().inv_cdf(auc)


def with_synthetic(rows, auc, seed):
    rng = np.random.default_rng(seed)
    d = d_for(auc)
    out = []
    for r in rows:
        m = {k: {**v, "syn": d * v["hal"] + rng.normal()} for k, v in r["m"].items()}
        out.append({**r, "m": m})
    return out


def best_at_budget(rows, chain, budget):
    """Lowest hallucination rate reachable at <= budget (USD per 1k prompts), over a threshold sweep."""
    best, curve = 1.0, []
    for t in np.linspace(-3, 6, 46):
        res = evaluate(cascade(chain, [t] * (len(chain) - 1), score="syn"), rows)
        curve.append(res)
        if res["cost_per_1k"] <= budget:
            best = min(best, res["hallucination"])
    return best, curve


def main(draws=20):
    rows = build("test")
    ref = evaluate(static("gpt-3.5-turbo-0613"), rows)
    out = {"gpt35": ref, "results": {}}
    print(f"always GPT-3.5: ${ref['cost_per_1k']:.2f}/1k, {100 * ref['hallucination']:.1f}% hallucinated")
    for name, chain in CHAINS.items():
        out["results"][name] = {}
        for auc in AUROCS:
            bests, curves = [], []
            for s in range(draws):
                b, c = best_at_budget(with_synthetic(rows, auc, s), chain, ref["cost_per_1k"])
                bests.append(b)
                curves.append(c)
            mean_curve = [{"cost_per_1k": float(np.mean([c[i]["cost_per_1k"] for c in curves])),
                           "hallucination": float(np.mean([c[i]["hallucination"] for c in curves]))} for i in range(len(curves[0]))]
            out["results"][name][str(auc)] = {"best_at_gpt35_budget": float(np.mean(bests)), "curve": mean_curve}
            print(f"{name:36s} detector AUROC {auc:.2f}: best hallucination at GPT-3.5's budget "
                  f"{100 * np.mean(bests):5.1f}%", flush=True)
    (ROOT / "docs" / "needed.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
