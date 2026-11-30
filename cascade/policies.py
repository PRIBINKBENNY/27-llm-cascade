"""Routing policies. Each maps one prompt's table row to (cost paid, served answer hallucinated?)."""
from __future__ import annotations

import numpy as np

from .data import MODELS


def static(model):
    def f(r):
        return r["m"][model]["cost"], r["m"][model]["hal"]
    f.__name__ = f"always {model}"
    return f


def oracle(r):
    """Upper bound: magically pick the cheapest model whose answer is fine (cheapest overall if all hallucinate).
    Pays only for that one model."""
    ok = [m for m in MODELS if not r["m"][m]["hal"]]
    m = min(ok or MODELS, key=lambda m: r["m"][m]["cost"])
    return r["m"][m]["cost"], r["m"][m]["hal"]


def cascade(chain, thresholds, score="risk"):
    """Try models in order; serve the first whose answer's risk score is <= its threshold (the last model is always served).
    Every model tried is paid for."""
    def f(r):
        paid = 0.0
        for m, t in zip(chain, list(thresholds) + [np.inf]):
            paid += r["m"][m]["cost"]
            if r["m"][m][score] <= t:
                return paid, r["m"][m]["hal"]
        return paid, r["m"][chain[-1]]["hal"]
    return f


def random_escalation(cheap, expensive, rate, seed=0):
    """Control: escalate the same share of prompts, chosen at random instead of by the detector."""
    rng = np.random.default_rng(seed)
    cache = {}

    def f(r):
        if r["key"] not in cache:
            cache[r["key"]] = rng.random() < rate
        if cache[r["key"]]:
            return r["m"][cheap]["cost"] + r["m"][expensive]["cost"], r["m"][expensive]["hal"]
        return r["m"][cheap]["cost"], r["m"][cheap]["hal"]
    return f


def evaluate(policy, rows) -> dict:
    res = [policy(r) for r in rows]
    return {"cost_per_1k": 1000 * float(np.mean([c for c, _ in res])), "hallucination": float(np.mean([h for _, h in res]))}
