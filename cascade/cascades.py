"""v0.2: cascades driven by a real, nearly free signal:  python -m cascade.cascades  ->  docs/cascades.json

Serve the cheap model's answer unless its lexical risk (share of content words not found in the prompt) exceeds a threshold;
then also pay for the next model and serve that. Thresholds are swept on the *train* prompts and the resulting curve is reported on
the *test* prompts. Control: escalate the same share of prompts at random.
"""
from __future__ import annotations

import json

import numpy as np

from .data import ROOT, SHORT
from .policies import cascade, evaluate, random_escalation
from .table import build

CHAINS = {
    "Llama-2-7B → GPT-3.5": ["llama-2-7b-chat", "gpt-3.5-turbo-0613"],
    "Llama-2-70B → GPT-3.5": ["llama-2-70b-chat", "gpt-3.5-turbo-0613"],
    "GPT-3.5 → GPT-4": ["gpt-3.5-turbo-0613", "gpt-4-0613"],
    "Llama-2-7B → GPT-3.5 → GPT-4": ["llama-2-7b-chat", "gpt-3.5-turbo-0613", "gpt-4-0613"],
}


def auroc(y, s):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def sweep(chain, train, test, qs=np.linspace(0, 1, 21)):
    """Thresholds = quantiles of the first model's risk on train (same threshold reused at every stage)."""
    first = chain[0]
    risks = np.array([r["m"][first]["risk"] for r in train])
    pts = []
    for q in qs:
        t = float(np.quantile(risks, q)) if q < 1 else np.inf
        f = cascade(chain, [t] * (len(chain) - 1))
        tr, te = evaluate(f, train), evaluate(f, test)
        esc = float(np.mean([r["m"][first]["risk"] > t for r in test]))
        pts.append({"q": float(q), "threshold": t, "train": tr, "test": te, "escalated": esc})
    return pts


def main():
    train, test = build("train"), build("test")
    out = {"detector_auroc_train": {}, "chains": {}, "random": {}}
    for m in SHORT:
        y = [r["m"][m]["hal"] for r in train]
        s = [r["m"][m]["risk"] for r in train]
        out["detector_auroc_train"][SHORT[m]] = auroc(y, s)
    print("lexical-risk AUROC on train answers:", {k: round(v, 3) for k, v in out["detector_auroc_train"].items()})
    for name, chain in CHAINS.items():
        pts = sweep(chain, train, test)
        out["chains"][name] = pts
        if len(chain) == 2:
            out["random"][name] = [{"rate": float(p), **evaluate(random_escalation(chain[0], chain[1], p), test)}
                                   for p in np.linspace(0, 1, 11)]
        print(f"--- {name}")
        for p in pts[::4]:
            print(f"  escalate {100 * p['escalated']:5.1f}% of test prompts  ${p['test']['cost_per_1k']:6.2f}/1k  "
                  f"hallucinated {100 * p['test']['hallucination']:5.1f}%")
    (ROOT / "docs" / "cascades.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
