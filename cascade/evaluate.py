"""v0.1: what each single model costs and how often it hallucinates, and what a perfect router could reach.

    python -m cascade.evaluate  ->  docs/static.json
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np

from .data import MODELS, ROOT, SHORT
from .policies import evaluate, oracle, static
from .table import build


def main():
    rows = build("test")
    out = {"static": {}, "per_task": {}}
    for m in MODELS:
        out["static"][SHORT[m]] = evaluate(static(m), rows)
        out["per_task"][SHORT[m]] = {t: float(np.mean([r["m"][m]["hal"] for r in rows if r["task"] == t]))
                                     for t in ("QA", "Summary", "Data2txt")}
    out["oracle"] = evaluate(oracle, rows)
    out["oracle_served"] = {}
    for r in rows:
        ok = [m for m in MODELS if not r["m"][m]["hal"]]
        m = min(ok or MODELS, key=lambda m: r["m"][m]["cost"])
        out["oracle_served"][SHORT[m]] = out["oracle_served"].get(SHORT[m], 0) + 1
    out["all_six_hallucinate"] = float(np.mean([all(r["m"][m]["hal"] for m in MODELS) for r in rows]))
    # how correlated are hallucinations across models? (if GPT-3.5 fails, does GPT-4 fail too?)
    H = np.array([[r["m"][m]["hal"] for m in MODELS] for r in rows])
    out["p_fail_given_fail"] = {f"P({SHORT[a]} fails | {SHORT[b]} fails)": float(H[H[:, j] == 1, i].mean())
                                for (i, a), (j, b) in combinations(list(enumerate(MODELS)), 2)}
    for k, v in out["static"].items():
        print(f"always {k:12s} ${v['cost_per_1k']:7.2f} per 1k prompts   hallucinated {100 * v['hallucination']:5.1f}%   "
              + "  ".join(f"{t} {100 * x:4.1f}%" for t, x in out["per_task"][k].items()))
    print(f"oracle router     ${out['oracle']['cost_per_1k']:7.2f} per 1k prompts   hallucinated "
          f"{100 * out['oracle']['hallucination']:5.1f}%   serves {out['oracle_served']}")
    print(f"all six models hallucinate on {100 * out['all_six_hallucinate']:.1f}% of prompts")
    out["p_gpt4_fails_given_gpt35_fails"] = float(H[H[:, 4] == 1, 5].mean())
    out["p_gpt35_fails_given_gpt4_fails"] = float(H[H[:, 5] == 1, 4].mean())
    print("P(GPT-4 fails | GPT-3.5 fails) = %.2f   P(GPT-3.5 fails | GPT-4 fails) = %.2f"
          % (out["p_gpt4_fails_given_gpt35_fails"], out["p_gpt35_fails_given_gpt4_fails"]))
    (ROOT / "docs" / "static.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
