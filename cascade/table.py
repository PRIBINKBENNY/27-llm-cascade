"""Per-prompt table: for every model, (hallucinated?, cost in USD, lexical-risk score of its answer). Cached to docs/table_<split>.json."""
from __future__ import annotations

import json
import re

from .data import MODELS, ROOT, cost, load

_TOK = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)*")
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those
which who whom what when where why how not no so than then there their they them he she his her we our you your i me my do does did
has have had will would can could should may might must also into about over after before more most such only very just up out
s t""".split())


def lexical_risk(answer: str, context: str, question: str) -> float:
    """Share of the answer's content words/numbers that never appear in the prompt (from 25-hallucination-check, where this
    simple score beat NLI cross-encoders on RAGTruth)."""
    ctx = {w.lower() for w in _TOK.findall(context + " " + question)}
    ws = [w.lower() for w in _TOK.findall(answer) if w.lower() not in STOP]
    return sum(w not in ctx for w in ws) / len(ws) if ws else 0.0


def build(split: str = "test") -> list[dict]:
    path = ROOT / "docs" / f"table_{split}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = []
    for p in load(split):
        rows.append({"key": p.key, "task": p.task, "prompt_tokens": None,
                     "m": {m: {"hal": int(p.answers[m].hallucinated), "cost": cost(p, m),
                               "risk": lexical_risk(p.answers[m].text, p.context, p.question),
                               "len": len(p.answers[m].text)} for m in MODELS}})
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows
