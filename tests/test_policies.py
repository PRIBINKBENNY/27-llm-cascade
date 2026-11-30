from cascade.policies import cascade, evaluate, oracle, random_escalation, static
from cascade.table import lexical_risk

M = ["mistral-7B-instruct", "llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat", "gpt-3.5-turbo-0613", "gpt-4-0613"]


def row(key, hals, risks, costs=(1, 1, 2, 4, 10, 100)):
    return {"key": key, "task": "QA", "m": {m: {"hal": h, "risk": r, "cost": c} for m, h, r, c in zip(M, hals, risks, costs)}}


def test_oracle_picks_cheapest_correct_model():
    r = row("a", [1, 1, 0, 0, 0, 0], [0] * 6)
    assert oracle(r) == (2, 0)
    assert oracle(row("b", [1] * 6, [0] * 6)) == (1, 1)  # all wrong: cheapest, still wrong


def test_cascade_pays_for_every_model_it_tries():
    f = cascade(["mistral-7B-instruct", "gpt-4-0613"], [0.3])
    assert f(row("a", [1, 0, 0, 0, 0, 0], [0.9, 0, 0, 0, 0, 0])) == (101, 0)  # risky -> escalate, paid both
    assert f(row("b", [0] * 6, [0.1, 0, 0, 0, 0, 0])) == (1, 0)                # safe -> cheap only


def test_random_escalation_rate_and_evaluate():
    rows = [row(str(i), [1, 0, 0, 0, 0, 0], [0] * 6) for i in range(2000)]
    res = evaluate(random_escalation("mistral-7B-instruct", "gpt-4-0613", 0.25), rows)
    assert abs(res["hallucination"] - 0.75) < 0.03
    assert evaluate(static("gpt-4-0613"), rows) == {"cost_per_1k": 100000.0, "hallucination": 0.0}


def test_lexical_risk():
    assert lexical_risk("The tower is 330 metres tall.", "The tower is 330 metres tall and opened in 1889.", "How tall?") == 0
    assert lexical_risk("It is 500 metres tall.", "The tower is 330 metres tall.", "How tall?") > 0
