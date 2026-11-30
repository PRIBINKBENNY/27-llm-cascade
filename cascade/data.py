"""RAGTruth as a routing benchmark: every prompt was answered by all six models, and humans marked hallucinated spans in each
answer. So for any routing policy we can read off, per prompt, whether the answer it ends up serving is hallucinated: no LLM
judge, no simulation.

train: 2,514 prompts x 6 models (used to choose thresholds / fit routers)   test: 450 prompts x 6 models (reported)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["mistral-7B-instruct", "llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat", "gpt-3.5-turbo-0613", "gpt-4-0613"]
SHORT = {"mistral-7B-instruct": "Mistral-7B", "llama-2-7b-chat": "Llama-2-7B", "llama-2-13b-chat": "Llama-2-13B",
         "llama-2-70b-chat": "Llama-2-70B", "gpt-3.5-turbo-0613": "GPT-3.5", "gpt-4-0613": "GPT-4"}

# USD per 1k tokens (input, output). Approximate mid-2023 list prices: OpenAI's for the GPT models, typical hosted-inference
# prices for the open models. Only the *ratios* matter for the conclusions; prices.py tests how sensitive they are.
PRICE = {"mistral-7B-instruct": (0.0002, 0.0002), "llama-2-7b-chat": (0.0002, 0.0002), "llama-2-13b-chat": (0.0003, 0.0003),
         "llama-2-70b-chat": (0.0009, 0.0009), "gpt-3.5-turbo-0613": (0.0015, 0.002), "gpt-4-0613": (0.03, 0.06)}


@dataclass
class Answer:
    text: str
    hallucinated: bool


@dataclass
class Prompt:
    key: str
    task: str
    question: str
    context: str
    answers: dict  # model -> Answer


@lru_cache
def load(split: str = "test") -> list[Prompt]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download("wandb/RAGTruth-processed", f"data/{split}-00000-of-00001.parquet", repo_type="dataset"))
    groups: dict[tuple, Prompt] = {}
    for r in df.itertuples():
        k = (r.query, r.context)
        if k not in groups:
            groups[k] = Prompt(f"{split}-{len(groups)}", r.task_type, r.query, r.context, {})
        groups[k].answers[r.model] = Answer(r.output, bool(json.loads(r.hallucination_labels)))
    out = [p for p in groups.values() if set(p.answers) == set(MODELS)]
    return out


@lru_cache
def _tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Xenova/gpt-4")  # cl100k: one shared token count for all models


def n_tokens(text: str) -> int:
    return len(_tok()(text, add_special_tokens=False).input_ids)


def cost(p: Prompt, model: str, prices=PRICE) -> float:
    """USD to answer prompt p with `model`: (instruction + context) in, answer out."""
    pin, pout = prices[model]
    return (n_tokens(p.question + "\n" + p.context) * pin + n_tokens(p.answers[model].text) * pout) / 1000
