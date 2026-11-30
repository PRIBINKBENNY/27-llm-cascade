# 27 · llm-cascade

**Should every request go to the most expensive model? RAGTruth has 2,964 prompts that were each answered by six LLMs, from
Mistral-7B to GPT-4, with human-labelled hallucinations in every answer. That makes it a routing benchmark where the outcome of
any policy can be read off real labels: no LLM judge, no simulation.**

![frontier](docs/frontier.png)

**Status: v0.1, single models vs a perfect router.**

## Setup

* **Data** ([`data.py`](cascade/data.py)): RAGTruth test split, 450 prompts × 6 answers (QA, news summarisation, data-to-text);
  the 2,514 train prompts are kept for choosing thresholds in later versions.
* **Outcome**: does the answer a policy *serves* contain a human-marked hallucination?
* **Cost**: tokens in (instruction + retrieved context) and out (the answer), counted with one shared tokenizer and priced at
  approximate mid-2023 list prices: GPT-4 $0.03 / $0.06 per 1k tokens in/out, GPT-3.5 $0.0015 / $0.002, hosted open models
  $0.0002–0.0009. Absolute dollars are illustrative; the ratios drive the conclusions.

## v0.1: one model for everything, or a perfect router

| always use | cost per 1k prompts | hallucinated | QA | Summary | Data2txt |
|---|---|---|---|---|---|
| Mistral-7B | $0.15 | 55.8% | 20.7% | 57.3% | 89.3% |
| Llama-2-7B | $0.15 | 50.2% | 34.7% | 34.0% | 82.0% |
| Llama-2-13B | $0.23 | 46.0% | 24.0% | 22.0% | 92.0% |
| Llama-2-70B | $0.68 | 38.0% | 23.3% | 16.0% | 74.7% |
| GPT-3.5 | $1.25 | 10.2% | 3.3% | 2.7% | 24.7% |
| GPT-4 | $26.46 | 9.3% | 0.7% | 4.0% | 23.3% |
| **oracle router** | **$1.39** | **1.6%** | | | |

The oracle picks, per prompt, the cheapest model whose answer is fine (it serves Mistral-7B or Llama-2-7B on 69% of prompts, GPT-4
on 3%).

* **GPT-4 buys almost nothing over GPT-3.5 here:** 9.3% vs 10.2% hallucinated at **21× the price**. For grounded tasks where the answer
  is in the context, the expensive model's extra reasoning rarely matters.
* **The models fail on different prompts.** Given that GPT-3.5 hallucinated, GPT-4 also did only 22% of the time (and vice versa 24%).
  Only **1.6%** of prompts defeat all six models.
* **So the headroom is enormous:** a router that knew which answer to trust would cut hallucinations from 9.3% to 1.6% while spending
  **19× less than always-GPT-4**. The question for the next versions: how much of that can a *real*, cheap signal capture?
* **Data-to-text is the hard task for everyone** (23–92% hallucinated): models embellish business descriptions with facts that aren't
  in the JSON.

```bash
pip install -e ".[dev]"
python -m cascade.evaluate     # first run tokenises everything (~40 s), cached in docs/table_*.json
python -m cascade.viz
```
