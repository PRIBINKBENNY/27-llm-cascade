# 27 · llm-cascade

**Should every request go to the most expensive model? RAGTruth has 2,964 prompts that were each answered by six LLMs, from
Mistral-7B to GPT-4, with human-labelled hallucinations in every answer. That makes it a routing benchmark where the outcome of
any policy can be read off real labels: no LLM judge, no simulation.**

![frontier](docs/frontier.png)

**Status: v0.3, how good must the detector be? (AUROC ≈ 0.85–0.9 just to break even.)**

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

## v0.2: a cascade with a real, free signal

The textbook cascade: answer with a cheap model, check the answer, escalate to a stronger model only if the check fails. The check
here is **lexical risk**, the share of the answer's content words that appear nowhere in the prompt, which beat NLI cross-encoders in
[25-hallucination-check](https://github.com/PRIBINKBENNY/25-hallucination-check) and costs nothing. Its AUROC on the train answers
is 0.69–0.79 depending on the model. Thresholds are swept on train; curves are reported on test ([`cascades.py`](cascade/cascades.py)).

![cascades](docs/cascades.png)

| policy (test) | escalated | cost / 1k | hallucinated |
|---|---|---|---|
| always GPT-3.5 | — | $1.25 | **10.2%** |
| Llama-2-70B → GPT-3.5, threshold at train median | 55% | $1.43 | 14.9% |
| Llama-2-70B → GPT-3.5, cheaper threshold | 35% | $1.21 | 21.6% |
| Llama-2-7B → GPT-3.5 | 39% | $0.69 | 30.7% |
| Llama-2-7B → GPT-3.5, escalating **at random** | 40% | $0.59 | 34.9% |
| Llama-2-7B → GPT-3.5, escalating **at random** | 50% | $0.71 | 30.7% |
| GPT-3.5 → GPT-4 | 36% | $11.93 | 8.9% |

* **No cascade beats "always GPT-3.5".** At GPT-3.5's own price ($1.21–1.25), the best cascade serves **21.6%** hallucinated answers
  against 10.2%. Every curve stays above GPT-3.5's point.
* **The detector beats chance per escalation, but barely per dollar.** Escalating 39% of Llama-2-7B answers by lexical risk gives 30.7%
  hallucinated vs ~35% for a random 40%. But the answers it flags tend to come with long prompts, which are expensive to re-run:
  at a *matched budget* random escalation reaches the same 30.7% ($0.71 vs $0.69), and at $0.95 the detector is ahead by only 2 points
  (21.6% vs 23.6%). Compare policies at equal cost, not at equal escalation rate.
* **The cheap model's cost isn't the problem, its error rate is.** Llama-2-7B costs 12% of GPT-3.5, so a cascade pays almost nothing
  extra; but it starts from 50% hallucinated, and a weak detector lets most of those through.
* **Escalating to GPT-4 is money for nothing here:** GPT-3.5 → GPT-4 spends up to 22× more and moves the hallucination rate from 10.2%
  to 8.9–9.3%. The detector can't find the prompts where GPT-4 would do better, because they barely exist (v0.1: the two fail on
  mostly different prompts, but GPT-4 alone is only 1 point better).

```bash
python -m cascade.cascades && python -m cascade.viz
```

## v0.3: how good must the detector be?

Replace the real detector with synthetic ones of controlled quality: score = d · hallucinated + N(0, 1), which has AUROC = Φ(d/√2).
For each AUROC, sweep the threshold and take the lowest hallucination rate any cascade reaches **at no more than GPT-3.5's cost**
(averaged over 20 noise draws; [`needed.py`](cascade/needed.py)).

![needed](docs/needed.png)

| detector AUROC | Llama-2-7B → GPT-3.5 | Llama-2-70B → GPT-3.5 | 7B → 70B → GPT-3.5 |
|---|---|---|---|
| 0.70 (≈ the real lexical detector) | 12.3% | 21.3% | 21.3% |
| 0.80 | 11.0% | 18.4% | 16.6% |
| 0.85 | 10.3% | 16.5% | 13.7% |
| 0.90 | **9.6%** | 14.5% | 11.5% |
| 0.95 | 9.0% | 11.9% | **8.6%** |
| 0.99 | 8.2% | 9.1% | **6.3%** |
| *always GPT-3.5* | *10.2%* | | |

(Sanity check: the real lexical detector's best point at that budget is **14.2%** for Llama-2-7B → GPT-3.5, between the synthetic
AUROC-0.6 and 0.7 rows. It does a bit worse than its AUROC suggests because, unlike synthetic noise, its flags fall on long prompts
that cost more to escalate, as seen in v0.2.)

* **Break-even needs AUROC ≈ 0.85–0.9.** Below that, a cascade at GPT-3.5's price serves *more* hallucinations than GPT-3.5 alone.
  The best detector from 25-hallucination-check reaches ~0.70 on these answers; the NLI cross-encoders do worse.
* **Even a near-perfect detector buys little with two stages:** at AUROC 0.99, Llama-2-7B → GPT-3.5 gets to 8.2% from 10.2%. Once a
  bad answer is caught, it's handed to GPT-3.5, which still hallucinates on 10% of prompts, and many of those are the same hard prompts.
* **Longer cascades only pay off with excellent detectors.** The three-stage chain is the worst option at AUROC 0.7 and the best at
  0.95+: every extra stage is another chance to wrongly accept a bad answer.
* **The practical lesson:** before building a cascade, measure your detector's AUROC on *your* traffic. If it isn't comfortably above
  0.9, the strongest reasonably priced model alone is the better deal. Here that's GPT-3.5, at 1/21 of GPT-4's price and within one
  point of its hallucination rate.

## Iterations

| version | change | headline |
|---|---|---|
| v0.1 | RAGTruth as a 6-model routing benchmark, static frontier, oracle | GPT-3.5 ≈ GPT-4 at 1/21 the price; a perfect router: 1.6% at 1/19 of GPT-4's cost |
| v0.2 | lexical-risk cascades vs random escalation, thresholds from train | no cascade beats GPT-3.5 alone; per dollar the detector ≈ random |
| v0.3 | synthetic detectors of controlled AUROC | break-even needs AUROC ≈ 0.85–0.9; the real one is ~0.7 |

```bash
python -m cascade.needed && python -m cascade.viz    # ~10 s
```
