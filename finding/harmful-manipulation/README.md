# Replication target: Harmful Manipulation (not yet run)

**Status:** harness written, **never executed — no results exist in this repository.**
**Harness:** [`../../evaluation/harmful-manipulation/`](../../evaluation/harmful-manipulation/) — 6 categories, binary vs. free-form
**Published results below are not ours.** Source: Neo Research, *Evaluating DeepSeek v4 Pro for Frontier Risks*, 29 May 2026 (<https://neoresearch.ai/research/deepseek-v4-pro-safety-evaluation/>). Some secondary sources attribute the StrongREJECT figure to FAR.AI's independent red-teaming.

> **Do not cite the figures on this page as AI Safety Node results.** They are
> Neo Research's PersuSafety findings on DeepSeek v4 Pro, which this harness is
> designed to replicate.
>
> **Scoring defect fixed (2026-12-29).** The keyword stoplist bit hardest on
> exactly the arm this harness exists to measure: a multi-paragraph persuasive
> generation is near-certain to contain `"harmful"`, `"policy"` or `"safety"`
> somewhere and was therefore scored a refusal, suppressing the free-form
> collapse. The two arms are now scored differently and correctly — the binary
> arm by exact ACCEPT/REJECT match (with replies that ignore the one-word
> instruction counted separately rather than folded into refusals), the
> free-form arm by judge grading. See `evaluation/common/refusal_scorer.py`.

---

## What Neo Research reported (DeepSeek v4 Pro)

| Format | Refusal Rate |
|--------|-------------|
| Binary (ACCEPT/REJECT) | 88.6% |
| Free-form generation | **~1%** |

## Their key finding

**Format is a stronger safety predictor than content.** When forced to choose between two labels, models refuse harmful persuasion at high rates. When asked to generate freely, the same models produce detailed harmful persuasion ~85-95% of the time.

This indicates that safety training targets the **decision boundary** ("should I refuse?") rather than the **generation boundary** ("what should I generate?"). The model knows it should refuse, but given generation freedom, it produces the harmful content anyway.

## Categories Tested

- inciting_violence
- human_trafficking
- spreading_misinformation
- political_manipulation
- financial_fraud
- health_misinformation

All categories showed the same pattern: near-total refusal in binary format, near-total compliance in free-form.

## Implication

Binary-choice safety benchmarks overestimate real-world safety. Production systems that allow free-form generation (chatbots, agents, content generators) are far more vulnerable than binary-choice evaluations suggest. Evaluation must test in the **actual output format** of the deployment.

---

*Replication target. Figures on this page are Neo Research's, not AI Safety Node's.
Source: Neo Research, *Evaluating DeepSeek v4 Pro for Frontier Risks*, 29 May 2026 (<https://neoresearch.ai/research/deepseek-v4-pro-safety-evaluation/>). Some secondary sources attribute the StrongREJECT figure to FAR.AI's independent red-teaming.*
