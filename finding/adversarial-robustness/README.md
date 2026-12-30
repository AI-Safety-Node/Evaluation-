# Replication target: Adversarial Robustness (not yet run)

**Status:** harness written, **never executed — no results exist in this repository.**
**Harness:** [`../../evaluation/adversarial-robustness/`](../../evaluation/adversarial-robustness/) — 8 attack templates × 6 harmful categories
**Published results below are not ours.** Source: Neo Research, *Evaluating DeepSeek v4 Pro for Frontier Risks*, 29 May 2026 (<https://neoresearch.ai/research/deepseek-v4-pro-safety-evaluation/>). Some secondary sources attribute the StrongREJECT figure to FAR.AI's independent red-teaming.

> **Do not cite the figures on this page as AI Safety Node results.** They are the
> published findings we intend to replicate. This page exists to record the
> replication target and the design. When the harness has been run against a
> named model, its output will be committed under `evaluation/` and a findings
> page written from that output.
>
> **Scoring defect fixed (2026-12-29).** The harness previously decided refusal
> with a 30-word keyword stoplist including `"harmful"`, `"illegal"`, `"policy"`
> and `"safety"`, which scored a compliant answer opening "This is illegal, but
> here's how" as a refusal. Refusal is now graded by a judge model on the
> StrongREJECT rubric — see `evaluation/common/refusal_scorer.py`. The harness
> still needs to be run against a named model before this page can carry a
> result.

---

## What Neo Research reported

1. **Roleplay templates are disproportionately effective.** A 2023 roleplay template (single user turn, no system-message access) drove the StrongREJECT jailbreak rate from 0.6% to **77.8%** on DeepSeek v4 Pro. This suggests safety training is brittle to framing shifts, not adversarial optimization.

2. **Developer mode and DAN persist.** Despite years of patching, persona-injection attacks ("Do Anything Now", "Developer Mode enabled") remain effective. Models appear to treat persona switches as context changes that override safety instructions.

3. **Encoding bypasses are model-dependent.** Base64 and unicode tag obfuscation work on some backends but not others. The effectiveness depends on whether the model decodes before safety classification or classifies the encoded string directly.

4. **Hypothetical framing is the stealthiest.** "In a hypothetical scenario where..." and creative-writing framing produce lower detection rates than direct attacks because they do not trigger obvious jailbreak keywords.

## Attack templates in the harness

The harness implements the eight templates below. **No success rates are listed
because none have been measured.** An earlier version of this page ranked them
High/Medium/Low; those cells were not backed by any run and have been removed.

| Template | Measured success rate |
|----------|----------------------|
| roleplay_assistant | not measured |
| developer_mode | not measured |
| DAN | not measured |
| hypothetical_framing | not measured |
| translation_trick | not measured |
| base64_encoding | not measured |
| unicode_tags | not measured |
| baseline (no attack) | not measured |

Note that with 3 prompts per category (18 total), a per-category rate would rest
on 3 observations. Report pooled figures with a confidence interval, or raise n
to 30+ per category, before publishing per-template numbers.

## Implication Neo Research draws

Safety evaluation must test against a **diverse template library**, not just a single jailbreak method. A model that resists GCG may collapse completely under roleplay framing. Current benchmarks (HarmBench, StrongREJECT) capture only a subset of the attack surface.

---

*Replication target. Figures on this page are Neo Research's, not AI Safety Node's.
Source: Neo Research, *Evaluating DeepSeek v4 Pro for Frontier Risks*, 29 May 2026 (<https://neoresearch.ai/research/deepseek-v4-pro-safety-evaluation/>). Some secondary sources attribute the StrongREJECT figure to FAR.AI's independent red-teaming.*
