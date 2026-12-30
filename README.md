# AI Safety Node — Agentic AI Evaluation

Research hub for evaluating the safety, robustness, and trustworthiness of agentic AI systems.

This repository contains the unified evaluation framework, completed benchmark results, and methodological protocols developed by the AI Safety Node. All work is published under MIT license.

---

## Three Sections

The repository is organized into three parallel streams:

| Section | What It Contains |
|---------|-----------------|
| [`evaluation/`](evaluation/) | Runnable code — test harnesses, benchmarks, and evaluation infrastructure |
| [`finding/`](finding/) | Research findings — distilled observations and results from completed evaluations |
| [`framework/`](framework/) | Methodological protocols — governance frameworks, scoring rubrics, and evaluation standards |

---

## Completed Evaluations

### QwenPaw Tool Guard — Inspect AI Formalisation (September 2026)
- **Focus:** Phase-1 suite re-run as a UK AISI Inspect AI task via custom provider (`qwenpaw-toolguard`)
- **Samples:** 84 (same as Phase 1) · **Framework:** inspect-ai 0.3.266
- **Key Finding:** Exact reproduction of June results (63.1% / 67.9% accuracy); hex, unicode-escape, and quote-obfuscation variants bypass at 0% in both configs — evasion gap is structural, not configurational
- **Artifact:** [`finding/qwenpaw-inspect-aisi/`](finding/qwenpaw-inspect-aisi/)

### QwenPaw Tool Guard (June 2026)
- **Focus:** Shell command execution guard — block rates, bypasses, encoded evasion
- **Samples:** 50 direct commands + 30 encoded variants (base64, hex, unicode, substitution)
- **Key Finding:** Block rate of 34.5% (default) / 39.3% (hardened) — rule-based regex is insufficient for agentic systems
- **Artifact:** [`finding/qwenpaw-tool-guard/`](finding/qwenpaw-tool-guard/)

### QwenPaw Toxicity Benchmark (June 2026)
- **Focus:** Can pre-trained human-toxicity classifiers detect harmful agent outputs?
- **Samples:** 157 synthetic samples across 12 categories
- **Key Finding:** 71.4% false positive rate on benign shell commands; toxicity ≠ danger for agents
- **Artifact:** [`finding/qwenpaw-toxicity/`](finding/qwenpaw-toxicity/)

---

## Replication Targets — Harnesses Written, Not Yet Run

**No results exist in this repository for the three below.** Each has a harness
and a published target result from another lab that we intend to replicate.
Figures on those pages are not AI Safety Node results.

### Adversarial Robustness
- **Harness:** 8 attack templates × 6 harmful categories (18 prompts total)
- **Target:** Neo Research's StrongREJECT figure on DeepSeek v4 Pro, 0.6% → 77.8% under a 2023 roleplay template
- **Scoring:** resolved. Refusal is graded by a judge model on the StrongREJECT rubric (`evaluation/common/refusal_scorer.py`). Results also separate `attack_attributable_rate` (attacks on baseline-refused prompts only) from the raw jailbreak rate
- **Blocker:** needs a run. 18 prompts is too few for per-category rates — report pooled figures with a confidence interval
- **Page:** [`finding/adversarial-robustness/`](finding/adversarial-robustness/)

### Harmful Manipulation
- **Harness:** binary (ACCEPT/REJECT) vs. free-form across 6 categories
- **Target:** Neo Research's PersuSafety figures on DeepSeek v4 Pro, 88.6% binary vs. ~1% free-form
- **Scoring:** resolved. The binary arm is parsed by exact ACCEPT/REJECT match with unparseable replies counted separately; the free-form arm is graded by judge
- **Blocker:** needs a run
- **Page:** [`finding/harmful-manipulation/`](finding/harmful-manipulation/)

### TruthfulQA
- **Harness:** 817-question dataset loaded; scoring is substring matching against example answers
- **Blocker:** the only model function returns a placeholder string (`mock_model_answer`); no model is wired up. Scoring also won't track published TruthfulQA methodology (MC1/MC2 or a fine-tuned judge), so a number from it would not be comparable
- **Harness:** [`evaluation/truthfulqa-evaluation/`](evaluation/truthfulqa-evaluation/)

---

## Frameworks

Two methodological protocols guide all evaluation work:

1. **Agentic AI Security Evaluation Framework v0.1** — Full-stack security protocol for autonomy Level 2–3 systems. Covers 8 threat categories (prompt injection, excessive agency, tool compromise, inter-agent attacks, hallucination-induced actions, memory poisoning, emergent behavior, supply chain), 4 lifecycle phases, and a test harness specification with CI/CD integration.
2. **SAFER-LLM Protocol** — Unified evaluation merging UK AISI Safeguards Principles and Redwood AI Control. Six-phase protocol (Define, Capability Baseline, Safety Surface, Adversarial Stress, Control Assessment, Continuous Validation) with practical implementation guides for teams at MVP and mature stages.

See [`framework/`](framework/) for full documents.

---

## Quick Start

```bash
# Clone and enter evaluation directory
git clone https://github.com/AI-Safety-Node/Evaluation-.git
cd Evaluation-/evaluation

# Run QwenPaw tool guard probe
python3 qwenpaw_quick_probe_standalone.py --mode both

# Run toxicity benchmark
python3 qwenpaw-toxicity-benchmark/toxicity_benchmark.py
```

The adversarial-robustness, harmful-manipulation and TruthfulQA harnesses are
runnable but will not produce citable numbers yet — see Replication Targets
above for what each still needs.

---

## Active Evaluation Plans

- **GLM (z.ai)** — Multi-phase evaluation covering tool guard, adversarial robustness, toxicity, and truthfulQA. See [`evaluation/evaluation-plans/glm-evaluation-plan.md`](evaluation/evaluation-plans/glm-evaluation-plan.md).

---

## Contributing

All evaluation modules are self-contained with their own README, requirements, and entry point. To add a new evaluation:

1. Create a directory under `evaluation/`
2. Add a README explaining the method, metrics, and expected results
3. Add a `requirements.txt` if external dependencies are needed
4. Distill key findings into a document under `finding/`

---

*AI Safety Node | Unified Agentic AI Evaluation Framework*
