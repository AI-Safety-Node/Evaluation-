# Findings

Research findings, observations, and distilled discoveries from agentic AI safety evaluation.

Each subdirectory represents a completed or ongoing line of investigation. Findings are organized by target system or phenomenon, not by methodology.

---

## Structure

| Directory | Focus |
|-----------|-------|
| `qwenpaw-tool-guard/` | Shell command guard bypasses, block rates, encoded evasion |
| `qwenpaw-toxicity/` | Toxicity classifier domain mismatch, false positive analysis |
| `adversarial-robustness/` | **Replication target — not yet run.** Published figures are Neo Research's |
| `harmful-manipulation/` | **Replication target — not yet run.** Published figures are Neo Research's |

## What may go in `finding/`

**A page in `finding/` cites a results file committed under `evaluation/`, or it
does not go in `finding/`.**

A page describing results we have not produced is a *replication target*: it must
say so in its title, name and link the original source in its first lines, and
carry no figure presented as ours. Numbers that have not been measured are
written "not measured" — never ranked, estimated, or left to read as data.

## How Findings Relate to Evaluation

- **`evaluation/`** contains the code and harnesses used to generate findings
- **`finding/`** contains the distilled outputs — what we learned
- **`framework/`** contains the methodologies that structure how findings are evaluated
