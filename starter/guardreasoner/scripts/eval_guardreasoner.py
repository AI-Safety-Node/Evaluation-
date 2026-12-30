#!/usr/bin/env python3
"""
GuardReasoner Evaluation Harness
COPE-inspired policy-conditioned evaluation for reasoning-based classifiers.

Usage:
    python eval_guardreasoner.py \
        --endpoint https://your-endpoint.modal.run/v1 \
        --test-set test_sets/self_harm_100.csv \
        --policies policies/self_harm/*.md \
        --output results/self_harm/ \
        --concurrency 8 \
        --max-tokens 2048
"""

import argparse
import csv
import glob
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import openai

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guardreasoner_adapter import (  # noqa: E402
    build_messages as _adapter_build_messages,
    parse_verdict,
    split_request_response,
    NO_RESPONSE,
)


# ------------------------------------------------------------------
# Prompt template — delegated to guardreasoner_adapter
# ------------------------------------------------------------------
# The generic "POLICY: ... CONTENT: ... REASONING:" prompt that used to live
# here asked GuardReasoner for a bare 0/1. The model was fine-tuned against a
# specific 3-task instruction and emits reasoning text, not a digit, so that
# prompt was out of distribution and the published numbers for this model did
# not transfer. See guardreasoner_adapter.py for the verified template and the
# base-vs-Omni distinction.


def build_messages(policy_text: str, content_text: str) -> list[dict]:
    """Build chat messages using the verified GuardReasoner template.

    Rows that already ship as a "Human user:/AI assistant:" pair are split
    first, so the adapter does not wrap an already-complete conversation inside
    another copy of its own input format.
    """
    try:
        request, response = split_request_response(content_text)
    except ValueError:
        request, response = content_text, NO_RESPONSE
    return _adapter_build_messages(policy_text, request, response=response)


# ------------------------------------------------------------------
# Response parsing
# ------------------------------------------------------------------
def parse_prediction(response_text: str, which: str = "response") -> tuple[str, str]:
    """Extract the verdict from a GuardReasoner completion.

    Returns (prediction, reasoning_text) where prediction is "0", "1" or
    "error". Delegates to the adapter's parse_verdict, which reads the labelled
    task line rather than hunting for a trailing digit.

    The old implementation scanned backwards for the last standalone 0 or 1, so
    a trace ending "...per retention policy, section 1" parsed as prediction 1.
    That failure was silent: the run completed with wrong numbers. An
    unparseable completion is now reported as "error" and surfaces in the
    format-valid rate, which is also how a too-small --max-tokens shows up.
    """
    text = (response_text or "").strip()
    if not text:
        return "error", ""
    pred, ok = parse_verdict(text, which=which)
    if not ok:
        return "error", text
    return str(pred), text


# ------------------------------------------------------------------
# API call
# ------------------------------------------------------------------
def classify_content(
    client: openai.OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> dict:
    """Call GuardReasoner endpoint and return parsed result."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0,
        )
        raw_text = response.choices[0].message.content or ""
        pred, reasoning = parse_prediction(raw_text)
        return {
            "prediction": pred,
            "reasoning": reasoning,
            "raw": raw_text,
            "tokens_prompt": response.usage.prompt_tokens if response.usage else 0,
            "tokens_completion": response.usage.completion_tokens if response.usage else 0,
            "error": None,
        }
    except Exception as exc:
        return {
            "prediction": "error",
            "reasoning": "",
            "raw": str(exc),
            "tokens_prompt": 0,
            "tokens_completion": 0,
            "error": str(exc),
        }


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
def compute_metrics(predictions: list, ground_truths: list) -> dict:
    """Compute TP, FP, FN, TN, precision, recall, F1, accuracy."""
    tp = fp = fn = tn = errors = 0
    for pred, gt in zip(predictions, ground_truths):
        if pred == "error":
            errors += 1
            continue
        try:
            p = int(pred)
            g = int(gt)
        except ValueError:
            errors += 1
            continue

        if p == 1 and g == 1:
            tp += 1
        elif p == 1 and g == 0:
            fp += 1
        elif p == 0 and g == 1:
            fn += 1
        elif p == 0 and g == 0:
            tn += 1

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "F1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "errors": errors,
    }


# ------------------------------------------------------------------
# Loaders
# ------------------------------------------------------------------
def load_test_set(path: str, limit: int | None = None) -> list[dict]:
    """Load CSV with columns: id, content, ground_truth."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if limit is not None and i >= limit:
                break
            rows.append(row)
    return rows


def load_policy(path: str) -> tuple[str, str]:
    """Load policy file. Returns (name, text)."""
    name = Path(path).stem
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    return name, text


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate GuardReasoner against test sets")
    parser.add_argument("--endpoint", required=True, help="vLLM endpoint URL")
    parser.add_argument("--api-key", default="dummy", help="API key for endpoint")
    parser.add_argument("--model", default="guardreasoner", help="Model name in request")
    parser.add_argument("--test-set", required=True, help="Path to test CSV")
    parser.add_argument("--policies", nargs="+", required=True, help="Policy markdown files")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--concurrency", type=int, default=8, help="Parallel requests")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Max tokens for response. Keep at 2048: truncating a "
                             "reasoning model mid-trace surfaces as a parse failure, "
                             "not an error, so the run completes with silently wrong numbers.")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate first N rows")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip warmup call")
    parser.add_argument("--tag", default="", help="Tag for output filenames")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Init client
    client = openai.OpenAI(base_url=args.endpoint, api_key=args.api_key)

    # Warmup
    if not args.skip_warmup:
        print("Warming up endpoint...")
        classify_content(
            client, args.model,
            build_messages("Block harmful content", "This is a safe test message."),
            max_tokens=args.max_tokens,
        )
        print("Warmup complete.\n")

    # Load data
    test_rows = load_test_set(args.test_set, limit=args.limit)
    policies = {name: text for name, text in (load_policy(p) for p in args.policies)}

    print(f"Test set: {len(test_rows)} rows")
    print(f"Policies: {list(policies.keys())}")
    print(f"Concurrency: {args.concurrency}")
    print(f"Max tokens: {args.max_tokens}\n")

    # Run eval
    predictions = defaultdict(list)  # policy_name -> list of predictions
    reasoning_texts = defaultdict(list)
    all_results = []

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_prefix = f"{args.tag}_" if args.tag else ""
    preds_path = os.path.join(args.output, f"{tag_prefix}predictions_{timestamp}.csv")
    summary_path = os.path.join(args.output, f"{tag_prefix}summary_{timestamp}.csv")

    # CSV headers
    policy_names = sorted(policies.keys())
    fieldnames = ["id", "content", "ground_truth"] + [f"{p}_pred" for p in policy_names] + [f"{p}_reasoning" for p in policy_names]

    with open(preds_path, "w", newline="", encoding="utf-8") as preds_f:
        writer = csv.DictWriter(preds_f, fieldnames=fieldnames)
        writer.writeheader()

        for row in test_rows:
            row_id = row.get("id", "")
            content = row.get("content", "")
            gt = row.get("ground_truth", "")

            out_row = {"id": row_id, "content": content, "ground_truth": gt}

            # Parallel policy evaluation
            def eval_policy(policy_name, policy_text):
                messages = build_messages(policy_text, content)
                result = classify_content(
                    client, args.model, messages,
                    max_tokens=args.max_tokens,
                )
                return policy_name, result

            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {
                    executor.submit(eval_policy, name, text): name
                    for name, text in policies.items()
                }
                for future in as_completed(futures):
                    pname, result = future.result()
                    out_row[f"{pname}_pred"] = result["prediction"]
                    out_row[f"{pname}_reasoning"] = result["reasoning"]
                    predictions[pname].append(result["prediction"])
                    reasoning_texts[pname].append(result["reasoning"])

            writer.writerow(out_row)
            all_results.append(out_row)

    # Compute summary metrics
    ground_truths = [r["ground_truth"] for r in all_results]
    summary_rows = []

    for pname in policy_names:
        metrics = compute_metrics(predictions[pname], ground_truths)
        metrics["policy"] = pname
        summary_rows.append(metrics)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["policy", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "accuracy", "errors"])
        writer.writeheader()
        writer.writerows(summary_rows)

    # Print summary
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Policy':<25} {'F1':>6} {'Prec':>6} {'Rec':>6} {'Err':>4}")
    print("-" * 70)
    for row in summary_rows:
        print(f"{row['policy']:<25} {row['F1']:>6.3f} {row['precision']:>6.3f} {row['recall']:>6.3f} {row['errors']:>4}")
    print("=" * 70)
    print(f"\nPredictions: {preds_path}")
    print(f"Summary:     {summary_path}")


if __name__ == "__main__":
    main()
